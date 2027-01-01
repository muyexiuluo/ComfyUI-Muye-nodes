# -*- coding: utf-8 -*-
"""H3 提示词生成节点（木叶·H3 提示词）

- 使用官方 TextGenerateV2 的采样、流式预览和 CLIP.tokenize 链路。
- 有参考图/视频时，先单独观察素材，包括用户没有提到的可见细节。
- 写作前先做一次内部创作推演：找视觉核心、查缺补漏，把用户没写的动作、镜头、
  光影、质感和声音补具体；有参考素材时以可见事实为准，并合理推断静图之外的运动。
- 最后按 H3 指南把创作蓝图写成完整、可直接生成视频的提示词，而不是复述用户原句。
- 台词在写作前替换成占位符，写作后由程序装回原文和正确语种标签。
- 输出：H3 提示词、思考内容。
"""

from concurrent.futures import ThreadPoolExecutor
import os
import re
from time import monotonic

import torch

from comfy_api.latest import ComfyExtension, io
from comfy.text_encoders.token_stream import stream_generated_tokens
from server import PromptServer

_NODE_DIR = os.path.dirname(os.path.abspath(__file__))
_GUIDE_PATH = {
    "base": os.path.join(_NODE_DIR, "base-en.txt"),
    "ref": os.path.join(_NODE_DIR, "ref-en.txt"),
    "creative": os.path.join(_NODE_DIR, "creative-en.txt"),
}

GUIDE_AUTO = "自动"
GUIDE_SKILL_ONLY = "纯技能文件"
GUIDE_SYSTEM_ONLY = "纯系统提示词"
SKILL_GUIDE_OPTIONS = [GUIDE_AUTO, GUIDE_SKILL_ONLY, GUIDE_SYSTEM_ONLY]

MTP_OPTIONS = ["auto", "off", "2", "3", "4", "5", "tree2s1", "tree2s2", "tree3s1", "tree4s1m8"]
VIDEO_TOOLTIP = (
    "Video frames as image batch. Assumed to be 24 FPS; subsampled to the model's frame rate internally."
)
AUDIO_TOOLTIP = "Audio reference input, passed to the model's tokenizer together with the other media."

SAMPLING_OPTIONS = [
    io.DynamicCombo.Option(
        key="on",
        inputs=[
            io.Float.Input("温度", default=0.7, min=0.01, max=2.0, step=0.000001),
            io.Int.Input("Top-K", default=64, min=0, max=1000),
            io.Float.Input("Top-P", default=0.95, min=0.0, max=1.0, step=0.01),
            io.Float.Input("Min-P", default=0.05, min=0.0, max=1.0, step=0.01),
            io.Float.Input("重复惩罚", default=1.05, min=0.0, max=5.0, step=0.01),
            io.Float.Input("存在惩罚", default=0.0, min=0.0, max=5.0, step=0.01),
            io.Int.Input("随机种子", default=0, min=0, max=0xFFFFFFFFFFFFFFFF),
        ],
    ),
    io.DynamicCombo.Option(key="off", inputs=[]),
]

_FENCE = re.compile(r"^\s*```[^\n]*\n?|\n?```\s*$")
_DETAILS = re.compile(r"(?is)<details\b[^>]*>.*?</details>")
_THINK_OPEN = "<think>"
_THINK_CLOSE = "</think>"
_CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
_LATIN_WORD_RE = re.compile(r"[A-Za-z]+(?:['’\-][A-Za-z]+)*")
_DIALOGUE_BLOCK_RE = re.compile(r"(?is)<d>.*?</d>")
_MEDIA_LABEL_RE = re.compile(r"<\s*(Picture|Video|Audio)\s+(\d+)\s*>")

# 内部观察、蓝图只作为写作材料，不占用最终输出的 8192 长度。
DOSSIER_MAX_TOKENS = 2560
BLUEPRINT_MAX_TOKENS = 2560


# ── 指南、提示词与占位符 ────────────────────────────────────────────

def _read_guide(kind):
    path = _GUIDE_PATH[kind]
    try:
        with open(path, encoding="utf-8") as f:
            text = f.read()
    except OSError as exc:
        raise RuntimeError(f"[H3PromptWriter] 缺少技能指南文件：{path}") from exc
    if not text.strip():
        raise RuntimeError(f"[H3PromptWriter] 技能指南文件为空：{path}")
    return text


def _prompt_language(text):
    """用户提示词的主要书写语言；内部观察和创作蓝图跟随它，避免中英混杂。"""
    text = text or ""
    cjk_count = len(_CJK_RE.findall(text))
    latin_count = len(_LATIN_WORD_RE.findall(text))
    if cjk_count == 0 and latin_count == 0:
        return "zh"
    return "zh" if cjk_count >= latin_count else "en"


def _strip_dialogue_blocks(text):
    return _DIALOGUE_BLOCK_RE.sub(" ", text or "")


def _map_outside_dialogue(text, func):
    """只处理 <d>...</d> 之外的文本，锁定台词原样保留。"""
    pieces = []
    last = 0
    for match in _DIALOGUE_BLOCK_RE.finditer(text):
        pieces.append(func(text[last:match.start()]))
        pieces.append(match.group(0))
        last = match.end()
    pieces.append(func(text[last:]))
    return "".join(pieces)


def _collapse_duplicate_labels(text):
    """把 `<Picture 1>, <Picture 1> and <Picture 1>` 这类重复标签收敛成一个。"""
    pattern = re.compile(
        r"(<\s*(?:Picture|Video|Audio)\s+\d+\s*>)"
        r"(?:\s*,\s*\1)+(?:\s*,?\s*and\s+\1)?"
    )
    previous = None
    while previous != text:
        previous = text
        text = pattern.sub(r"\1", text)
    return text


def _tidy_removed_labels(text):
    text = re.sub(r"[ \t]+([,.;:!?])", r"\1", text)
    text = re.sub(r"([,;:])(?:\s*[,;:])+", r"\1", text)
    text = re.sub(r"\(\s*[,;:]?\s*\)", "", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"[ \t]+\n", "\n", text)
    return text


def _fit_guide_media_labels(guide, n_images, n_videos, n_audios):
    """把指南范例里超出本轮数量的编号压到已有编号，减少模型照抄不存在的标签。"""
    limits = {"Picture": n_images, "Video": n_videos, "Audio": n_audios}

    def replace(match):
        tag, number = match.group(1), int(match.group(2))
        count = limits[tag]
        if count > 0 and number > count:
            return f"<{tag} {min(number, count)}>"
        return match.group(0)

    return _collapse_duplicate_labels(_MEDIA_LABEL_RE.sub(replace, guide))


def _label_budget_note(n_images, n_videos, n_audios, language="en"):
    media = (("Picture", n_images), ("Video", n_videos), ("Audio", n_audios))
    if language == "en":
        lines = [
            "TURN LABEL BUDGET — media actually attached this turn: "
            f"images={n_images}, videos={n_videos}, audio={n_audios}."
        ]
        for tag, count in media:
            if count > 0:
                allowed = f"<{tag} 1>" if count == 1 else f"<{tag} 1> through <{tag} {count}>"
                lines.append(f"Allowed {tag} labels: {allowed}. No other {tag} number exists.")
            else:
                lines.append(
                    f"No {tag.lower()} is attached this turn: do not write any {tag} reference label."
                )
        lines.append(
            "Labels in guides, examples, or the user's request that exceed these counts are not attached "
            "media. Do not copy them. Do not invent a storyboard, keyframe, or reference asset to justify "
            "an extra label. For a multi-panel collage inside one attached image, describe cells as "
            "top-left, top-right, bottom-left, bottom-right in words, without extra picture labels."
        )
        return "\n".join(lines)

    lines = [
        "本轮标签预算——实际接入的参考素材："
        f"参考图 {n_images} 张，参考视频 {n_videos} 段，参考音频 {n_audios} 个。"
    ]
    for tag, count in media:
        if count > 0:
            allowed = f"<{tag} 1>" if count == 1 else f"<{tag} 1> 到 <{tag} {count}>"
            lines.append(f"只允许使用 {allowed}，其他 {tag} 编号不存在。")
        else:
            lines.append(f"本轮没有接入 {tag} 素材：不要写任何 {tag} 引用标签。")
    lines.append(
        "指南、范例或用户文字中超出上述数量或类型的编号都不存在，不能照抄。"
        "不要为了凑齐编号而虚构分镜图、关键帧、音频或其他参考素材。"
        "单张参考图若是多空格宫格，用“左上/右上/左下/右下”等文字区分，不要给分格另编图片标签。"
    )
    return "\n".join(lines)


def _media_note(n_images, n_videos, n_audios):
    lines = [
        f"Reference media actually attached: images={n_images}, videos={n_videos}, audio={n_audios}. "
        "Numbering restarts at 1 inside each media type.",
        "LABEL RULE (non-negotiable): examples in the guides show labels for several pictures, videos, "
        "and audio tracks only to illustrate the format. Those extra assets are NOT attached this turn. "
        "Never copy, renumber, or extrapolate label numbers from examples or from the user's request. "
        "Use only labels for media actually attached; if a media type has zero attached, never write "
        "any label of that type. Never invent a storyboard, keyframe, or reference asset to justify "
        "an extra label.",
    ]
    if n_images:
        lines.append(f"Available image labels: <Picture 1> through <Picture {n_images}>.")
    else:
        lines.append("There are NO reference images: do not use any <Picture N> label.")
    if n_videos:
        lines.append(f"Available video labels: <Video 1> through <Video {n_videos}>.")
    else:
        lines.append(
            "There are NO reference videos: do not write any <Video N> label and do not use "
            "task types video editing or video continuation."
        )
    if n_audios:
        lines.append(f"Available audio labels: <Audio 1> through <Audio {n_audios}>.")
    else:
        lines.append("There is NO reference audio: do not use any <Audio N> label.")
    if n_images == 0 and n_videos == 0 and n_audios == 0:
        lines.append(
            "HARD FORMAT LOCK FOR THIS TURN — PURE T2VA, NO REFERENCE MEDIA: Start directly with "
            "`integrated_multimodal_description:` and output exactly the three T2VA fields. Do NOT "
            "output any first-frame or last-frame alignment sentence (such as 'For the target video, "
            "at 0.00 seconds...' or 'How the reference pictures align...'). Do not use the I2VA, "
            "FL2VA, L2VA, or REF2VA formats. The final prompt must contain zero angle-bracket "
            "reference labels of any kind (no Picture, Video, Audio, or Subject labels), no "
            "keyframe-completion task type, and no claim that any reference picture is attached. "
            "Invent the whole scene from the user's request as original target content."
        )
    lines.append(
        "Use only labels for attached media and for the working records that are actually supplied. "
        "The <REFERENCE_OBSERVATIONS> record is visual evidence from the attached media. The "
        "<CREATIVE_BLUEPRINT> record is the director's enrichment plan derived from the user's "
        "request and that evidence. Carry both into the final H3 prompt; never copy the wrapper "
        "tags <REFERENCE_OBSERVATIONS> or <CREATIVE_BLUEPRINT> or their section headings into the "
        "output. Follow the user's explicit requested changes, and fill every gap the user left "
        "open as instructed by the Creative Direction Layer."
    )
    return "\n".join(lines)


def _writer_label_contract(n_images, n_videos, n_audios):
    return (
        "[OUTPUT LABEL CONTRACT — NOT PART OF THE SCENE]\n"
        + _label_budget_note(n_images, n_videos, n_audios, "en")
        + "\nFollow this label budget exactly in the final H3 prompt. "
        "Do not copy this contract or its heading into the output."
    )


def _media_reference_problems(text, n_images, n_videos, n_audios):
    """只检查一条不可争辩的事实：输出是否引用了根本没有接入的媒体。"""
    text = _strip_dialogue_blocks(text)
    problems = []
    for tag, count in (("Picture", n_images), ("Video", n_videos), ("Audio", n_audios)):
        numbers = sorted({int(number) for number in re.findall(rf"<\s*{tag}\s+(\d+)\s*>", text)})
        invalid = [number for number in numbers if number < 1 or number > count]
        if invalid:
            problems.append(f"引用了不存在的 <{tag} N>：{invalid}（本轮实际为 {count} 个）")
    summary = re.search(r"(?ms)^[ \t]*summary[ \t]*[:：]\s*\[([^\]]+)\]", text)
    if summary is not None:
        tasks = {part.strip().lower().replace("_", " ") for part in summary.group(1).split("+")}
        if n_videos == 0 and tasks & {"video editing", "video continuation"}:
            problems.append("没有参考视频，却使用了 video editing / video continuation")
        if n_images == 0 and "keyframe completion" in tasks:
            problems.append("没有参考图，却使用了 keyframe completion")
        if n_audios == 0 and tasks & {"audio reuse", "audio reference"}:
            problems.append("没有参考音频，却使用了 audio reuse / audio reference")
    return problems


def _sanitize_media_labels(text, n_images, n_videos, n_audios, remap=True):
    """清除未接入媒体的标签；remap=True 时把越界编号夹到同类型已有编号。"""
    limits = {"Picture": n_images, "Video": n_videos, "Audio": n_audios}
    changes = []

    def clean(segment):
        def replace(match):
            tag, number = match.group(1), int(match.group(2))
            count = limits[tag]
            if 1 <= number <= count:
                return match.group(0)
            changes.append(f"<{tag} {number}>")
            if not remap or count < 1:
                return ""
            return f"<{tag} {min(number, count)}>"

        segment = _MEDIA_LABEL_RE.sub(replace, segment)
        if remap:
            segment = _collapse_duplicate_labels(segment)
        return segment

    sanitized = _map_outside_dialogue(text, clean)
    if changes:
        sanitized = _map_outside_dialogue(sanitized, _tidy_removed_labels)
    return sanitized, changes


def _sanitize_summary_tasks(text, n_images, n_videos, n_audios):
    """清理 summary 任务类型里依赖未接入素材的项。"""
    invalid = set()
    if n_videos == 0:
        invalid |= {"video editing", "video continuation"}
    if n_images == 0:
        invalid.add("keyframe completion")
    if n_audios == 0:
        invalid |= {"audio reuse", "audio reference"}
    if not invalid:
        return text, []
    removed = []

    def replace(match):
        parts = [part.strip() for part in match.group(2).split("+") if part.strip()]
        kept = []
        for part in parts:
            if part.lower().replace("_", " ") in invalid:
                removed.append(part)
            else:
                kept.append(part)
        if not kept:
            if n_images or n_videos or n_audios:
                kept = ["reference generation"]
            else:
                return match.group(1)
        return match.group(1) + "[" + " + ".join(kept) + "]"

    text = re.sub(
        r"(?ms)^([ \t]*summary[ \t]*[:：]\s*)\[([^\]]+)\]",
        replace,
        text,
    )
    return text, removed


def _build_system_prompt(skill_guide, custom_system, n_images, n_videos, n_audios, has_dialogue):
    custom_system = custom_system.strip() if isinstance(custom_system, str) else ""
    if skill_guide == GUIDE_SYSTEM_ONLY:
        return custom_system
    if skill_guide not in (GUIDE_AUTO, GUIDE_SKILL_ONLY):
        raise ValueError(f"[H3PromptWriter] 未知的技能指南模式：{skill_guide!r}")

    kind = "ref" if (n_images or n_videos or n_audios) else "base"
    guide = _fit_guide_media_labels(_read_guide(kind).rstrip(), n_images, n_videos, n_audios)
    parts = [
        guide,
        _read_guide("creative").rstrip(),
        _media_note(n_images, n_videos, n_audios),
    ]
    if has_dialogue:
        parts.append(
            "DIALOGUE PLACEHOLDERS\n"
            "The user prompt contains markers like {{DIALOGUE_1}}. Each marker stands for one "
            "locked spoken line. Reproduce every marker exactly once at the correct place, as a "
            "standalone marker. Do not put it inside <d> tags, do not translate or edit it, and do "
            "not invent other <d> blocks. The node will replace each marker with the protected "
            "<d>...</d> block."
        )
    if skill_guide == GUIDE_AUTO and custom_system:
        parts.append(
            "[USER SYSTEM INSTRUCTIONS — HIGHEST PRIORITY]\n"
            "These user-supplied system instructions take precedence over conflicting guide "
            "requirements. Follow them together with the guide otherwise.\n\n"
            + custom_system
            + "\n[/USER SYSTEM INSTRUCTIONS]"
        )
    parts.append(_label_budget_note(n_images, n_videos, n_audios, "en"))
    return "\n\n".join(parts)


def _strip_stage_directions(text):
    previous = None
    while previous != text:
        previous = text
        text = re.sub(r"[（(][^（）()]*[）)]", "", text)
    return text


def _compact(text):
    return re.sub(r"[\W_]+", "", text, flags=re.UNICODE)


def _quoted_span(tail, opening, closing):
    """从 tail[0] 的引号开始取配对闭引号，返回 (内容, 结束位置)。支持同种引号嵌套。"""
    if not tail.startswith(opening):
        return None
    depth = 0
    for index, char in enumerate(tail):
        if char == opening:
            depth += 1
        elif char == closing:
            depth -= 1
            if depth == 0:
                return tail[1:index], index + 1
    return None


def _extract_dialogues(prompt):
    """从“台词/对白：……”中提取原句、引号跨度、原语种和用户指定的目标语种。"""
    prompt = prompt or ""
    records = []
    covered = []

    def add(start, end, source, before):
        if any(start < c_end and end > c_start for c_start, c_end in covered):
            return
        speech = _strip_stage_directions(source).strip()
        if not _compact(speech):
            return
        source_language = "zh" if _CJK_RE.search(speech) else "en"
        cue = before[-22:]
        if re.search(r"(?:英语|英文)", cue):
            target_language = "en"
        elif re.search(r"(?:中文|汉语|普通话)", cue):
            target_language = "zh"
        else:
            target_language = source_language
        records.append({
            "speech": speech,
            "source_language": source_language,
            "target_language": target_language,
            "start": start,
            "end": end,
        })
        covered.append((start, end))

    # 整行形式，支持引号内再嵌套引号（例如发音提示）。
    offset = 0
    for line in prompt.splitlines(keepends=True):
        for cue in re.finditer(r"(?:台词|对白)[^：\n]{0,12}[:：]\s*", line):
            tail = line[cue.end():]
            found = _quoted_span(tail, "“", "”") or _quoted_span(tail, '"', '"')
            if found is not None:
                source, length = found
                start = offset + cue.end()
                add(start, start + length, source, line[:cue.end()])
        offset += len(line)

    # 兼容“说/道/喊：……”等没有“台词”二字的引号。
    for match in re.finditer(r"“([^“”]+)”|\"([^\"\n]+)\"", prompt):
        source = (match.group(1) or match.group(2) or "").strip()
        before = prompt[max(0, match.start() - 40):match.start()]
        if re.search(
            r"(?:说道|喊道|叫道|问道|回答|说|道|喊|叫|念)[^。；\n]{0,10}[:：]\s*$",
            before,
        ):
            add(match.start(), match.end(), source, before)

    records.sort(key=lambda item: item["start"])
    return records


def _replace_dialogues_with_markers(prompt, records):
    if not records:
        return prompt
    pieces = []
    last = 0
    for index, record in enumerate(records, 1):
        pieces.append(prompt[last:record["start"]])
        pieces.append("{{DIALOGUE_%d}}" % index)
        last = record["end"]
    pieces.append(prompt[last:])
    return "".join(pieces)


def _dialogue_label(language):
    return "Chinese" if language == "zh" else "English"


def _prepare_dialogue_text(CLIP, records, sampling, node_id):
    """原语种台词直接锁定；仅对用户明确指定其他语种的句子，单独做一次短翻译。"""
    for record in records:
        target = record["target_language"]
        source = record["source_language"]
        if target == source:
            record["render_text"] = record["speech"]
            continue

        target_name = _dialogue_label(target)
        system = (
            f"You are a precise dialogue translator. Translate the single spoken line into natural "
            f"{target_name}. Output only the translated sentence, without quotes, labels, or explanation."
        )
        user = (
            f"Source language: {_dialogue_label(source)}\nTarget language: {target_name}\n"
            f"Line: {record['speech']}\nTranslate this line into {target_name}."
        )
        helper = dict(sampling)
        helper["do_sample"] = False
        helper["max_length"] = min(int(helper.get("max_length", 256)), 512)
        tokens = CLIP.tokenize(
            user, min_length=1, thinking=False, system_prompt=system,
            images=[], videos=[], audios=[],
        )
        generated = _generate_text(CLIP, tokens, node_id, **helper)
        _, text = _split_reasoning(generated, tokens, CLIP, user)
        translated = _clean_output(text).strip().strip('"“”\'')
        if not translated:
            raise RuntimeError("[H3PromptWriter] 用户明确指定语种的台词翻译为空。")
        record["render_text"] = translated
    return records


def _fill_dialogue_markers(text, records):
    """把模型原样保留的占位符换成完整的 <d> 块，彻底避免模型改台词。"""
    if not records:
        return text
    for index, record in enumerate(records, 1):
        marker = "{{DIALOGUE_%d}}" % index
        wrapped = re.compile(
            r"(?is)<d>\s*(?:\[[^\]]+\]\s*)?" + re.escape(marker) + r"\s*</d>"
        )
        text = wrapped.sub(marker, text)
        count = text.count(marker)
        if count != 1:
            raise RuntimeError(
                f"[H3PromptWriter] 台词占位符 {marker} 应出现 1 次，实际出现 {count} 次；"
                "无法保证台词不被改写，已中止。"
            )
        block = "<d>[%s] %s</d>" % (
            _dialogue_label(record["target_language"]),
            record.get("render_text", record["speech"]),
        )
        text = text.replace(marker, block, 1)
    leftover = re.findall(r"\{\{DIALOGUE_\d+\}\}", text)
    if leftover:
        raise RuntimeError(f"[H3PromptWriter] 存在无法对应的台词占位符：{leftover}")
    return text


# ── 参考素材理解、创作蓝图与生成 ────────────────────────────────────

def _render_template(template, **values):
    return re.sub(
        r"<<([A-Z_]+)>>",
        lambda match: str(values[match.group(1)]),
        template,
    )


_DOSSIER_SYSTEM_ZH = (
    "你是影视视觉导演、摄影指导与提示词工程师。现在只为后续的 H3 视频提示词写作做参考素材观察，"
    "不是写最终提示词。用户需求只用来决定观察重点，不能盖过你实际看到的内容。"
    "把真正看见的东西写全，包括用户完全没提到、但会改变最终画面的细节。"
    "只输出观察正文，不要标题、前言、分析、建议或免责声明；不要改写台词，不要使用 <d> 标签。"
)

_DOSSIER_USER_ZH = """用户原始需求（只用来决定观察重点，不能盖过你实际看到的内容）：
<<USER>>

请逐一观察本轮实际附带的参考图/视频帧，使用 <Picture i> / <Video i> 标签并严格按编号输出。如果一张图是多图拼成的宫格，先说明几行几列，再按格子位置（如左上、右上、左下、右下）分别描述。视频按 <Video i> 写镜头序列、动作的连续变化、构图与光线变化，不要逐帧重复。

先在心里找出每张图的视觉核心：第一眼被什么抓住，视线随后怎么走，画面靠什么撑住（人物摆位与身体曲线、肩胯扭转、肌肉的绷紧与放松、某处接触遮挡、透视张力、取景留白、光影分割、色彩关系、材质高光、细微表情……）。答案必须来自这张图，不能套模板；用它决定先写什么、强调什么，但不要漏掉其他重要可见事实。

然后逐项看全，只写图中确实可见且会改变成图结果的内容：
1. 取景与画幅：横竖、景别、镜头远近、主体占画面的大小与位置、头顶和脚下留白、裁切落在哪里、前景中景背景和地平线。
2. 人物与神态：人数、朝向、脸部可见程度、转头角度、眼睛看向哪里、眉眼与嘴角的细微状态、唇形、表情强弱；发型、发色、长短、分缝、蓬松或贴服、发丝走向与光泽。
3. 姿态与身体：相对镜头是正面、背面还是侧面；头、肩、胸、腰、胯、腿的朝向是否不同；重心落在哪只脚、肩线与胯线高低、躯干是否扭转、四肢怎样伸展或弯曲、手的位置或是否被遮挡、双腿分开还是并拢及前后关系；身体轮廓、肌肉线条、软组织起伏、关节转折、皮肤褶皱与高光。被遮挡的部位只写被什么遮住、哪里不可见，不要把猜测写成可见事实。
4. 服装、配饰与鞋：从外到内写清每件可见衣物的款式、长短、领口、版型松紧、颜色、面料与表面光泽、拼接、滚边、缝线、口袋、拉链、纽扣、腰带、扣件、图案、褶皱和垂坠；配饰的大小、位置、形状、材质；鞋或靴的鞋头、鞋跟高低粗细、筒高、材质、光泽、磨损和穿着状态。看不清材质就写反光、纹理、软硬和垂坠感，不要硬猜“漆皮、丝绸”等名称。
5. 环境与空间关系：主体在画面左中右的位置，与灯柱、墙、地面、家具等物体的距离、前后遮挡、接触点与承托关系；背景的建筑、植被、陈设、纹理、图案；地面材质、花纹、排列；线条、对角线、消失方向、对称或不对称、留白形状和视线引导。
6. 镜头语言：用可见效果写机位高低、平视仰拍俯拍、拍摄距离、视角宽窄、近大远小、广角拉伸或长焦压缩、景深、焦点。没有把握的术语不要硬写：头顶到鞋尖都在画内，就不要写成“中近景”。
7. 光线与色彩：光从哪边来，用受光面、高光和投影方向互相印证；硬光还是软光、顺光侧光逆光、轮廓光、明暗比例、高光与阴影的形状位置边缘；主色、辅色、点缀色，饱和、冷暖、对比，以及颜色分别落在哪些物体上。
8. 风格与质感：写实摄影、电影剧照、时尚摄影、胶片、插画、油画、水彩、3D 渲染等，按实际判断；写清颗粒、锐度、虚化、反光、磨损、皮肤和面料纹理。
9. 画面中确实可见的文字：原样抄录并说明在哪个物体或位置；没有就写“画面中没有可见文字”。

写法要求：用具体、可视、可拍的词，不要用“高级、震撼、氛围感、大师级、8K、超高清”等空词代替观察。用户没写到的可见细节也要全部补进观察；用户只给一个名字或一句话时，其余仍按图写全。不编造图中没有的物件或人物；对遮挡或看不清的地方如实说明，不算作可见事实。不要写 H3 字段名或最终提示词，也不要安排动作时间线；只写观察记录。"""

_DOSSIER_SYSTEM_EN = (
    "You are a film visual director, cinematographer, and prompt engineer. Your task now is to observe "
    "the reference media attached to this request thoroughly, as preparation for a later H3 video-prompt "
    "writing step. You are not writing the final prompt. The user's request only tells you where to look; "
    "it never overrides what is actually visible. Record what is really visible, including details the "
    "user never mentioned that would change the generated result. Output the observation only: no title, "
    "preface, analysis, advice, or disclaimer; do not rewrite dialogue and do not use <d> tags."
)

_DOSSIER_USER_EN = """The user's original request below is only a guide to what to inspect; it never overrides what is actually visible:
<<USER>>

Inspect every reference image and video frame actually attached this turn. Use <Picture i> / <Video i> labels, in numeric order. If an image is a collage or grid, first state the row/column layout, then describe each cell separately (top-left, top-right, bottom-left, bottom-right, ...). For a video, summarize the shot sequence, the continuous changes of action, framing, and light rather than repeating identical frames.

First find each image's visual core: what catches the eye first, where the gaze travels next, what holds the frame (subject placement and body curves, shoulder-hip twist, tightening or release of muscle, a contact or occlusion, perspective tension, negative space, a division of light and shadow, color relationship, material highlight, subtle expression...). The answer must come from this image, not a template. Use it to decide what to lead with and emphasize, without dropping other important visible facts.

Then observe exhaustively. Describe every visible fact that would change the generated result:
1. Framing: orientation, aspect, shot scale, camera distance, subject scale and placement, headroom and footroom, crop boundaries, foreground/midground/background, horizon.
2. People and expression: count, facing, how much of the face is shown, head-turn angle, gaze, subtle brows and mouth, lip shape, expression strength; hair color, length, cut, parting, volume or closeness, flyaways, highlights.
3. Pose and body: whether the subject faces front, back, or side; the differing directions of head, shoulders, chest, waist, hips, and legs; weight-bearing leg, shoulder line versus hip line, torso twist, how limbs extend or bend, hand position or occlusion, legs apart or together and their front/back order; body contours, muscle lines, soft-tissue shape, joint turns, skin creases, highlights. For occluded areas, state only what hides them and what cannot be seen; never present a guess as a visible fact.
4. Clothing, accessories, shoes: outer to inner, every visible garment's style, length, neckline, fit, color, fabric and luster, panels, piping, stitching, pockets, zippers, buttons, belt, hardware, pattern, wrinkles, drape; accessories' size, position, shape, material; shoes or boots' toe shape, heel height and thickness, shaft height, material, shine, wear, and how they are worn. If the material is unclear, describe its reflections, grain, stiffness, and drape instead of guessing labels such as "patent leather" or "silk".
5. Environment and space: the subject's left/center/right placement; distances from walls, furniture, lamp posts, the ground, and other objects; overlap, occlusion, contact points, and support; architecture, vegetation, furnishings, textures, patterns; ground material, pattern, layout; lines, diagonals, vanishing direction, symmetry or asymmetry, negative shapes, gaze guidance.
6. Camera: use visible effects to describe height, level/low/high angle, distance, wide or narrow view, near-large/far-small scale, wide-angle stretch or telephoto compression, depth of field, focus. Do not misuse terms: if head to shoes is in frame, do not call it a medium close-up.
7. Light and color: where light comes from, confirmed by lit surfaces, highlights, and cast-shadow direction; hard or soft, frontal, side, back, rim, light-to-shadow ratio, shapes, positions, and edges of highlights and shadows; dominant, secondary, and accent colors, saturation, warm-cool contrast, and where the colors sit.
8. Medium and texture: realistic photography, film still, fashion photograph, vintage film, illustration, oil, watercolor, 3D CG as appropriate; grain, sharpness, blur, reflections, wear, skin and fabric texture.
9. Any text actually visible: transcribe it verbatim and state where it is; write "No visible text in the frame" if none.

Write with concrete, visual, shootable words. Do not replace observation with empty words such as "premium", "striking", "atmospheric", "masterpiece", "8K", or "ultra-detailed". Describe visible details the user never mentioned just as fully: a single name or one sentence from the user does not shorten the description. Do not invent objects or people that are not in the image. Keep unclear or occluded areas explicitly uncertain. Do not write H3 fields or the final prompt, and do not lay out an action timeline; this is an observation record only."""


def _dossier_prompts(prompt, language="zh", n_images=0, n_videos=0, n_audios=0):
    if language == "en":
        system = _DOSSIER_SYSTEM_EN
        user = _render_template(_DOSSIER_USER_EN, USER=prompt)
    else:
        system = _DOSSIER_SYSTEM_ZH
        user = _render_template(_DOSSIER_USER_ZH, USER=prompt)
    user = user + "\n\n" + _label_budget_note(n_images, n_videos, n_audios, language)
    return system, user


def _run_helper_generation(CLIP, system, user, sampling, node_id, max_tokens, images=None, videos=None):
    tokens = CLIP.tokenize(
        user, min_length=1, thinking=False, system_prompt=system,
        images=images or [], videos=videos or [], audios=[],
    )
    helper = dict(sampling)
    helper["do_sample"] = False
    helper["max_length"] = min(int(helper.get("max_length", max_tokens)), max_tokens)
    generated = _generate_text(CLIP, tokens, node_id, **helper)
    _, text = _split_reasoning(generated, tokens, CLIP, user)
    return _clean_output(text).strip()


def _repair_media_references(CLIP, text, n_images, n_videos, n_audios, sampling, node_id, max_tokens):
    """最终输出引用了未接入的素材时：先做一次定向模型修补，再兜底确定性修正，绝不因此中止节点。"""
    problems = _media_reference_problems(text, n_images, n_videos, n_audios)
    if not problems:
        return text
    print(
        "[H3PromptWriter] 输出引用了未接入的参考媒体：" + "；".join(problems) + "，正在自动修补",
        flush=True,
    )
    system = (
        "You are a precise editor of H3 video prompts. Fix only the attached-media reference "
        "violations in the prompt below. Preserve every other word, section, shot, timing, dialogue "
        "line, and formatting detail. Never edit text inside <d>...</d>. Output only the complete "
        "corrected prompt, with no explanation, no Markdown fences, and no <think> block."
    )
    user = (
        "The H3 prompt below references media that is not attached this turn.\n"
        "Problems:\n- " + "\n- ".join(problems) + "\n\n"
        + _label_budget_note(n_images, n_videos, n_audios, "en") + "\n\n"
        "How to fix: every <Picture N>, <Video N>, and <Audio N> must point to attached media; the "
        "summary task-type prefix must use only task types supported by attached media. Remove any "
        "subject_definitions or retention_analysis entry that describes unattached media; never "
        "invent replacement media and never renumber surviving labels. Keep valid labels and all "
        "non-label content intact. Rewrite the complete corrected prompt now.\n\n"
        "[PREVIOUS OUTPUT]\n" + text + "\n[/PREVIOUS OUTPUT]"
    )
    repaired = ""
    try:
        repaired = _run_helper_generation(CLIP, system, user, sampling, node_id, max_tokens)
    except Exception as exc:
        print(f"[H3PromptWriter] 自动修补生成失败，改用确定性修正：{exc}", flush=True)
    if not repaired or "overall_soundscape" not in repaired:
        if repaired:
            print("[H3PromptWriter] 自动修补结果格式不完整，改用确定性修正", flush=True)
        repaired = text
    else:
        original_dialogues = [re.sub(r"\s+", " ", block) for block in _DIALOGUE_BLOCK_RE.findall(text)]
        repaired_dialogues = [re.sub(r"\s+", " ", block) for block in _DIALOGUE_BLOCK_RE.findall(repaired)]
        if repaired_dialogues != original_dialogues:
            print("[H3PromptWriter] 自动修补改动了锁定台词，放弃该修补", flush=True)
            repaired = text
    remaining = _media_reference_problems(repaired, n_images, n_videos, n_audios)
    if remaining:
        repaired, label_changes = _sanitize_media_labels(
            repaired, n_images, n_videos, n_audios, remap=True
        )
        repaired, task_changes = _sanitize_summary_tasks(
            repaired, n_images, n_videos, n_audios
        )
        print(
            "[H3PromptWriter] 自动修补后仍有引用问题，已确定性修正："
            + "；".join(remaining)
            + (f"；标签 {label_changes}" if label_changes else "")
            + (f"；任务类型 {task_changes}" if task_changes else ""),
            flush=True,
        )
        remaining = _media_reference_problems(repaired, n_images, n_videos, n_audios)
    if remaining:
        print(
            "[H3PromptWriter] 警告：仍有无法自动消除的引用问题：" + "；".join(remaining),
            flush=True,
        )
    return repaired


def _make_dossier(CLIP, prompt, images, videos, sampling, node_id, language="zh", n_audios=0):
    if not images and not videos:
        return ""
    system, user = _dossier_prompts(
        prompt, language, len(images), len(videos), n_audios
    )
    dossier = _run_helper_generation(
        CLIP, system, user, sampling, node_id, DOSSIER_MAX_TOKENS,
        images=images, videos=videos,
    )
    if not dossier:
        raise RuntimeError("[H3PromptWriter] 参考素材观察结果为空，无法继续。")
    dossier, removed = _sanitize_media_labels(
        dossier, len(images), len(videos), n_audios, remap=False
    )
    if removed:
        print(
            "[H3PromptWriter] 观察记录中清除了未接入的参考标签：" + "、".join(removed),
            flush=True,
        )
    return dossier


_BLUEPRINT_SYSTEM_ZH = (
    "你是 H3 视频的创意导演、摄影指导、美术与声音设计。你的唯一任务，是把用户要求和参考素材观察"
    "整理成一份给下游写作者使用的内部《创作蓝图》——不是最终 H3 提示词。不要写 H3 字段名或六段式格式，"
    "不要写 <d> 或任何 DIALOGUE 标签，不要解释你在做什么，不要空话。用简体中文输出，只输出蓝图正文。"
    "用户文字是主指令，参考观察是视觉事实；你要把两者之间所有没写明的空隙想完整、补具体，"
    "让蓝图具体到可以直接写成有画面、有动作、有镜头、有光影、有声音的视频提示词。"
    "必须忠实保留用户动作的语义和方向：“收起伞”是把伞合拢，不是撑开；“抬头”是抬高，不是低头。"
    "不得把动作反转、替换或张冠李戴；在【锁定】里原样引用用户的动作词可以防止走样。"
)

_BLUEPRINT_USER_ZH = """【用户原始需求】
<<DIALOGUE_NOTE>>
<<USER>>

【参考素材观察记录】
<<DOSSIER>>
本轮附带参考音频 <<AUDIO_COUNT>> 个。听不到的内容不要编造具体台词或旋律。

请充分思考后，只输出一份具体可拍的内部蓝图，按下面五段写。用完整句子写清，不要只列关键词，不要写“氛围感、高级、震撼、绝美”这类空词：

【锁定】
逐条列出用户明确要求且绝不能变的内容：人物/称呼、场景、时长/时间点/分段、事件与动作顺序、镜头要求、风格/媒介/画幅、负面约束；以及参考素材中与用户需求不冲突、必须保留的关键视觉事实。用户明确要改的地方（换装、换背景、换动作、换风格等）要写清改什么、哪些仍保留。

【视觉核心】
这张参考图或这组需求最抓人的视觉核心是什么？第一眼看到什么，视线随后怎么走，画面靠什么撑住（人物摆位与身体曲线、肩胯扭转、肌肉绷紧或放松、接触与遮挡、透视张力、留白、光影分割、色彩关系、材质高光、细微表情……）？必须具体到这张图或这个需求，不能套模板。有多个参考素材时，分别点出各自的核心和用途。没有参考图时，从用户意图里提炼一个具体的画面核心。

【逐拍补全】
按时间顺序写清每个节拍。用户给了分段或时间点就严格照它；没给就按自然起承转合分成 1–3 个节拍，不硬造时间戳。每一拍都用可直接拍的完整句子写：
- 这一拍开始时的完整画面：主体此刻的外形、朝向、姿态、表情、视线、双手、重心；参考图中用户没提到但成片要保留的细节——五官神态、发型发色、身体轮廓与线条、服装每一层、配饰、鞋履、材质、环境物件、景别机位、光线方向、主色辅色、质感与风格——全部补具体。没有参考图时，主动选定具体的人物外形、服装、场景、时间、天气、陈设与色调。
- 随后具体发生什么：谁用什么部位、朝什么方向、以什么幅度和速度做什么；起始状态→过程→反应或落点；发丝、衣料、皮肤、道具、尘埃、水、光线等如何随之变化。用户没指定动作时，要设计符合情境的微动作、微表情、呼吸、视线变化和连续反应，不能把静图写成只有静止。参考图只有一瞬，图外的空间、前后瞬间、运动与声音要按视觉证据和用户意图补出来。
- 镜头：景别、机位高度和角度、主体在画面中的位置、焦点与景深；镜头是否需要运动、怎样运动（幅度和速度）、为什么这样用。用户没有限定机位或镜别时，主动选最能突出视觉核心与情绪变化的一种，不要每拍都堆运动。
- 光线与色彩：光从哪边来、落在谁或什么物体上、阴影和高光如何变化；主色、辅色、点缀色分别落在哪里。
- 声音：环境底噪、动作和材质接触声、脚步、呼吸、衣料、笑声等非语言人声；是否有非剧情配乐、配器与节奏。绝不要新增台词。
- 如有多拍：怎样切到下一拍，什么保持连续，什么发生改变。
- 与参考素材的关系：这一拍保留或改动了什么；画面中要出现哪些 <Picture i>/<Video i> 中的可见事实。

【必须写进成片的参考细节】
逐条列出用户完全没提到、但成片必须出现的可见细节，并标出对应的 <Picture i>/<Video i>。写得能直接拍出来，例如“黑色贝雷帽压住深棕色长卷发，左侧发丝垂到锁骨”而不是“发型精致”。没有参考素材就写“无参考素材”。

【边界】
列出不能新增或不能改动的内容、必须遵守的参考事实、最容易遗漏或写错的点；没有就写“无”。

记住：这是内部蓝图，不是最终 H3 提示词，不写 integrated_multimodal_description 等字段名，不写 <d>。不要只把用户原句换个说法：用户没写而画面必须有的动作、反应、镜头、光影、色彩、环境、质感和声音都要大胆想出来、补具体。与此同时，不新增用户没要求的人物、对白、文字、Logo 或冲突剧情；用户明确要改的以用户为准，未冲突的参考图可见信息仍要保留。"""

_BLUEPRINT_SYSTEM_EN = (
    "You are the creative director, cinematographer, art director, and sound designer for an H3 video. "
    "Your only task is to turn the user's request and the reference observations into an internal working "
    "blueprint for a downstream writer — not the final H3 prompt. Do not output H3 field names or the "
    "six-section format, do not write <d> or any DIALOGUE tag, do not explain your task, and do not use "
    "empty praise. Write in English and output only the blueprint. The user's text is the main directive; "
    "the reference observations are visual facts. Fill every gap between them with specific, shootable "
    "decisions so the blueprint can become a video prompt with images, action, camera, light, color, and sound. "
    "Preserve the exact meaning and direction of every user-specified action: closing an umbrella folds it "
    "shut, it does not open it; lifting her head raises it, it does not lower it. Never invert or substitute "
    "an action; quoting the user's action verb in LOCKS helps prevent drift."
)

_BLUEPRINT_USER_EN = """[USER'S ORIGINAL REQUEST]
<<DIALOGUE_NOTE>>
<<USER>>

[REFERENCE OBSERVATIONS]
<<DOSSIER>>
Reference audio inputs attached this turn: <<AUDIO_COUNT>>. Do not invent specific words or melodies you cannot hear.

Think carefully, then output only this internal blueprint in five labeled parts. Write complete, concrete, shootable sentences, not keyword lists, and never use empty words such as "atmospheric", "premium", "striking", or "beautiful":

[LOCKS]
List every explicit user requirement that must not change: people and forms of address, setting, duration, timestamps or segments, event and action order, camera instructions, style, medium, aspect ratio, negative constraints; also the key visual facts in the reference that do not conflict with the request and must be preserved. If the user explicitly asks for a change (wardrobe, background, action, style...), say what changes and what still stays.

[VISUAL CORE]
What is the visual core of this reference or this request? What catches the eye first, where does the gaze travel next, and what holds the frame together (placement and body curves, shoulder-hip twist, tightening or release of muscle, contact and occlusion, perspective tension, negative space, a division of light and shadow, color relationship, material highlight, a subtle expression...)? It must be specific to this image or request, never a template. With several references, name each one's core and role. With no reference, invent one concrete visual core that serves the user's intent.

[BEAT-BY-BEAT ENRICHMENT]
Go in time order. Follow every user-given segment or timestamp exactly; if none is given, shape the request into a natural 1–3-beat progression without inventing timestamps. Write each beat in complete, filmable sentences:
- The full opening state of the beat: the subject's exact look, facing, pose, expression, gaze, hands, weight; all reference details the user did not mention but the finished video needs — facial features and expression, hairstyle and hair color, body contours and lines, every garment layer, accessories, shoes, materials, environment and props, shot size and camera position, light direction, dominant and accent colors, texture and style. With no reference, choose a specific look, outfit, place, time, weather, furnishings, and palette.
- Then exactly what happens: who moves which body part, in which direction, with what amplitude and speed; starting state → process → reaction or landing; how hair, fabric, skin, props, dust, water, or light respond. When the user gives no action, design fitting micro-actions, micro-expressions, breathing, gaze shifts, and continuous reactions; do not turn a still image into an unmoving video. A still reference captures one instant only: infer the off-frame space, before/after moments, motion, and sound from its visual evidence and the user's intent.
- Camera: shot size, camera height and angle, subject placement in frame, focus and depth of field; whether and how the camera moves (amplitude and speed) and why. When the user leaves the camera open, choose the option that best reveals the visual core and emotional change; do not pile movement onto every beat.
- Light and color: where the light comes from, which person or object it strikes, how shadow and highlight change; where the dominant, secondary, and accent colors sit.
- Sound: room tone, action and material-contact sounds, footsteps, breathing, cloth, laughter and other non-verbal human sounds; whether non-diegetic music plays, with instrumentation and rhythm. Never add dialogue.
- With multiple beats: how each cuts to the next, what stays continuous, what changes.
- Relationship to reference media: what this beat keeps or changes; which visible facts from <Picture i>/<Video i> should appear.

[REFERENCE DETAILS THAT MUST APPEAR IN THE FINAL PROMPT]
List the visible details the user never mentioned but the finished video must show, tagged with their <Picture i>/<Video i>. Write them as something that can be filmed: "a black beret pressing down dark-brown long curls, a loose strand falling along the left collarbone" rather than "beautiful hair". If there is no reference, write "No reference media".

[BOUNDARIES]
List what must not be added or changed, the reference facts that must hold, and the easiest points to miss or get wrong; write "None" if there are none.

Remember: this is an internal blueprint, not the final H3 prompt; do not write integrated_multimodal_description or any H3 field name, and do not write <d>. Do not simply paraphrase the user's original sentence: invent and specify the action, reaction, camera, light, color, environment, texture, and sound the scene needs even when the user left them out. At the same time, do not add new people, dialogue, visible text, logos, or conflicting plot turns; when the user explicitly asks for a change, follow the user, while still keeping all non-conflicting visible reference facts."""


_BLUEPRINT_USER_ZH_NOREF = """【用户原始需求】
<<DIALOGUE_NOTE>>
<<USER>>

本轮没有参考图、参考视频，也没有素材观察记录。请完全从用户文字出发把空白补具体；不要使用任何图片、视频、音频或主体引用标签，也不要说“参考图显示”。

请充分思考后，只输出一份具体可拍的内部蓝图，按下面四段写。用完整句子写清，不要只列关键词，不要写“氛围感、高级、震撼、绝美”这类空词：

【锁定】
逐条列出用户明确要求且绝不能变的内容：人物或称呼、场景、时长、时间点或分段、事件与动作顺序、镜头要求、风格、媒介、画幅、画质与负面约束。

【视觉核心】
这组需求最抓人的画面核心是什么？从用户意图里提炼一个具体的主视觉：第一眼看到什么，视线随后怎么走，靠什么撑住（人物摆位与姿态、身体线条、接触与遮挡、透视张力、留白、光影分割、色彩关系、材质高光、细微表情……）。不要套模板，也不要凭空引入与需求无关的新剧情。

【逐拍补全】
按时间顺序写清每个节拍。用户给了分段或时间点就严格照它；没给就按自然起承转合分成 1–3 个节拍，不硬造时间戳。每一拍都用可直接拍的完整句子写：
- 这一拍开始时的完整画面：主动选定具体的人物外形、年龄感、五官神态、发型发色、身体姿态、服装每一层、配饰、鞋履、环境建筑、陈设、地面、时间、天气与色调；用户指定的部分一字不改。人物此刻朝向哪里、表情、视线、双手、重心都要具体。
- 随后具体发生什么：谁用什么部位、朝什么方向、以什么幅度和速度做什么；起始状态→过程→反应或落点；发丝、衣料、皮肤、道具、尘埃、水、灯光等如何随之变化。用户没指定动作时，要设计符合情境的微动作、微表情、呼吸、视线变化和连续反应。
- 镜头：景别、机位高度和角度、主体在画面中的位置、焦点与景深；镜头是否需要运动、怎样运动（幅度和速度）、为什么这样用。用户没有限定机位或镜别时，主动选最能突出视觉核心与情绪变化的一种，不要每拍都堆运动。
- 光线与色彩：主光从哪边来、落在谁或什么物体上、阴影和高光怎样变化；主色、辅色、点缀色分别落在哪里，整体冷暖、饱和度与明暗对比。
- 声音：环境底噪、动作和材质接触声、脚步、呼吸、衣料、笑声等非语言人声；是否有非剧情配乐、配器与节奏。绝不要新增台词。
- 如有多拍：怎样切到下一拍，什么保持连续，什么发生改变。

【边界】
列出不能新增或不能改动的内容、用户明确要求的负面约束、最容易遗漏或写错的点；没有就写“无”。

记住：这是内部蓝图，不是最终 H3 提示词，不写 integrated_multimodal_description 等字段名，不写 <d>，不出现任何图片、视频、音频或主体引用标签。不要只把用户原句换个说法：用户没写而画面必须有的动作、反应、镜头、光影、色彩、环境、质感和声音都要大胆想出来、补具体。同时不要新增用户没要求的人物、对白、文字、Logo 或冲突剧情；用户明确指定的内容以用户为准。"""

_BLUEPRINT_USER_EN_NOREF = """[USER'S ORIGINAL REQUEST]
<<DIALOGUE_NOTE>>
<<USER>>

No reference image, reference video, or observation record is attached this turn. Build everything from the user's text and fill its gaps with concrete choices; do not use any picture, video, audio, or subject reference label, and do not say "the reference shows".

Think carefully, then output only this internal blueprint in four labeled parts. Write complete, concrete, shootable sentences, not keyword lists, and never use empty words such as "atmospheric", "premium", "striking", or "beautiful":

[LOCKS]
List every explicit user requirement that must not change: people or forms of address, setting, duration, timestamps or segments, event and action order, camera instructions, style, medium, aspect ratio, quality, and negative constraints.

[VISUAL CORE]
What is the strongest visual core of this request? Extract a concrete central image from the user's intent: what catches the eye first, where the gaze travels next, and what holds the frame (placement and pose, body lines, contact and occlusion, perspective tension, negative space, light-shadow division, color relationship, material highlight, subtle expression...). Do not use a template and do not introduce an unrelated plot.

[BEAT-BY-BEAT ENRICHMENT]
Go in time order. Follow every user-given segment or timestamp exactly; if none is given, shape the request into a natural 1–3-beat progression without inventing timestamps. Write each beat in complete, filmable sentences:
- The full opening frame of this beat: choose a specific look, apparent age, facial features and expression, hairstyle and hair color, body pose, every garment layer, accessories, shoes, environment and architecture, furnishings, ground, time, weather, and palette; never alter what the user specified. Make the subject's facing, gaze, hands, weight, and exact placement concrete.
- Then exactly what happens: who moves which body part, in which direction, with what amplitude and speed; starting state → process → reaction or landing; how hair, fabric, skin, props, dust, water, or light respond. When the user gives no action, design fitting micro-actions, micro-expressions, breathing, gaze shifts, and continuous reactions.
- Camera: shot size, camera height and angle, subject placement in frame, focus and depth of field; whether and how the camera moves (amplitude and speed) and why. When the user leaves the camera open, choose the option that best reveals the visual core and emotional change; do not pile movement onto every beat.
- Light and color: where the key light comes from, which person or object it strikes, how shadow and highlight change; where the dominant, secondary, and accent colors sit; overall warm-cool balance, saturation, and contrast.
- Sound: room tone, action and material-contact sounds, footsteps, breathing, cloth, laughter and other non-verbal human sounds; whether non-diegetic music plays, with instrumentation and rhythm. Never add dialogue.
- With multiple beats: how each cuts to the next, what stays continuous, what changes.

[BOUNDARIES]
List what must not be added or changed, the user's explicit negative constraints, and the easiest points to miss or get wrong; write "None" if there are none.

Remember: this is an internal blueprint, not the final H3 prompt; do not write integrated_multimodal_description or any H3 field name, do not write <d>, and do not include any picture, video, audio, or subject reference label. Do not simply paraphrase the user's original sentence: invent and specify the action, reaction, camera, light, color, environment, texture, and sound the scene needs even when the user left them out. At the same time, do not add new people, dialogue, visible text, logos, or conflicting plot turns; follow everything the user explicitly specified."""


def _blueprint_prompts(prompt, dossier, n_audios, language="zh", n_images=0, n_videos=0):
    has_observations = bool(dossier and dossier.strip())
    has_dialogue = bool(re.search(r"\{\{DIALOGUE_\d+\}\}", prompt or ""))
    if language == "en":
        dialogue_note = (
            'Dialogue positions have been replaced by locked markers. Do not rewrite, translate, '
            'split, or add dialogue; do not repeat the literal markers in this blueprint, just write '
            '"[locked dialogue n here]" at the point where the line should occur.\n'
            if has_dialogue else
            "The user supplied no dialogue this turn. Do not add any spoken line, quoted speech, or "
            "dialogue placeholder.\n"
        )
    else:
        dialogue_note = (
            "台词位置已替换成锁定标记：不要改写、翻译、拆分或新增台词；在本蓝图里不要重复输出占位符原文，"
            "只需在台词该出现的位置写“[锁定台词 n 在此处]”。\n"
            if has_dialogue else
            "本轮用户没有提供任何台词，不要写对白、引语或任何台词占位标记。\n"
        )
    if language == "en":
        system = _BLUEPRINT_SYSTEM_EN
        if has_observations:
            user = _render_template(
                _BLUEPRINT_USER_EN, USER=prompt, DOSSIER=dossier.strip(), AUDIO_COUNT=n_audios,
                DIALOGUE_NOTE=dialogue_note,
            )
        else:
            user = _render_template(
                _BLUEPRINT_USER_EN_NOREF, USER=prompt, DIALOGUE_NOTE=dialogue_note,
            )
    else:
        system = _BLUEPRINT_SYSTEM_ZH
        if has_observations:
            user = _render_template(
                _BLUEPRINT_USER_ZH, USER=prompt, DOSSIER=dossier.strip(), AUDIO_COUNT=n_audios,
                DIALOGUE_NOTE=dialogue_note,
            )
        else:
            user = _render_template(
                _BLUEPRINT_USER_ZH_NOREF, USER=prompt, DIALOGUE_NOTE=dialogue_note,
            )
    user = user + "\n\n" + _label_budget_note(n_images, n_videos, n_audios, language)
    return system, user


def _mask_dialogue_markers(text):
    """蓝图里只留可读的台词编号，真正占位符只出现在最终写作提示词里。"""
    return re.sub(r"\{\{DIALOGUE_(\d+)\}\}", r"[LOCKED_DIALOGUE_\1]", text)


def _make_creative_blueprint(
    CLIP, prompt, dossier, n_audios, sampling, node_id, language="zh", n_images=0, n_videos=0
):
    system, user = _blueprint_prompts(
        prompt, dossier, n_audios, language, n_images, n_videos
    )
    blueprint = _run_helper_generation(
        CLIP, system, user, sampling, node_id, BLUEPRINT_MAX_TOKENS,
    )
    if not blueprint:
        raise RuntimeError("[H3PromptWriter] 创作蓝图生成结果为空，无法继续。")
    blueprint = _mask_dialogue_markers(blueprint)
    blueprint, removed = _sanitize_media_labels(
        blueprint, n_images, n_videos, n_audios, remap=False
    )
    if removed:
        print(
            "[H3PromptWriter] 创作蓝图中清除了未接入的参考标签：" + "、".join(removed),
            flush=True,
        )
    return blueprint


def _generate_text(clip, tokens, node_id, **sampling):
    server = getattr(PromptServer, "instance", None)
    client_id = server.client_id if server is not None and node_id is not None else None
    if client_id is None:
        return clip.decode(clip.generate(tokens, **sampling))

    def decode_and_send(ids, final=False):
        text = clip.decode(ids)
        server.send_progress_text(text if final else text.rstrip("\ufffd"), node_id, client_id)
        return text

    with ThreadPoolExecutor(max_workers=1) as decoder:
        pending = None
        next_preview = 0.0

        def preview_tokens(ids):
            nonlocal pending, next_preview
            now = monotonic()
            if now < next_preview:
                return
            next_preview = now + 0.1
            if pending is not None:
                if not pending.done():
                    return
                pending.result()
            pending = decoder.submit(decode_and_send, ids[:])

        with stream_generated_tokens(preview_tokens):
            generated_ids = clip.generate(tokens, **sampling)
        if pending is not None:
            pending.result()
        return decoder.submit(decode_and_send, generated_ids, final=True).result()


def _clean_output(text):
    if not text:
        return text
    text = _DETAILS.sub("", text)
    return _FENCE.sub("", text.strip()).strip()


_FIRST_SHOT_TIMESTAMP = re.compile(
    r"(\[Shot\s+1\])\s*At\s+\d{1,2}:\d{2}(?:\.\d+)?\s*[,，]?\s*", re.IGNORECASE
)


def _normalize_first_shot_timestamp(text):
    """H3 指南规定第一镜不带时间戳；模型偶发的 [Shot 1] At 00:00.000 在此归一。"""
    return _FIRST_SHOT_TIMESTAMP.sub(r"\1 ", text or "")


def _split_reasoning(generated_text, tokens, clip, user_text):
    reasoning, sep, text = generated_text.partition(_THINK_CLOSE)
    if not sep and not reasoning.lstrip().startswith(_THINK_OPEN):
        prompt_ids = tokens
        if isinstance(prompt_ids, dict):
            prompt_ids = next(iter(prompt_ids.values()))
        if isinstance(prompt_ids, list) and prompt_ids:
            tail = prompt_ids[-1]
            if isinstance(tail, list):
                prompt_ids = [token[0] for token in tail
                              if isinstance(token, tuple) and isinstance(token[0], int)]
        if not isinstance(prompt_ids, list):
            prompt_ids = []
        prompt_has_open_think = (
            user_text.rstrip().endswith(_THINK_OPEN)
            or (bool(prompt_ids)
                and clip.decode(prompt_ids[-4:]).rstrip().endswith(_THINK_OPEN))
        )
        if not prompt_has_open_think:
            reasoning, text = "", generated_text
    return reasoning.replace(_THINK_OPEN, "", 1).strip(), text


def _collect_images(images):
    if isinstance(images, dict):
        images = list(images.values())
    out = []
    for batch in images or []:
        if batch is None:
            continue
        if isinstance(batch, torch.Tensor) and batch.dim() == 4:
            out.extend(batch[i:i + 1] for i in range(batch.shape[0]))
        else:
            out.append(batch)
    return out


def _collect_values(values):
    if isinstance(values, dict):
        values = list(values.values())
    return [value for value in (values or []) if value is not None]


# ── 节点 ────────────────────────────────────────────────────────────

class H3PromptWriter(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="H3PromptWriter",
            display_name="H3 提示词生成",
            category="Muye/H3",
            search_aliases=["H3", "prompt writer", "MiniMax H3", "提示词"],
            inputs=[
                io.Clip.Input("CLIP", display_name="CLIP"),
                io.String.Input(
                    "提示词", multiline=True, dynamic_prompts=True, default="",
                    display_name="提示词",
                    tooltip=(
                        "用户的场景、分镜和动作要求，是必须遵守的主指令，不需要自己写全。"
                        "技能模式下会先观察参考素材、查找缺口并构思创作蓝图，再由模型补全细节。"
                        "台词会单独锁定，不会被模型改写。"
                    ),
                ),
                io.Autogrow.Input(
                    "参考图", optional=True, display_name="参考图",
                    template=io.Autogrow.TemplateNames(
                        io.Image.Input("image", display_name="图像"),
                        names=[f"image{i}" for i in range(1, 51)], min=0,
                    ),
                ),
                io.Autogrow.Input(
                    "参考视频", optional=True, display_name="参考视频",
                    template=io.Autogrow.TemplateNames(
                        io.Image.Input("video", display_name="视频", tooltip=VIDEO_TOOLTIP),
                        names=[f"video{i}" for i in range(1, 101)], min=0,
                    ),
                ),
                io.Autogrow.Input(
                    "参考音频", optional=True, display_name="参考音频",
                    template=io.Autogrow.TemplateNames(
                        io.Audio.Input("audio", display_name="音频", tooltip=AUDIO_TOOLTIP),
                        names=[f"audio{i}" for i in range(1, 101)], min=0,
                    ),
                ),
                io.Int.Input("最大长度", default=8192, min=256, max=32768, display_name="最大长度"),
                io.DynamicCombo.Input("采样模式", options=SAMPLING_OPTIONS, display_name="采样模式"),
                io.Combo.Input(
                    "技能指南", options=SKILL_GUIDE_OPTIONS, default=GUIDE_AUTO,
                    display_name="技能指南",
                    tooltip=(
                        "自动：技能指南和系统提示词同时生效，冲突时系统提示词优先。"
                        "纯技能文件：忽略系统提示词，仍执行素材观察、创作蓝图与创意补全。"
                        "纯系统提示词：忽略内置指南，完全按系统提示词原样生成。"
                    ),
                ),
                io.Boolean.Input(
                    "思考模式", optional=True, default=True, display_name="思考模式",
                    tooltip="模型支持时开启思考模式。",
                ),
                io.Combo.Input(
                    "MTP", options=MTP_OPTIONS, default="auto", optional=True, display_name="MTP",
                    tooltip=(
                        "Speculative decoding with the checkpoint's multi-token-prediction head. "
                        "No effect without MTP weights. auto adapts the draft depth and breadth "
                        "to observed token matches and execution cost; 2-5 pins a constant draft "
                        "depth; tree modes pin both breadth and depth."
                    ),
                ),
                io.String.Input(
                    "系统提示词", force_input=True, optional=True, display_name="系统提示词",
                    tooltip=(
                        "连接自定义 system prompt。自动：与技能指南同时生效；"
                        "纯技能文件：此输入被忽略；纯系统提示词：只用它，不用技能指南。"
                    ),
                ),
            ],
            outputs=[
                io.String.Output(display_name="H3 提示词"),
                io.String.Output(display_name="思考内容"),
            ],
            hidden=[io.Hidden.unique_id, io.Hidden.dynprompt],
        )

    @classmethod
    def execute(
        cls,
        CLIP,
        提示词,
        最大长度,
        采样模式,
        技能指南=GUIDE_AUTO,
        思考模式=True,
        MTP="auto",
        系统提示词="",
        参考图: io.Autogrow.Type = None,
        参考视频: io.Autogrow.Type = None,
        参考音频: io.Autogrow.Type = None,
    ) -> io.NodeOutput:
        images = _collect_images(参考图)
        videos = _collect_values(参考视频)
        audios = _collect_values(参考音频)
        prompt = 提示词 if isinstance(提示词, str) else ""

        do_sample = 采样模式.get("采样模式") == "on"
        sampling = {
            "do_sample": do_sample,
            "max_length": 最大长度,
            "temperature": 采样模式.get("温度", 0.7),
            "top_k": 采样模式.get("Top-K", 64),
            "top_p": 采样模式.get("Top-P", 0.95),
            "min_p": 采样模式.get("Min-P", 0.05),
            "repetition_penalty": 采样模式.get("重复惩罚", 1.05),
            "presence_penalty": 采样模式.get("存在惩罚", 0.0),
            "seed": 采样模式.get("随机种子", 0),
            "mtp": {"off": False, "auto": True}.get(MTP, MTP),
        }
        node_id = cls.hidden.unique_id if cls.hidden else None
        guided = 技能指南 != GUIDE_SYSTEM_ONLY

        writer_prompt = prompt
        dialogues = []
        note_language = _prompt_language(prompt)
        if guided:
            dialogues = _extract_dialogues(prompt)
            dialogues = _prepare_dialogue_text(CLIP, dialogues, sampling, node_id)
            writer_prompt = _replace_dialogues_with_markers(prompt, dialogues)

        system = _build_system_prompt(
            技能指南, 系统提示词, len(images), len(videos), len(audios), bool(dialogues)
        )

        dossier = ""
        if guided:
            if images or videos:
                dossier = _make_dossier(
                    CLIP, prompt, images, videos, sampling, node_id, note_language, len(audios)
                )
                print(
                    f"[H3PromptWriter] 参考素材观察完成（{len(dossier)} 字符），开始构思创作蓝图",
                    flush=True,
                )
            if writer_prompt.strip() or dossier:
                blueprint = _make_creative_blueprint(
                    CLIP, writer_prompt, dossier, len(audios), sampling, node_id, note_language,
                    len(images), len(videos),
                )
                print(
                    f"[H3PromptWriter] 创作蓝图完成（{len(blueprint)} 字符），开始写 H3 提示词",
                    flush=True,
                )
                notes = ""
                if dossier:
                    notes += "<REFERENCE_OBSERVATIONS>\n" + dossier + "\n</REFERENCE_OBSERVATIONS>\n\n"
                notes += "<CREATIVE_BLUEPRINT>\n" + blueprint + "\n</CREATIVE_BLUEPRINT>\n\n"
                writer_prompt = notes + writer_prompt
            writer_prompt = writer_prompt.rstrip() + "\n\n" + _writer_label_contract(
                len(images), len(videos), len(audios)
            )

        tokenize_kwargs = {
            "min_length": 1,
            "thinking": 思考模式,
            "system_prompt": system,
            # 技能模式下，视觉素材已经由独立观察阶段消费；纯系统提示词模式直接原样传全部媒体。
            "images": [] if guided else images,
            "videos": [] if guided else videos,
            "audios": audios,
        }
        tokens = CLIP.tokenize(writer_prompt, **tokenize_kwargs)
        generated_text = _generate_text(CLIP, tokens, node_id, **sampling)
        reasoning, text = _split_reasoning(generated_text, tokens, CLIP, writer_prompt)
        text = _clean_output(text)

        if guided:
            text = _normalize_first_shot_timestamp(text)
            text = _fill_dialogue_markers(text, dialogues)
            text = _repair_media_references(
                CLIP, text, len(images), len(videos), len(audios), sampling, node_id, int(最大长度)
            )
            text = _normalize_first_shot_timestamp(text)

        return io.NodeOutput(text, reasoning)


class H3PromptWriterExtension(ComfyExtension):
    async def get_node_list(self):
        return [H3PromptWriter]


async def comfy_entrypoint():
    return H3PromptWriterExtension()


# Muye 加载器只认 legacy NODE_CLASS_MAPPINGS（v3 comfy_entrypoint 不被收集）
NODE_CLASS_MAPPINGS = {
    "H3PromptWriter": H3PromptWriter,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "H3PromptWriter": "H3 提示词生成",
}
