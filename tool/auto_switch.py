from __future__ import annotations

from comfy_api.latest import io

MISSING = object()


class 自动切换(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        template = io.MatchType.Template("muye_auto_switch")
        return io.Schema(
            node_id="MuyeAutoSwitch",
            display_name="🔀 自动切换",
            category="Muye/工具",
            search_aliases=["switch", "切换", "ab", "自动切换"],
            description="AB 双路数据自动切换：开关开走 A、关走 B；"
                        "某一路未连接或上游无实际输出时自动兜底输出另一路；"
                        "两路都无效时输出 None。",
            inputs=[
                io.Boolean.Input("选择"),
                io.MatchType.Input("输入A", template=template, lazy=True, optional=True),
                io.MatchType.Input("输入B", template=template, lazy=True, optional=True),
            ],
            outputs=[
                io.MatchType.Output(template=template, display_name="输出"),
            ],
        )

    @classmethod
    def check_lazy_status(cls, 选择=True, 输入A=MISSING, 输入B=MISSING):
        if 输入A is MISSING and 输入B is MISSING:
            return []
        if 输入A is MISSING:
            return ["输入B"]
        if 输入B is MISSING:
            return ["输入A"]
        return ["输入A", "输入B"]

    @classmethod
    def execute(cls, 选择=True, 输入A=MISSING, 输入B=MISSING) -> io.NodeOutput:
        def _无效(v):
            return v is MISSING or v is None

        if _无效(输入A) and _无效(输入B):
            return io.NodeOutput(None)
        if 选择:
            return io.NodeOutput(输入A if not _无效(输入A) else 输入B)
        return io.NodeOutput(输入B if not _无效(输入B) else 输入A)


NODE_CLASS_MAPPINGS = {
    "MuyeAutoSwitch": 自动切换,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "MuyeAutoSwitch": "🔀 自动切换",
}
