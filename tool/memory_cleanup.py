import torch
import gc
import sys
import comfy.model_management as model_management


# ────────────────────────────────────────────────────────────
class AnyType(str):
    def __ne__(self, __value: object) -> bool:
        return False

any = AnyType("*")


def _unload_caption_models():
    """尽力卸载木叶 Caption 模型；找不到或不可用时跳过，不能拖垮显存释放节点本身。"""

    def try_module(key, mod):
        try:
            wrapper_cls = getattr(mod, "CaptionModelWrapper", None)
            if wrapper_cls is None:
                return None
            # 不要用 hasattr 探测 torch 自定义类：属性不存在时它会抛 RuntimeError，
            # 而不是返回 False。直接取 unload_all 并用外层 try 兜底。
            unload_all = getattr(wrapper_cls, "unload_all", None)
            if not callable(unload_all):
                return None
            freed = unload_all()
            print(f"[木叶·显存释放] 通过 {key} 找到并卸载 Caption 模型")
            return freed if freed is not None else 0
        except Exception as e:
            print(f"[木叶·显存释放] {key} Caption 模型卸载失败(忽略): {e}")
            return None

    mod_name = "image2prompt.model_loader"
    if mod_name in sys.modules:
        result = try_module(mod_name, sys.modules[mod_name])
        if result is not None:
            return result

    # 兜底：只扫描 image2prompt 相关模块。
    # 不要扫 torch.classes：里面有同名的 torch 自定义类，getattr 会抛
    # RuntimeError（Tried to instantiate class 'CaptionModelWrapper...'）。
    for key, mod in list(sys.modules.items()):
        if key == mod_name:
            continue
        if "image2prompt" not in key:
            continue
        try:
            if getattr(mod, "CaptionModelWrapper", None) is None:
                continue
        except Exception:
            continue
        result = try_module(key, mod)
        if result is not None:
            return result

    print("[木叶·显存释放] 未找到可用的 Caption model_loader，跳过")
    return 0


class 显存释放:
    """
    木叶节点 - 显存释放
    同时清理 ComfyUI 管理的模型和木叶自定义模型（CaptionModel）
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "value": (any, ),
            },
        }

    @classmethod
    def VALIDATE_INPUTS(s, **kwargs):
        return True

    RETURN_TYPES = (any, )
    FUNCTION = "cleanup"
    CATEGORY = "Muye/工具"

    def cleanup(self, **kwargs):
        print("[木叶·显存释放] 开始清理显存...")

        # 1. 先卸载木叶 Caption 模型（在 ComfyUI unload 之前，因为后面会清缓存）
        try:
            freed = _unload_caption_models()
        except Exception as e:
            print(f"[木叶·显存释放] Caption 清理跳过: {e}")
            freed = 0

        # 3. 卸载 ComfyUI 管理的所有模型
        try:
            model_management.unload_all_models()
            model_management.soft_empty_cache(True)
            print("[木叶·显存释放] ComfyUI 模型已卸载")
        except Exception as e:
            print(f"[木叶·显存释放] ComfyUI 模型卸载异常(可忽略): {e}")

        # 4. Caption 模型的 tensor 引用已断开，再清一轮
        gc.collect()
        try:
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
        except Exception:
            pass

        # 5. 再试一次卸载 ComfyUI 模型（有时需要两轮才能彻底清干净）
        try:
            model_management.unload_all_models()
            model_management.soft_empty_cache(True)
        except Exception:
            pass
        gc.collect()
        try:
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
        except Exception:
            pass

        # 6. 汇报
        if torch.cuda.is_available():
            used = torch.cuda.memory_allocated(0) / 1024**3
            print(f"[木叶·显存释放] 清理完成 | 当前显存占用: {used:.1f}GB")

        return (kwargs.get("value"),)


NODE_CLASS_MAPPINGS = {
    "显存释放": 显存释放,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "显存释放": "🦞 显存释放",
}
