"""Stream the local training weights layer by layer for CPU-only testing."""

from pathlib import Path


def load_cpu_component(folder, cls):
    import torch
    from accelerate import init_empty_weights
    from accelerate.hooks import AlignDevicesHook, add_hook_to_module, attach_align_device_hook
    from accelerate.utils import OffloadedWeightsLoader
    from safetensors import safe_open

    folder = Path(folder)
    checkpoint = folder / (
        "diffusion_pytorch_model.safetensors"
        if hasattr(cls, "load_config")
        else "model.safetensors"
    )
    # Parameters stay on meta until a layer runs; no full-model FP32 allocation.
    # Keep non-persistent buffers (e.g. CLIP position_ids) initialized on CPU.
    with init_empty_weights(include_buffers=False):
        if hasattr(cls, "load_config"):
            model = cls.from_config(cls.load_config(folder))
        else:
            model = cls(cls.config_class.from_pretrained(folder, local_files_only=True))
    # The export's config may initialize some parameters in BF16. Meta tensors
    # must all advertise FP32 as well, since layers inspect each other's dtype.
    model.float().eval().requires_grad_(False)
    index = {}
    with safe_open(checkpoint, framework="pt", device="cpu") as weights:
        keys = set(weights.keys())
        used = set()
        for name, tensor in model.state_dict().items():
            key = name
            # T5's saved shared embedding also serves the encoder's embedding.
            if key == "encoder.embed_tokens.weight" and key not in keys:
                key = "shared.weight"
            if key not in keys or list(tensor.shape) != weights.get_slice(key).get_shape():
                raise ValueError(f"{folder.name} 权重缺失或尺寸不匹配：{name}")
            index[name] = {"safetensors_file": str(checkpoint), "weight_name": key}
            if tensor.is_floating_point():
                index[name]["dtype"] = "float32"
            used.add(key)
        if keys - used:
            raise ValueError(f"{folder.name} 含未识别的权重：{sorted(keys - used)[:3]}")
    # Read directly from the original safetensors; do not rewrite/copy the model.
    weights_map = OffloadedWeightsLoader(index=index, device="cpu")
    add_hook_to_module(model, AlignDevicesHook(execution_device="cpu", io_same_device=True))
    attach_align_device_hook(
        model,
        execution_device=torch.device("cpu"),
        offload=True,
        weights_map=weights_map,
        offload_buffers=True,
    )
    return model
