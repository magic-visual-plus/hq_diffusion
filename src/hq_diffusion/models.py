"""SD3 Medium components shared by training, export and inference."""

import json
from pathlib import Path


def resolve_pretrained_folder(source, revision=None):
    path = Path(source).expanduser()
    if path.is_dir():
        return path.resolve()
    from huggingface_hub import snapshot_download

    return Path(
        snapshot_download(
            repo_id=str(source),
            revision=revision,
            allow_patterns=[
                "model_index.json",
                "transformer/*",
                "vae/*",
                "scheduler/*",
                "text_encoder/*",
                "text_encoder_2/*",
                "text_encoder_3/*",
                "tokenizer/*",
                "tokenizer_2/*",
                "tokenizer_3/*",
            ],
            ignore_patterns=["*.bin", "*.onnx", "*.msgpack", "*.h5"],
        )
    )


def load_training_tokenizers(path):
    """Use the saved JSON backend, or read official Medium tokenizer vocabulary files."""
    from transformers import CLIPTokenizerFast, PreTrainedTokenizerFast, T5TokenizerFast

    tokenizers = {}
    for name in ("tokenizer", "tokenizer_2", "tokenizer_3"):
        folder = Path(path) / name
        if not (folder / "tokenizer.json").is_file():
            cls = T5TokenizerFast if name == "tokenizer_3" else CLIPTokenizerFast
            tokenizers[name] = cls.from_pretrained(folder, local_files_only=True)
            continue
        config = json.loads((folder / "tokenizer_config.json").read_text(encoding="utf-8"))
        # Normalization and prefix-space handling are already inside tokenizer.json.
        options = {
            key: config[key]
            for key in (
                "bos_token",
                "eos_token",
                "unk_token",
                "pad_token",
                "model_max_length",
                "padding_side",
                "truncation_side",
                "clean_up_tokenization_spaces",
            )
            if key in config
        }
        extra = config.get("extra_special_tokens", config.get("additional_special_tokens", []))
        if isinstance(extra, list):
            options["additional_special_tokens"] = extra
        tokenizers[name] = PreTrainedTokenizerFast(
            tokenizer_file=str(folder / "tokenizer.json"), **options
        )
    return tokenizers


def load_sd3_pipeline(path, torch_dtype, transformer=None, inpaint=False):
    """Build from local components; don't infer old tokenizer classes from the index."""
    from diffusers import (
        AutoencoderKL,
        FlowMatchEulerDiscreteScheduler,
        SD3Transformer2DModel,
        StableDiffusion3InpaintPipeline,
        StableDiffusion3Pipeline,
    )
    from transformers import CLIPTextModelWithProjection, T5EncoderModel

    path = Path(path)
    components = load_training_tokenizers(path)
    for name, cls in (
        ("transformer", SD3Transformer2DModel),
        ("vae", AutoencoderKL),
        ("text_encoder", CLIPTextModelWithProjection),
        ("text_encoder_2", CLIPTextModelWithProjection),
        ("text_encoder_3", T5EncoderModel),
    ):
        components[name] = (
            transformer
            if name == "transformer" and transformer is not None
            else (
                cls.from_pretrained(
                    path / name,
                    torch_dtype=torch_dtype,
                    local_files_only=True,
                    low_cpu_mem_usage=True,
                )
            )
        )
    components["scheduler"] = FlowMatchEulerDiscreteScheduler.from_pretrained(
        path / "scheduler", local_files_only=True
    )
    cls = StableDiffusion3InpaintPipeline if inpaint else StableDiffusion3Pipeline
    return cls(**components)
