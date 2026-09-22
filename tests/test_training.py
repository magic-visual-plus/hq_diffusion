import copy
import json
from types import SimpleNamespace

import pytest
import torch
from diffusers import (
    AutoencoderKL,
    FlowMatchEulerDiscreteScheduler,
    SD3Transformer2DModel,
    StableDiffusion3Pipeline,
)
from PIL import Image
from safetensors.torch import load_file
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import (
    CLIPTextConfig,
    CLIPTextModelWithProjection,
    PreTrainedTokenizerFast,
    T5Config,
    T5EncoderModel,
)

from hq_diffusion.train import (
    configure_trainable,
    flow_matching_loss,
    main,
    parse_args,
    resolve_checkpoint,
)


@pytest.fixture
def tiny_pipe():
    torch.manual_seed(0)
    torch.set_num_threads(1)
    tokenizer = Tokenizer(
        WordLevel({"[PAD]": 0, "[EOS]": 1, "[UNK]": 2, "scratch": 3}, unk_token="[UNK]")
    )
    tokenizer.pre_tokenizer = Whitespace()
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        pad_token="[PAD]",
        eos_token="[EOS]",
        unk_token="[UNK]",
        model_max_length=77,
    )
    clip_config = CLIPTextConfig(
        vocab_size=4,
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        projection_dim=8,
        max_position_embeddings=77,
        pad_token_id=0,
        eos_token_id=1,
        bos_token_id=1,
    )
    return StableDiffusion3Pipeline(
        transformer=SD3Transformer2DModel(
            sample_size=8,
            patch_size=2,
            in_channels=4,
            out_channels=4,
            num_layers=1,
            attention_head_dim=8,
            num_attention_heads=2,
            joint_attention_dim=16,
            caption_projection_dim=16,
            pooled_projection_dim=16,
            pos_embed_max_size=8,
        ),
        vae=AutoencoderKL(
            block_out_channels=(8, 8),
            down_block_types=("DownEncoderBlock2D",) * 2,
            up_block_types=("UpDecoderBlock2D",) * 2,
            latent_channels=4,
            norm_num_groups=4,
            sample_size=16,
            scaling_factor=1.0,
            shift_factor=0.0,
        ),
        scheduler=FlowMatchEulerDiscreteScheduler(num_train_timesteps=10),
        text_encoder=CLIPTextModelWithProjection(clip_config),
        text_encoder_2=CLIPTextModelWithProjection(clip_config),
        text_encoder_3=T5EncoderModel(
            T5Config(
                vocab_size=4,
                d_model=16,
                d_kv=8,
                d_ff=32,
                num_layers=1,
                num_heads=2,
                dropout_rate=0.0,
            )
        ),
        tokenizer=fast,
        tokenizer_2=copy.deepcopy(fast),
        tokenizer_3=copy.deepcopy(fast),
    )


@pytest.mark.parametrize("mode", ["full", "lora"])
def test_real_sd3_backward_freezes_encoders(tiny_pipe, mode):
    parameters = configure_trainable(tiny_pipe, mode, rank=2)
    for component in (
        tiny_pipe.vae,
        tiny_pipe.text_encoder,
        tiny_pipe.text_encoder_2,
        tiny_pipe.text_encoder_3,
    ):
        assert not component.training
        assert not any(p.requires_grad for p in component.parameters())
    if mode == "full":
        assert all(p.requires_grad for p in tiny_pipe.transformer.parameters())
    else:
        assert all(
            "lora_" in name
            for name, p in tiny_pipe.transformer.named_parameters()
            if p.requires_grad
        )
    args = SimpleNamespace(
        weighting_scheme="logit_normal", logit_mean=0.0, logit_std=1.0, mode_scale=1.29
    )
    before = [p.detach().clone() for p in parameters]
    optimizer = torch.optim.AdamW(parameters, lr=1e-3)
    loss = flow_matching_loss(
        tiny_pipe.transformer,
        torch.randn(2, 4, 8, 8),
        torch.randn(2, 8, 16),
        torch.randn(2, 16),
        tiny_pipe.scheduler,
        args,
    )
    assert torch.isfinite(loss)
    loss.backward()
    optimizer.step()
    assert any(not torch.equal(old, p) for old, p in zip(before, parameters))
    assert all(p.grad is None for p in tiny_pipe.text_encoder.parameters())


def test_yaml_cli_override_and_no_text_training(tmp_path):
    config = tmp_path / "config.yaml"
    config.write_text(
        "pretrained_model_name_or_path: model\ninstance_data_dir: data\nlearning_rate: 0.01\n",
        encoding="utf-8",
    )
    args = parse_args("full", ["--config", str(config), "--learning_rate", "0.001"])
    assert args.learning_rate == 0.001
    with pytest.raises(SystemExit):
        parse_args("full", ["--config", str(config), "--train_text_encoder"])
    config.write_text("rank: 4\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        parse_args("full", ["--config", str(config)])


def test_missing_resume_fails(tmp_path):
    with pytest.raises(ValueError, match="No completed checkpoints"):
        resolve_checkpoint(tmp_path, "latest")


@pytest.mark.parametrize("mode", ["full", "lora"])
def test_cpu_train_resume_export_and_inference(tmp_path, tiny_pipe, mode):
    model_dir, data_dir, output_dir = tmp_path / "base", tmp_path / "data", tmp_path / "output"
    tiny_pipe.save_pretrained(model_dir)
    data_dir.mkdir()
    for index in range(4):
        Image.new("RGB", (16, 16), (index * 40, 20, 40)).save(data_dir / f"{index}.png")
    args = [
        "--pretrained_model_name_or_path",
        str(model_dir),
        "--instance_data_dir",
        str(data_dir),
        "--instance_prompt",
        "scratch",
        "--output_dir",
        str(output_dir),
        "--resolution",
        "16",
        "--mixed_precision",
        "no",
        "--max_sequence_length",
        "8",
        "--learning_rate",
        "0.001",
        "--gradient_accumulation_steps",
        "2",
        "--checkpointing_steps",
        "1",
        "--center_crop",
        "--caption_dropout",
        "0",
    ]
    if mode == "lora":
        args += ["--rank", "2"]
    main(mode, args + ["--max_train_steps", "1"])
    assert (output_dir / "checkpoint-1" / "run_config.json").is_file()
    main(mode, args + ["--max_train_steps", "3", "--resume_from_checkpoint", "latest"])
    assert (output_dir / "checkpoint-3" / "run_config.json").is_file()
    assert json.loads((output_dir / "run_config.json").read_text())["mode"] == mode
    uninterrupted = tmp_path / "uninterrupted"
    main(mode, args + ["--output_dir", str(uninterrupted), "--max_train_steps", "3"])
    if mode == "full":
        reloaded = StableDiffusion3Pipeline.from_pretrained(output_dir / "pipeline")
        reference = SD3Transformer2DModel.from_pretrained(
            uninterrupted / "pipeline" / "transformer"
        )
        assert all(
            torch.equal(value, reference.state_dict()[key])
            for key, value in reloaded.transformer.state_dict().items()
        )
        for name in ("vae", "text_encoder", "text_encoder_2", "text_encoder_3"):
            original = getattr(tiny_pipe, name).state_dict()
            actual = getattr(reloaded, name).state_dict()
            assert all(torch.equal(value, actual[key]) for key, value in original.items())
        assert any(
            not torch.equal(value, reloaded.transformer.state_dict()[key])
            for key, value in tiny_pipe.transformer.state_dict().items()
        )
    else:
        assert (output_dir / "lora" / "pytorch_lora_weights.safetensors").is_file()
        resumed_state = load_file(output_dir / "lora" / "pytorch_lora_weights.safetensors")
        reference_state = load_file(uninterrupted / "lora" / "pytorch_lora_weights.safetensors")
        assert all(torch.equal(value, reference_state[key]) for key, value in resumed_state.items())
        reloaded = StableDiffusion3Pipeline.from_pretrained(model_dir)
        reloaded.load_lora_weights(output_dir / "lora", weight_name="pytorch_lora_weights.safetensors")
    result = reloaded(
        prompt="scratch",
        height=16,
        width=16,
        num_inference_steps=2,
        guidance_scale=1.0,
        max_sequence_length=8,
    ).images[0]
    assert result.size == (16, 16)
