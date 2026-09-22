"""Small real SD3 weights and synthetic pictures, only for offline UI smoke tests."""

import copy
from pathlib import Path

import torch
from diffusers import (
    AutoencoderKL,
    FlowMatchEulerDiscreteScheduler,
    SD3Transformer2DModel,
    StableDiffusion3Pipeline,
)
from PIL import Image, ImageDraw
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


def create_fixture(folder):
    folder = Path(folder)
    torch.manual_seed(10)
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
    pipe = StableDiffusion3Pipeline(
        transformer=SD3Transformer2DModel(
            sample_size=32,
            patch_size=2,
            in_channels=16,
            out_channels=16,
            num_layers=1,
            attention_head_dim=8,
            num_attention_heads=2,
            joint_attention_dim=16,
            caption_projection_dim=16,
            pooled_projection_dim=16,
            pos_embed_max_size=32,
        ),
        vae=AutoencoderKL(
            block_out_channels=(8, 8, 8, 8),
            down_block_types=("DownEncoderBlock2D",) * 4,
            up_block_types=("UpDecoderBlock2D",) * 4,
            latent_channels=16,
            norm_num_groups=4,
            sample_size=256,
            scaling_factor=1.0,
            shift_factor=0.0,
        ),
        scheduler=FlowMatchEulerDiscreteScheduler(num_train_timesteps=10),
        text_encoder=CLIPTextModelWithProjection(clip_config),
        text_encoder_2=CLIPTextModelWithProjection(clip_config),
        text_encoder_3=T5EncoderModel(
            T5Config(vocab_size=4, d_model=16, d_kv=8, d_ff=32, num_layers=1, num_heads=2)
        ),
        tokenizer=fast,
        tokenizer_2=copy.deepcopy(fast),
        tokenizer_3=copy.deepcopy(fast),
    )
    pipe.save_pretrained(folder / "model")
    (folder / "images").mkdir(parents=True, exist_ok=True)
    for index in range(2):
        image = Image.new("RGB", (640, 420), (194 - index * 14, 196 - index * 14, 186 - index * 14))
        draw = ImageDraw.Draw(image)
        for y in range(0, 420, 3):
            draw.line((0, y, 640, y), fill=(181 - index * 8, 184 - index * 8, 176 - index * 8))
        draw.rounded_rectangle((80, 60, 560, 360), radius=25, outline=(105, 109, 102), width=5)
        for x, y in ((115, 95), (525, 95), (115, 325), (525, 325)):
            draw.ellipse((x - 12, y - 12, x + 12, y + 12), fill=(76, 80, 74))
        image.save(folder / "images" / f"test_surface_{index + 1}.png")
    return folder


if __name__ == "__main__":
    import sys

    create_fixture(sys.argv[1])
