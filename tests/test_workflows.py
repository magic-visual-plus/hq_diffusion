"""Both supported training paths must produce usable inference artifacts."""

import json
import threading

import numpy as np
import pytest
from PIL import Image, ImageDraw
from studio_fixture import create_fixture

from hq_diffusion.studio.engine import SD3Engine
from hq_diffusion.train import main as train
from inference.inpaint import main as inpaint


@pytest.mark.parametrize("mode", ["full", "lora"])
def test_training_to_ui_or_lora_inpainting(tmp_path, mode):
    create_fixture(tmp_path)
    base = tmp_path / "model"
    # JSON-only exports may still declare old tokenizer class names.
    index = json.loads((base / "model_index.json").read_text())
    for name, cls in (
        ("tokenizer", "CLIPTokenizer"),
        ("tokenizer_2", "CLIPTokenizer"),
        ("tokenizer_3", "T5Tokenizer"),
    ):
        index[name] = ["transformers", cls]
    (base / "model_index.json").write_text(json.dumps(index))
    output = tmp_path / mode
    args = [
        "--pretrained_model_name_or_path",
        str(base),
        "--instance_data_dir",
        str(tmp_path / "images"),
        "--instance_prompt",
        "scratch",
        "--output_dir",
        str(output),
        "--resolution",
        "32",
        "--mixed_precision",
        "no",
        "--max_train_steps",
        "1",
        "--checkpointing_steps",
        "1",
        "--max_sequence_length",
        "77",
    ]
    if mode == "lora":
        args += ["--rank", "2"]
    train(mode, args)
    source = tmp_path / "images" / "test_surface_1.png"
    source_bytes = source.read_bytes()
    original = np.asarray(Image.open(source))
    if mode == "full":
        pipeline = output / "pipeline"
        assert not list(pipeline.rglob("*.index.json"))
        for name in ("tokenizer", "tokenizer_2", "tokenizer_3"):
            assert (pipeline / name / "tokenizer.json").is_file()
        engine = SD3Engine()
        engine.load(str(pipeline), "cpu", lambda *_: None)
        result = engine.generate(
            source,
            {
                "prompt": "scratch",
                "region": [180, 120, 160, 140],
                "steps": 5,
                "strength": 0.2,
                "guidance": 1.0,
                "seed": 42,
            },
            tmp_path / "ui-results",
            lambda *_: None,
            threading.Event(),
        )
        from pathlib import Path

        mask = np.asarray(Image.open(Path(result["folder"]) / "mask.png"))
        generated = np.asarray(Image.open(result["path"]))
        engine.unload()
    else:
        mask_image = Image.new("L", (640, 420))
        ImageDraw.Draw(mask_image).rectangle((240, 170, 380, 260), fill=255)
        mask_path = tmp_path / "mask.png"
        mask_image.save(mask_path)
        result = inpaint(
            [
                "--model",
                str(base),
                "--lora",
                str(output / "lora"),
                "--image",
                str(source),
                "--mask",
                str(mask_path),
                "--prompt",
                "scratch",
                "--output",
                str(tmp_path / "result.png"),
                "--device",
                "cpu",
                "--steps",
                "2",
                "--strength",
                "1",
                "--guidance_scale",
                "1",
            ]
        )
        mask = np.asarray(mask_image)
        generated = np.asarray(Image.open(result))
    assert source.read_bytes() == source_bytes
    assert np.array_equal(generated[mask == 0], original[mask == 0])
    assert np.any(generated[mask > 0] != original[mask > 0])
