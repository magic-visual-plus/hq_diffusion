import json
import threading
import time
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from studio_fixture import create_fixture

from hq_diffusion.studio.engine import (
    SD3Engine,
    centered_mask,
    composite_result,
    load_training_tokenizers,
    resolve_model_folder,
)
from hq_diffusion.studio.server import Studio, create_app
from hq_diffusion.studio.translate import DefectTranslator


def test_center_mask_and_exact_background_preservation():
    mask, box = centered_mask((200, 100), [40, 20, 100, 60], 0.4)
    assert box == (70, 38, 110, 62)
    original = Image.new("RGB", (200, 100), (100, 110, 120))
    generated = Image.new("RGB", (200, 100), (5, 6, 7))
    result = np.array(composite_result(original, generated, mask))
    outside = np.array(mask) == 0
    assert np.array_equal(result[outside], np.array(original)[outside])
    assert not np.array_equal(result[~outside], np.array(original)[~outside])


@pytest.mark.parametrize("region", [[0, 0, 2, 2], [-1, 0, 60, 40], [190, 20, 80, 30], []])
def test_invalid_regions_rejected(region):
    with pytest.raises(ValueError):
        centered_mask((200, 100), region)


def test_translation_glossary_english_and_download_consent(tmp_path):
    translator = DefectTranslator()

    def progress(*_):
        pass

    assert translator.translate("裂纹", tmp_path, False, progress)["english"] == "crack"
    assert (
        translator.translate("machining residue", tmp_path, False, progress)["english"]
        == "machining residue"
    )
    with pytest.raises(ValueError, match="允许首次下载"):
        translator.translate("细长的灰色擦伤", tmp_path, False, progress)


def test_nested_model_path_and_zip_error(tmp_path):
    (tmp_path / "outer" / "inner").mkdir(parents=True)
    (tmp_path / "outer" / "inner" / "model_index.json").write_text("{}")
    assert resolve_model_folder(tmp_path / "outer") == tmp_path / "outer" / "inner"
    with pytest.raises(ValueError, match="解压"):
        SD3Engine().load("weights.zip", "cpu", lambda *_: None)


def test_training_export_json_tokenizers(tmp_path):
    from tokenizers import Tokenizer

    create_fixture(tmp_path)
    model = tmp_path / "model"
    for name, cls in (
        ("tokenizer", "CLIPTokenizer"),
        ("tokenizer_2", "CLIPTokenizer"),
        ("tokenizer_3", "T5Tokenizer"),
    ):
        config_path = model / name / "tokenizer_config.json"
        config = json.loads(config_path.read_text())
        config.update(
            tokenizer_class=cls,
            backend="tokenizers",
            add_prefix_space=True,
            extra_special_tokens=["[EOS]"],
        )
        config_path.write_text(json.dumps(config))
    loaded = load_training_tokenizers(model)
    for name, tokenizer in loaded.items():
        backend = Tokenizer.from_file(str(model / name / "tokenizer.json"))
        for text in ("scratch", "", "scratch " * 100, "SCRATCH", "裂纹"):
            assert tokenizer(text).input_ids == backend.encode(text).ids
        assert tokenizer(
            "scratch", padding="max_length", max_length=77, truncation=True, return_tensors="pt"
        ).input_ids.shape == (1, 77)
        assert tokenizer.pad_token_id == 0
        assert tokenizer.eos_token_id == 1
        assert not (model / name / "spiece.model").exists()


def test_studio_only_exposes_training_folder(tmp_path):
    app = create_app(tmp_path)
    client = app.test_client()
    html = client.get("/").text
    assert 'id="loraPath"' not in html
    assert 'id="configPath"' not in html
    assert 'value="256" selected' in html
    headers = {"X-Studio-Token": app.extensions["studio"].token}
    assert (
        client.get("/api/system", headers=headers)
        .json["default_model"]
        .endswith(str(Path("sd3_defect_model") / "sd3_defect_model"))
    )
    single_file = tmp_path / "weights.safetensors"
    single_file.touch()
    with pytest.raises(ValueError, match="完整"):
        SD3Engine().load(str(single_file), "cpu", lambda *_: None)
    assert not client.get("/api/browse", headers=headers).json["entries"]


def wait_for_job(client, headers):
    for _ in range(400):
        job = client.get("/api/state", headers=headers).json["job"]
        if job["status"] != "running":
            return job
        time.sleep(0.025)
    raise AssertionError("Job failed to finish")


def test_local_api_folder_translation_and_access_control(tmp_path):
    app = create_app(tmp_path)
    client = app.test_client()
    token = app.extensions["studio"].token
    headers = {"X-Studio-Token": token}
    assert client.get("/").status_code == 200
    assert client.get("/api/state").status_code == 403
    assert (
        client.get(
            "/api/state", headers={**headers, "Origin": "https://untrusted.example"}
        ).status_code
        == 403
    )
    assert client.get("/", headers={"Host": "untrusted.example"}).status_code == 400
    assert (
        client.post("/api/folder", json={"path": str(tmp_path)}, headers=headers).status_code == 400
    )
    Image.new("RGB", (64, 32)).save(tmp_path / "test.png")
    images = client.post("/api/folder", json={"path": str(tmp_path)}, headers=headers).json[
        "images"
    ]
    response = client.get(f"/api/image/{images[0]['id']}?token={token}")
    assert response.status_code == 200 and response.mimetype == "image/png"
    assert client.get("/api/image/unknown", headers=headers).status_code == 404
    client.post("/api/translate", json={"name": "气孔"}, headers=headers)
    job = wait_for_job(client, headers)
    assert job["result"]["english"] == "pore"


def test_real_sd3_inpainting_load_generate_and_background(tmp_path):
    create_fixture(tmp_path)
    # Reproduce the user's Transformers 5 export, including the slow class names
    # in the pipeline index and JSON-only tokenizer files.
    model = tmp_path / "model"
    index = json.loads((model / "model_index.json").read_text())
    for name, cls in (
        ("tokenizer", "CLIPTokenizer"),
        ("tokenizer_2", "CLIPTokenizer"),
        ("tokenizer_3", "T5Tokenizer"),
    ):
        index[name] = ["transformers", cls]
        config_path = model / name / "tokenizer_config.json"
        config = json.loads(config_path.read_text())
        config.update(
            tokenizer_class=cls,
            backend="tokenizers",
            add_prefix_space=True,
            extra_special_tokens=["[EOS]"],
        )
        config_path.write_text(json.dumps(config))
    (model / "model_index.json").write_text(json.dumps(index))
    for name in ("text_encoder", "text_encoder_2", "text_encoder_3"):
        config_path = model / name / "config.json"
        config = json.loads(config_path.read_text())
        config.pop("torch_dtype", None)
        config["dtype"] = "bfloat16"
        config_path.write_text(json.dumps(config))
    engine = SD3Engine()

    def progress(*_):
        pass

    engine.load(str(tmp_path / "model"), "cpu", progress)
    source = tmp_path / "images" / "test_surface_1.png"
    original_bytes = source.read_bytes()
    options = {
        "prompt": "scratch",
        "name": "划伤",
        "region": [180, 120, 160, 140],
        "steps": 5,
        "resolution": 256,
        "strength": 1.0,
        "seed": 42,
        "guidance": 1.0,
    }
    result = engine.generate(source, options, tmp_path / "results", progress, threading.Event())
    assert source.read_bytes() == original_bytes
    saved = np.array(Image.open(result["path"]))
    original = np.array(Image.open(source))
    mask = np.array(Image.open(Path(result["folder"]) / "mask.png"))
    assert saved.shape == original.shape
    assert np.array_equal(saved[mask == 0], original[mask == 0])
    assert np.any(saved[mask != 0] != original[mask != 0])
    metadata = json.loads((Path(result["folder"]) / "parameters.json").read_text(encoding="utf-8"))
    assert metadata["seed"] == 42
    cancelled = threading.Event()
    cancelled.set()
    with pytest.raises(InterruptedError):
        engine.generate(source, options, tmp_path / "cancelled", progress, cancelled)
    assert not (tmp_path / "cancelled").exists()


def test_only_one_model_job_at_a_time(tmp_path):
    studio = Studio(tmp_path)
    started, release = threading.Event(), threading.Event()

    def task(progress):
        started.set()
        release.wait(3)
        return {}

    studio.start("load", task)
    started.wait(3)
    try:
        with pytest.raises(ValueError, match="正在运行"):
            studio.start("load", task)
    finally:
        release.set()


@pytest.mark.parametrize("component", ["text_encoder", "text_encoder_3"])
def test_cpu_streaming_matches_resident_bf16_export(tmp_path, component):
    import torch
    from transformers import CLIPTextModelWithProjection, T5EncoderModel

    from hq_diffusion.studio.cpu import load_cpu_component

    create_fixture(tmp_path)
    cls = CLIPTextModelWithProjection if component == "text_encoder" else T5EncoderModel
    folder = tmp_path / "model" / component
    resident = cls.from_pretrained(folder, local_files_only=True)
    resident.to(torch.bfloat16).save_pretrained(folder)
    resident.float().eval()
    streamed = load_cpu_component(folder, cls)
    ids = torch.tensor([[3, 1, 0]])
    with torch.inference_mode():
        expected = resident(ids)[0]
        actual = streamed(ids)[0]
    torch.testing.assert_close(actual, expected)
    assert all(parameter.device.type == "meta" for parameter in streamed.parameters())
