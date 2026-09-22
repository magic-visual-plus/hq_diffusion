import json

import pytest
from PIL import Image

from hq_diffusion.coco import convert_coco, crop_box
from hq_diffusion.data import ImageCaptionDataset, read_records


def make_coco(tmp_path):
    images = tmp_path / "source"
    images.mkdir()
    Image.new("RGB", (100, 80), "red").save(images / "part.png")
    coco = {
        "images": [{"id": 1, "file_name": "part.png", "width": 100, "height": 80}],
        "categories": [{"id": 3, "name": "scratch"}, {"id": 9, "name": "machining_anomaly"}],
        "annotations": [
            {"id": 17, "image_id": 1, "category_id": 3, "bbox": [2, 3, 10, 20]},
            {"id": 18, "image_id": 1, "category_id": 9, "bbox": [70, 60, 30, 20]},
            {"id": 19, "image_id": 1, "category_id": 3, "bbox": [200, 0, 3, 3]},
            {"id": 20, "image_id": 1, "category_id": 3, "bbox": [0, 0, 10, 10], "iscrowd": 1},
        ],
    }
    annotations = tmp_path / "coco.json"
    annotations.write_text(json.dumps(coco), encoding="utf-8")
    return annotations, images


def test_coco_conversion_to_training_dataset(tmp_path):
    annotations, images = make_coco(tmp_path)
    target = tmp_path / "train"
    report = convert_coco(annotations, images, target)
    assert report["patches"] == 2
    assert report["skipped_invalid_boxes"][0]["annotation_id"] == 19
    records = read_records(target)
    assert records[0][0].name == "annotation_17.png"
    assert "scratch" in records[0][1]
    assert "machining anomaly" in records[1][1]
    dataset = ImageCaptionDataset(target, resolution=16, center_crop=True)
    assert dataset[0]["pixel_values"].shape == (3, 16, 16)
    assert dataset[0]["pixel_values"].min() >= -1
    assert dataset[0]["pixel_values"].max() <= 1
    # No overwrite of an existing converted dataset.
    with pytest.raises(ValueError, match="empty"):
        convert_coco(annotations, images, target)


def test_category_filter_and_explicit_caption(tmp_path):
    annotations, images = make_coco(tmp_path)
    target = tmp_path / "selected"
    report = convert_coco(
        annotations,
        images,
        target,
        category_ids=[9],
        category_prompts={"machining_anomaly": "defect of machining anomaly"},
    )
    assert report["patches"] == 1
    assert read_records(target)[0][1] == "defect of machining anomaly"
    with pytest.raises(ValueError, match="Unknown category"):
        convert_coco(annotations, images, tmp_path / "bad", category_ids=[123])


def test_metadata_order_controls_pairing(tmp_path):
    Image.new("RGB", (16, 16), "red").save(tmp_path / "a.png")
    Image.new("RGB", (16, 16), "blue").save(tmp_path / "b.png")
    (tmp_path / "metadata.jsonl").write_text(
        '{"file_name":"b.png","text":"blue"}\n{"file_name":"a.png","text":"red"}\n',
        encoding="utf-8",
    )
    dataset = ImageCaptionDataset(tmp_path, resolution=16)
    assert dataset[0]["caption"] == "blue"
    assert dataset[0]["pixel_values"][2].mean() == 1
    assert dataset[1]["caption"] == "red"


def test_image_folder_without_metadata(tmp_path):
    Image.new("RGB", (16, 16)).save(tmp_path / "a.png")
    with pytest.raises(ValueError, match="instance_prompt"):
        read_records(tmp_path)
    assert read_records(tmp_path, "scratch")[0][1] == "scratch"


@pytest.mark.parametrize("bbox", [[-5, -2, 12, 9], [95, 75, 12, 12], [0, 0, 100, 80]])
def test_crop_keeps_visible_defect_inside_image(bbox):
    left, top, right, bottom = crop_box(bbox, 100, 80, expand=1.5)
    x, y, w, h = bbox
    assert 0 <= left <= max(0, x)
    assert 0 <= top <= max(0, y)
    assert min(100, x + w) <= right <= 100
    assert min(80, y + h) <= bottom <= 80
