"""Image/caption loading with explicit filename-to-caption pairing."""

import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


def read_records(root, instance_prompt=None):
    root = Path(root).resolve()
    if not root.is_dir():
        raise ValueError(f"Training image directory does not exist: {root}")
    metadata = root / "metadata.jsonl"
    records = []
    if metadata.is_file():
        with metadata.open(encoding="utf-8-sig") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                record = json.loads(line)
                if not isinstance(record.get("file_name"), str):
                    raise ValueError(f"{metadata}:{line_number}: file_name is required")
                path = (root / record["file_name"]).resolve()
                if not path.is_relative_to(root) or not path.is_file():
                    raise ValueError(f"Invalid image path at {metadata}:{line_number}: {path}")
                caption = record.get("text", instance_prompt)
                if not isinstance(caption, str):
                    raise ValueError(f"{metadata}:{line_number}: text must be a string")
                records.append((path, caption))
    else:
        if instance_prompt is None:
            raise ValueError("Provide metadata.jsonl or --instance_prompt for an image directory")
        records = [
            (p, instance_prompt)
            for p in sorted(root.iterdir())
            if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
        ]
    if not records:
        raise ValueError(f"No training images found in {root}")
    return records


class ImageCaptionDataset(Dataset):
    def __init__(
        self, root, resolution=512, instance_prompt=None, center_crop=False, random_flip=False
    ):
        self.records = read_records(root, instance_prompt)
        self.resolution = resolution
        self.center_crop = center_crop
        self.random_flip = random_flip

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        path, caption = self.records[index]
        with Image.open(path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
        size = self.resolution
        scale = size / min(image.size)
        width, height = (
            max(size, round(image.width * scale)),
            max(size, round(image.height * scale)),
        )
        image = image.resize((width, height), Image.Resampling.BILINEAR)
        left = (width - size) // 2 if self.center_crop else random.randint(0, width - size)
        top = (height - size) // 2 if self.center_crop else random.randint(0, height - size)
        image = image.crop((left, top, left + size, top + size))
        if self.random_flip and random.random() < 0.5:
            image = ImageOps.mirror(image)
        pixels = torch.from_numpy(np.array(image, dtype=np.float32)).permute(2, 0, 1)
        return {"pixel_values": pixels / 127.5 - 1.0, "caption": caption}
