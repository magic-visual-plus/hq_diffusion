"""One-step CPU smoke test with real local weights, not a quality benchmark."""

import argparse
import json
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hq_diffusion.studio.engine import SD3Engine, read_image  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--output", default="outputs/cpu-smoke")
    args = parser.parse_args()
    torch.set_num_threads(4)
    started = time.monotonic()

    def progress(message, percent):
        print(f"[{time.monotonic() - started:.1f}s] {percent}% {message}", flush=True)

    engine = SD3Engine()
    engine.load(args.model, "cpu", progress)
    progress("Real SD3 loaded on CPU; starting inference", 100)
    original = read_image(args.image)
    source_bytes = Path(args.image).read_bytes()
    width, height = original.size
    options = {
        "prompt": "a single scratch on a metal surface",
        "region": [width // 4, height // 4, width // 2, height // 2],
        "resolution": 256,
        "steps": 5,
        "strength": 0.2,  # One effective denoising step, solely to verify execution.
        "guidance": 1.0,
        "seed": 42,
    }
    result = engine.generate(args.image, options, args.output, progress, threading.Event())
    pixels = np.asarray(Image.open(result["path"]))
    mask = np.asarray(Image.open(Path(result["folder"]) / "mask.png")) > 0
    assert Path(args.image).read_bytes() == source_bytes, "Source was modified"
    assert np.array_equal(pixels[~mask], np.asarray(original)[~mask]), "Background changed"
    assert np.any(pixels[mask] != np.asarray(original)[mask]), "No generated pixels"
    print(
        json.dumps(
            {
                "status": "PASS",
                "seconds": round(time.monotonic() - started, 2),
                "model": engine.model_info,
                "result": result,
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    engine.unload()


if __name__ == "__main__":
    main()
