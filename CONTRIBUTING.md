# Contributing

Use Python 3.10 or newer; CI currently runs Python 3.12. Install `pip install -e ".[dev,ui]"` and run `pytest -q` plus the Ruff command in the README before submitting a pull request.

Keep full training and LoRA entry points separate. Both modes must freeze the VAE and all three text encoders; tests must cover this invariant. Tests should construct tiny local models and synthetic images rather than download gated model weights or use private data.

Do not commit model weights, training images, checkpoints, credentials, or machine-specific launch paths. Document changes to configuration, checkpoint compatibility, and exported model formats.
