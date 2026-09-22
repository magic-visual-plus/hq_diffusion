"""Train all SD3 Transformer parameters; always freeze VAE and text encoders."""

from hq_diffusion.train import main

if __name__ == "__main__":
    main("full")
