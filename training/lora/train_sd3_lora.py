"""Train SD3 attention LoRA; always freeze VAE and text encoders."""

from hq_diffusion.train import main

if __name__ == "__main__":
    main("lora")
