"""
CIFAR-10 diffusion image generator for the API (Assignment 4, Part 1).

Loads the diffusion model from helper_lib (get_model("CIFAR10_Diffusion")) with
the weights trained by train_cifar10_diffusion.py. Generation starts from pure
standard normal noise and runs the reverse diffusion to build new 32x32 images.
"""

import io
from pathlib import Path

import torch
from torchvision.utils import make_grid, save_image

from helper_lib.model import get_model

WEIGHTS_PATH = Path(__file__).parent / "models" / "diffusion_cifar10.pth"


class DiffusionGenerator:
    def __init__(self, weights_path=WEIGHTS_PATH):
        self.model = get_model("CIFAR10_Diffusion")
        # The saved weights include the UNet, its EMA copy and the image normalizer
        self.model.load_state_dict(torch.load(weights_path, map_location="cpu"))
        self.model.eval()

    def generate(self, num_images=16, diffusion_steps=50, seed=None):
        """Generate `num_images` images and return them as one PNG grid (bytes)."""
        generator = torch.Generator().manual_seed(seed) if seed is not None else None
        net = self.model.network
        initial_noise = torch.randn(num_images, net.num_channels, net.image_size, net.image_size,
                                    generator=generator)
        # Reverse diffusion with the EMA UNet; pixels come back in [0, 1]
        images = self.model.generate(num_images, diffusion_steps, initial_noise=initial_noise)

        grid = make_grid(images, nrow=min(num_images, 8), padding=2)
        buffer = io.BytesIO()
        save_image(grid, buffer, format="png")
        return buffer.getvalue()
