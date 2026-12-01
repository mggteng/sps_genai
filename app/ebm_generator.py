"""
CIFAR-10 energy-based image generator for the API (Assignment 4, Part 1).

Loads the energy-based model from helper_lib (get_model("EBM")) with the weights
trained by train_cifar10_ebm.py. Generation starts from uniform random noise and
runs Langevin dynamics: gradient descent on the energy with respect to the
IMAGE pixels (the network weights stay fixed), plus a little noise each step.
"""

import io
from pathlib import Path

import torch
from torchvision.utils import make_grid, save_image

from helper_lib.model import get_model

WEIGHTS_PATH = Path(__file__).parent / "models" / "ebm_cifar10.pth"


class EBMGenerator:
    def __init__(self, weights_path=WEIGHTS_PATH):
        self.model = get_model("EBM")
        self.model.load_state_dict(torch.load(weights_path, map_location="cpu"))
        self.model.eval()

    def generate(self, num_images=16, steps=1000, seed=None):
        """Generate `num_images` images and return them as one PNG grid (bytes)."""
        generator = torch.Generator().manual_seed(seed) if seed is not None else None
        if seed is not None:
            torch.manual_seed(seed)  # also fixes the Langevin noise added at each step
        initial_noise = torch.rand((num_images, *self.model.img_shape), generator=generator) * 2 - 1
        images = self.model.generate(num_images, steps=steps, initial_noise=initial_noise)  # [0, 1]

        grid = make_grid(images, nrow=min(num_images, 8), padding=2)
        buffer = io.BytesIO()
        save_image(grid, buffer, format="png")
        return buffer.getvalue()
