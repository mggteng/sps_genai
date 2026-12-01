# Assignment 4, Part 1: train the Module 8 diffusion model on CIFAR-10 and save it for the API.
#
# Same UNet + offset cosine schedule as the Module 8 activity (diffusion_example.py),
# sized for 32x32 CIFAR-10 images (get_model("CIFAR10_Diffusion")).
# The UNet learns to predict the noise that was added to each image.
# A grid of generated images is saved after every epoch in
# checkpoints/cifar10_diffusion_samples/ so you can watch the images improve.
#
# Diffusion models need many epochs before the samples look like real objects.
# EPOCHS below keeps the run manageable on a laptop; increase it for better images.
#
# Run from the project root:  uv run python train_cifar10_diffusion.py
from helper_lib.data_loader import get_data_loader
from helper_lib.trainer import train_diffusion
from helper_lib.model import get_model
from helper_lib.generator import generate_samples
from helper_lib.utils import save_model
import torch
import torch.nn as nn
import torch.optim as optim

EPOCHS = 20

torch.manual_seed(42)
device = torch.device('mps') if torch.backends.mps.is_available() else torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
print(f'Using device: {device}')

# Downloads CIFAR-10 (about 170 MB) into data/ the first time. Pixels are in [0, 1];
# train_diffusion measures the mean/std and normalizes the images itself.
train_loader = get_data_loader('data', batch_size=128, train=True, dataset="CIFAR10")
val_loader = get_data_loader('data', batch_size=128, train=False, dataset="CIFAR10")

diffusion = get_model("CIFAR10_Diffusion")
optimizer = optim.AdamW(diffusion.network.parameters(), lr=1e-3, weight_decay=1e-4)
criterion = nn.L1Loss()  # mean absolute error between predicted and real noise (Module 8)

train_diffusion(diffusion, train_loader, criterion, optimizer, device=device, epochs=EPOCHS,
                val_loader=val_loader, sample_dir="checkpoints/cifar10_diffusion_samples")

# Save the weights inside app/ so the FastAPI app (and the Docker image) can load them
save_model(diffusion.to('cpu'), "app/models/diffusion_cifar10.pth")
generate_samples(diffusion, 'cpu', num_samples=10, diffusion_steps=100)
