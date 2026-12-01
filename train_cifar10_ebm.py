# Assignment 4, Part 1: train the Module 8 energy-based model on CIFAR-10 and save it for the API.
#
# The energy CNN, Langevin sampling, replay buffer and contrastive divergence loss
# come from Module 8 Practical 1 (Energy Based Methods), changed from 1-channel
# MNIST to 3-channel CIFAR-10. The notebook did not include its hyperparameters
# or training loop, so these follow the book it is based on (Foster, Generative
# Deep Learning, Ch. 7): 60 Langevin steps of size 10, noise 0.005, alpha 0.1,
# Adam with learning rate 0.0001, batch size 128.
#
# Every training step runs 60 Langevin steps, so an epoch is slower than for the
# other models. The latest samples from the buffer are saved after every epoch in
# checkpoints/cifar10_ebm_samples/. Increase EPOCHS for better images.
#
# Run from the project root:  uv run python train_cifar10_ebm.py
from helper_lib.data_loader import get_data_loader
from helper_lib.trainer import train_ebm
from helper_lib.model import get_model
from helper_lib.generator import generate_samples
from helper_lib.utils import save_model
import torch
import torch.optim as optim

EPOCHS = 10

torch.manual_seed(42)
device = torch.device('mps') if torch.backends.mps.is_available() else torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
print(f'Using device: {device}')

# Downloads CIFAR-10 (about 170 MB) into data/ the first time; pixels scaled to [-1, 1]
train_loader = get_data_loader('data', batch_size=128, train=True, dataset="CIFAR10_EBM")
val_loader = get_data_loader('data', batch_size=128, train=False, dataset="CIFAR10_EBM")

ebm = get_model("EBM")  # alpha=0.1, steps=60, step_size=10, noise=0.005
optimizer = optim.Adam(ebm.model.parameters(), lr=1e-4)

train_ebm(ebm, train_loader, None, optimizer, device=device, epochs=EPOCHS,
          val_loader=val_loader, sample_dir="checkpoints/cifar10_ebm_samples")

# Save the energy CNN weights inside app/ so the FastAPI app (and the Docker image) can load them
save_model(ebm.to('cpu'), "app/models/ebm_cifar10.pth")
generate_samples(ebm, 'cpu', num_samples=10, langevin_steps=1000)
