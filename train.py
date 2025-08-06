# train.py
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from models.unet import UNet
from utils.dataset import FetalHeadDataset

# Use GPU or MPS (Apple Silicon)
device = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")

# Paths
CSV_PATH = "training_set_pixel_size_and_HC.csv"
IMAGES_DIR = "images/training_set/"

# Hyperparameters
BATCH_SIZE = 4
EPOCHS = 10
LR = 1e-4

# Dataset & Dataloader
dataset = FetalHeadDataset(CSV_PATH, IMAGES_DIR)
dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

# Model
model = UNet().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=LR)
loss_fn = nn.BCEWithLogitsLoss()

# Training Loop
for epoch in range(EPOCHS):
    model.train()
    epoch_loss = 0.0
    for batch in dataloader:
        images = batch['image'].to(device)
        masks = batch['mask'].to(device)

        outputs = model(images)
        loss = loss_fn(outputs, masks)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        epoch_loss += loss.item()

    print(f"Epoch [{epoch+1}/{EPOCHS}], Loss: {epoch_loss/len(dataloader):.4f}")
