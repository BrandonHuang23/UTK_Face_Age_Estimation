import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import random_split, DataLoader
from model import AgeCNN, UTKFaceDataset, get_transform


def main():
    # Configuration
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(script_dir, "crop_part1")
    checkpoint_path = os.path.join(script_dir, "best_age_cnn.pth")

    # Hyperparameters
    batch_size = 64 if torch.cuda.is_available() else 32
    num_workers = min(8, os.cpu_count() or 1)
    lr = 1e-3
    epochs = 30

    # Dataset and DataLoaders
    transform = get_transform()
    dataset = UTKFaceDataset(data_dir, transform=transform)
    n = len(dataset)
    n_train = int(0.8 * n)
    n_val = n - n_train
    train_ds, val_ds = random_split(dataset, [n_train, n_val], generator=torch.Generator().manual_seed(42))

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=(num_workers>0)
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=(num_workers>0)
    )

    # Model, loss, optimizer, scheduler
    model = AgeCNN().to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)

    best_mae = float('inf')
    train_losses, val_maes = [], []

    for epoch in range(1, epochs+1):
        start_time = time.time()

        # Training
        model.train()
        running_loss = 0.0
        for imgs, ages in train_loader:
            imgs, ages = imgs.to(device), ages.to(device)
            preds = model(imgs)
            loss = criterion(preds, ages)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * imgs.size(0)
        train_loss = running_loss / n_train
        train_losses.append(train_loss)

        # Validation
        model.eval()
        running_mae = 0.0
        with torch.no_grad():
            for imgs, ages in val_loader:
                imgs, ages = imgs.to(device), ages.to(device)
                preds = model(imgs)
                running_mae += torch.abs(preds - ages).sum().item()
        val_mae = running_mae / n_val
        val_maes.append(val_mae)

        # Checkpoint
        if val_mae < best_mae:
            best_mae = val_mae
            torch.save(model.state_dict(), checkpoint_path)

        scheduler.step()
        epoch_time = time.time() - start_time
        print(f"Epoch {epoch:02d}/{epochs} - Train MSE: {train_loss:.4f}, Val MAE: {val_mae:.2f}, Time: {epoch_time:.1f}s")

    print(f"Best validation MAE: {best_mae:.2f} years")


if __name__ == "__main__":
    main()
