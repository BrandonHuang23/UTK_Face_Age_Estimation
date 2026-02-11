import os
from PIL import Image
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
import torchvision.transforms as T
import matplotlib.pyplot as plt
import time
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# Enable cuDNN autotuner for optimal GPU performance
torch.backends.cudnn.benchmark = True

# 2) Dataset definition
class UTKFaceDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root = root_dir
        self.files = [f for f in os.listdir(root_dir) if f.lower().endswith('.jpg')]
        self.transform = transform

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        fname = self.files[idx]
        age = float(fname.split('_')[0])  # parse age
        img = Image.open(os.path.join(self.root, fname)).convert('RGB')
        if self.transform:
            img = self.transform(img)
        return img, torch.tensor(age, dtype=torch.float32)

# 4) Model definition
class AgeCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.regressor = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128*25*25, 256), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(256, 1)
        )

    def forward(self, x):
        x = self.features(x)
        return self.regressor(x).squeeze(1)

# Common setup for both training and evaluation
def get_dataloaders(data_dir, batch_size, num_workers, pin_memory):
    transforms = T.Compose([
        T.Resize((200, 200)),
        T.RandomHorizontalFlip(),
        T.ToTensor(),
    ])
    full_ds = UTKFaceDataset(data_dir, transform=transforms)
    n = len(full_ds)
    n_train = int(0.8 * n)
    n_val = n - n_train
    train_ds, val_ds = random_split(
        full_ds, [n_train, n_val], generator=torch.Generator().manual_seed(42)
    )
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=pin_memory,
        persistent_workers=(num_workers>0)
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=pin_memory,
        persistent_workers=(num_workers>0)
    )
    return train_loader, val_loader

if __name__ == "__main__":
    from multiprocessing import freeze_support
    freeze_support()

    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    DATA_DIR = os.path.join(SCRIPT_DIR, "crop_part1")
    pin_memory = torch.cuda.is_available()
    device = torch.device("cuda" if pin_memory else "cpu")
    print(f"Using device: {device}")

    num_workers = min(8, os.cpu_count() or 1)
    batch_size = 64 if pin_memory else 32
    train_loader, val_loader = get_dataloaders(
        DATA_DIR, batch_size, num_workers, pin_memory
    )

    model = AgeCNN().to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)
    scaler = torch.amp.GradScaler('cuda') if pin_memory else None

    # 6) Training loop
    best_mae = float('inf')
    train_losses, val_maes, epoch_times = [], [], []
    for epoch in range(1, 31):
        start = time.time()
        model.train()
        running_loss = 0.0
        for imgs, ages in train_loader:
            imgs, ages = imgs.to(device, non_blocking=True), ages.to(device, non_blocking=True)
            optimizer.zero_grad()
            if scaler:
                with torch.amp.autocast('cuda'):
                    preds = model(imgs)
                    loss = criterion(preds, ages)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                preds = model(imgs)
                loss = criterion(preds, ages)
                loss.backward()
                optimizer.step()
            running_loss += loss.item()*imgs.size(0)
        train_loss = running_loss/len(train_loader.dataset)
        train_losses.append(train_loss)

        model.eval()
        val_preds, val_trues = [], []
        running_mae = 0.0
        with torch.no_grad():
            for imgs, ages in val_loader:
                imgs, ages = imgs.to(device), ages.to(device)
                preds = model(imgs)
                val_preds.extend(preds.cpu().numpy())
                val_trues.extend(ages.cpu().numpy())
                running_mae += torch.abs(preds-ages).sum().item()
        val_mae = running_mae/len(val_loader.dataset)
        val_maes.append(val_mae)
        scheduler.step()

        if val_mae<best_mae:
            best_mae=val_mae
            torch.save(model.state_dict(), os.path.join(SCRIPT_DIR,"best_age_cnn.pth"))

        epoch_times.append(time.time()-start)
        print(f"Epoch {epoch:02d} → Train MSE: {train_loss:.4f}, Val MAE: {val_mae:.2f}, Time: {epoch_times[-1]:.1f}s")

    # 7) Plot learning curves
    plt.figure(figsize=(8,4))
    plt.plot(train_losses,label="Train MSE")
    plt.plot(val_maes,  label="Val MAE")
    plt.xlabel("Epoch"); plt.legend(); plt.tight_layout()
    plt.savefig(os.path.join(SCRIPT_DIR,"learning_curves.png")); plt.show()
    print(f"Best MAE: {best_mae:.2f}, Total time: {sum(epoch_times)/60:.1f} min")

    # 8) Evaluation-only block (load best model)
    print("\nLoading best model and evaluating metrics without retraining...")
    eval_model = AgeCNN().to(device)
    eval_model.load_state_dict(torch.load(os.path.join(SCRIPT_DIR,"best_age_cnn.pth"),map_location=device))
    eval_model.eval()

    # Collect preds and trues
    eval_preds, eval_trues = [], []
    with torch.no_grad():
        for imgs, ages in val_loader:
            imgs, ages = imgs.to(device), ages.to(device)
            preds = eval_model(imgs)
            eval_preds.extend(preds.cpu().numpy())
            eval_trues.extend(ages.cpu().numpy())

    y_true = np.array(eval_trues); y_pred = np.array(eval_preds)
    print(f"RMSE: {np.sqrt(mean_squared_error(y_true,y_pred)):.2f}")
    print(f"MAE : {mean_absolute_error(y_true,y_pred):.2f}")
    print(f"R2  : {r2_score(y_true,y_pred):.2f}")

    # Bias check by age group
    bins, labels = [0,18,35,55,80,116], ['0-18','19-35','36-55','56-80','81+']
    df = pd.DataFrame({'true':y_true,'pred':y_pred})
    df['error']=np.abs(df['true']-df['pred'])
    df['group']=pd.cut(df['true'],bins=bins,labels=labels,include_lowest=True)
    print("MAE by age group:\n",df.groupby('group')['error'].mean())
    df.groupby('group')['error'].mean().to_csv(os.path.join(SCRIPT_DIR,'bias_report.csv'))
    print("Saved bias_report.csv")
