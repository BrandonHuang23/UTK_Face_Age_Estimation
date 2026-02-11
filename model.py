import os
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms as T

class UTKFaceDataset(Dataset):
    """
    PyTorch dataset for UTKFace images in crop_part1.
    Expects filenames in the format: age_gender_race_timestamp.jpg
    Returns (image, age) pairs, filtering out any malformed files.
    """
    def __init__(self, root_dir, transform=None):
        self.root = root_dir
        # List all JPEG files
        all_files = [f for f in os.listdir(root_dir) if f.lower().endswith('.jpg')]
        # Keep only those with at least 4 underscore-separated parts
        self.files = [f for f in all_files if len(f.split('_')) >= 4]
        self.transform = transform

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        fname = self.files[idx]
        parts = fname.split('_')
        age_str = parts[0]
        try:
            age = float(age_str)
        except ValueError:
            # skip files with non-numeric age
            raise ValueError(f"Invalid age value '{age_str}' in filename: {fname}")
        path = os.path.join(self.root, fname)
        img = Image.open(path).convert('RGB')
        if self.transform:
            img = self.transform(img)
        return img, torch.tensor(age, dtype=torch.float32)

class AgeCNN(torch.nn.Module):
    """
    Simple convolutional neural network for age regression.
    """
    def __init__(self):
        super().__init__()
        self.features = torch.nn.Sequential(
            torch.nn.Conv2d(3, 32, 3, padding=1), torch.nn.ReLU(), torch.nn.MaxPool2d(2),
            torch.nn.Conv2d(32, 64, 3, padding=1), torch.nn.ReLU(), torch.nn.MaxPool2d(2),
            torch.nn.Conv2d(64, 128, 3, padding=1), torch.nn.ReLU(), torch.nn.MaxPool2d(2),
        )
        self.regressor = torch.nn.Sequential(
            torch.nn.Flatten(),
            torch.nn.Linear(128 * 25 * 25, 256), torch.nn.ReLU(), torch.nn.Dropout(0.5),
            torch.nn.Linear(256, 1)
        )

    def forward(self, x):
        x = self.features(x)
        return self.regressor(x).squeeze(1)

def get_transform():
    """
    Returns a torchvision transform pipeline for resizing to 200×200 and converting to tensor.
    """
    return T.Compose([
        T.Resize((200, 200)),
        T.ToTensor(),
    ])
