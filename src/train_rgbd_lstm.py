import os
import cv2
import numpy as np
from tqdm import tqdm
from glob import glob
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torch.optim as optim
from torchvision import models, transforms

# ---------------- CONFIG ----------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_DIR = PROJECT_ROOT / "data" / "Segmented_NEWDATA"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
SEQ_LENGTH = 70
BATCH_SIZE = 4
EPOCHS = 10
LR = 1e-4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# ----------------------------------------


# ---------------- DATASET ----------------
class GestureDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.samples = []
        self.transform = transform
        self.labels = []

        for subject in sorted(os.listdir(root_dir)):
            subj_path = os.path.join(root_dir, subject)
            if not os.path.isdir(subj_path):
                continue

            for gesture in sorted(os.listdir(subj_path)):
                gest_path = os.path.join(subj_path, gesture)
                if not os.path.isdir(gest_path):
                    continue

                for session in sorted(os.listdir(gest_path)):
                    sess_path = os.path.join(gest_path, session)
                    rgb_dir = os.path.join(sess_path, "rgb")
                    depth_dir = os.path.join(sess_path, "depth")

                    if not os.path.exists(rgb_dir) or not os.path.exists(depth_dir):
                        continue

                    rgb_frames = sorted(glob(os.path.join(rgb_dir, "*.png")))
                    depth_frames = sorted(glob(os.path.join(depth_dir, "*.png")))

                    if len(rgb_frames) < 10 or len(depth_frames) < 10:
                        continue

                    min_len = min(len(rgb_frames), len(depth_frames))
                    rgb_frames = rgb_frames[:min_len]
                    depth_frames = depth_frames[:min_len]

                    rgb_frames = self._pad_or_trim(rgb_frames, SEQ_LENGTH)
                    depth_frames = self._pad_or_trim(depth_frames, SEQ_LENGTH)

                    self.samples.append((rgb_frames, depth_frames))
                    self.labels.append(gesture)

        self.le = LabelEncoder()
        self.labels = self.le.fit_transform(self.labels)
        self.num_classes = len(self.le.classes_)
        print(f"Loaded {len(self.samples)} samples, {self.num_classes} classes: {list(self.le.classes_)}")

    def _pad_or_trim(self, frames, length):
        if len(frames) >= length:
            return frames[:length]
        else:
            pad = [frames[-1]] * (length - len(frames))
            return frames + pad

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        rgb_paths, depth_paths = self.samples[idx]
        rgb_seq, depth_seq = [], []

        for rp, dp in zip(rgb_paths, depth_paths):
            rgb_img = cv2.imread(rp)
            depth_img = cv2.imread(dp, cv2.IMREAD_UNCHANGED)

            rgb_img = cv2.cvtColor(rgb_img, cv2.COLOR_BGR2RGB)

            # Depth conversion (16-bit to 8-bit)
            if len(depth_img.shape) == 2:
                depth_img = cv2.cvtColor(depth_img, cv2.COLOR_GRAY2RGB)
            if depth_img.dtype == np.uint16:
                depth_img = cv2.convertScaleAbs(depth_img, alpha=(255.0 / 65535.0))

            if self.transform:
                rgb_img = self.transform(rgb_img)
                depth_img = self.transform(depth_img)

            rgb_seq.append(rgb_img)
            depth_seq.append(depth_img)

        rgb_seq = torch.stack(rgb_seq)
        depth_seq = torch.stack(depth_seq)
        label = torch.tensor(self.labels[idx]).long()

        return rgb_seq, depth_seq, label


# ---------------- MODEL ----------------
class CNNFeatureExtractor(nn.Module):
    def __init__(self):
        super().__init__()
        base = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        self.feature_extractor = nn.Sequential(*list(base.children())[:-1])
        self.out_dim = base.fc.in_features

    def forward(self, x):
        B, T, C, H, W = x.shape
        x = x.view(B * T, C, H, W)
        feats = self.feature_extractor(x)
        feats = feats.view(B, T, -1)
        return feats


class RGBD_LSTM_Fusion(nn.Module):
    def __init__(self, feature_dim, hidden_dim, num_classes):
        super().__init__()
        self.rgb_cnn = CNNFeatureExtractor()
        self.depth_cnn = CNNFeatureExtractor()

        self.lstm = nn.LSTM(input_size=feature_dim * 2,
                            hidden_size=hidden_dim,
                            num_layers=1,
                            batch_first=True)
        self.fc = nn.Linear(hidden_dim, num_classes)

    def forward(self, rgb_seq, depth_seq):
        rgb_feat = self.rgb_cnn(rgb_seq)
        depth_feat = self.depth_cnn(depth_seq)
        fused = torch.cat([rgb_feat, depth_feat], dim=-1)
        lstm_out, _ = self.lstm(fused)
        out = self.fc(lstm_out[:, -1, :])
        return out


# ---------------- TRAINING ----------------
def evaluate(model, loader, criterion):
    model.eval()
    total_correct, total, total_loss = 0, 0, 0
    with torch.no_grad():
        for rgb_seq, depth_seq, labels in loader:
            rgb_seq, depth_seq, labels = rgb_seq.to(DEVICE), depth_seq.to(DEVICE), labels.to(DEVICE)
            outputs = model(rgb_seq, depth_seq)
            loss = criterion(outputs, labels)
            preds = outputs.argmax(1)
            total_correct += (preds == labels).sum().item()
            total += labels.size(0)
            total_loss += loss.item()
    return total_correct / total, total_loss / len(loader)


def train_model(model, train_loader, val_loader, epochs):
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)
    best_acc = 0.0

    for epoch in range(epochs):
        start_time = time.time()
        model.train()
        total_loss, total_correct, total = 0, 0, 0

        for rgb_seq, depth_seq, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}"):
            rgb_seq, depth_seq, labels = rgb_seq.to(DEVICE), depth_seq.to(DEVICE), labels.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(rgb_seq, depth_seq)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            preds = outputs.argmax(1)
            total_correct += (preds == labels).sum().item()
            total += labels.size(0)

        train_acc = total_correct / total
        val_acc, val_loss = evaluate(model, val_loader, criterion)
        elapsed = time.time() - start_time

        print(f"Epoch [{epoch+1}/{epochs}] | Train Acc: {train_acc:.3f} | "
              f"Val Acc: {val_acc:.3f} | Val Loss: {val_loss:.3f} | Time: {elapsed:.1f}s")

        CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), CHECKPOINT_DIR / f"best_segmented_model_epoch_{epoch+1}.pth")

        # Also keep track of the best validation model
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), CHECKPOINT_DIR / "best_segmented_model.pth")

    print("Training complete. Best Val Acc:", best_acc)


# ---------------- MAIN ----------------
if __name__ == "__main__":
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5]*3, std=[0.5]*3)
    ])

    dataset = GestureDataset(DATASET_DIR, transform=transform)
    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size
    train_set, val_set = torch.utils.data.random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_set, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    model = RGBD_LSTM_Fusion(feature_dim=512, hidden_dim=256, num_classes=dataset.num_classes).to(DEVICE)

    print("Training on", DEVICE)
    train_model(model, train_loader, val_loader, EPOCHS)

    # Evaluate and Confusion Matrix
    all_preds, all_labels = [], []
    model.load_state_dict(torch.load(CHECKPOINT_DIR / "best_segmented_model.pth", map_location=DEVICE))
    model.eval()

    with torch.no_grad():
        for rgb_seq, depth_seq, labels in val_loader:
            rgb_seq, depth_seq = rgb_seq.to(DEVICE), depth_seq.to(DEVICE)
            outputs = model(rgb_seq, depth_seq)
            preds = outputs.argmax(1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.numpy())

    cm = confusion_matrix(all_labels, all_preds)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=dataset.le.classes_)
    disp.plot(cmap="Blues", xticks_rotation=45)
    plt.show()
