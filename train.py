# train.py
"""
Complete training pipeline.
Run:
    python -m data.render        # Step 1: render GeoPandas shapes
    python -m data.download_extra # Step 2: download web images
    python train.py               # Step 3: train
"""

import os, csv, random
import numpy as np
import cv2
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torchvision import transforms
from pathlib import Path
from skimage.morphology import skeletonize
import logging

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)

DATASET_CSV = "dataset/labels.csv"
CHECKPOINT  = "checkpoints/panhandle_model.pt"
IMG_SIZE    = 256
BATCH_SIZE  = 16
EPOCHS      = 60
LR          = 1e-3
DEVICE      = "cuda" if torch.cuda.is_available() else "cpu"

os.makedirs("checkpoints", exist_ok=True)


# ── Geometry features ──────────────────────────────────────────────────────────

def extract_geo_features(binary: np.ndarray) -> np.ndarray:
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return np.zeros(8, dtype=np.float32)
    cnt = max(contours, key=cv2.contourArea)

    # Convexity defects
    try:
        hull_idx = cv2.convexHull(cnt, returnPoints=False)
        defects  = cv2.convexityDefects(cnt, hull_idx)
        max_depth = 0.0
        sig_defects = 0
        if defects is not None:
            for d in defects[:, 0]:
                depth = d[3] / 256.0
                max_depth = max(max_depth, depth)
                if depth > 15:
                    sig_defects += 1
    except Exception:
        max_depth, sig_defects = 0.0, 0

    # Solidity
    area     = cv2.contourArea(cnt)
    hull_pts = cv2.convexHull(cnt)
    h_area   = cv2.contourArea(hull_pts)
    solidity = area / (h_area + 1e-5)

    # Aspect ratio
    _, _, w, h = cv2.boundingRect(cnt)
    aspect = max(w, h) / (min(w, h) + 1e-5)

    # Skeleton width stats
    binary_norm = (binary > 0).astype(np.uint8)
    skel = skeletonize(binary_norm).astype(np.uint8)
    dist = cv2.distanceTransform(binary_norm, cv2.DIST_L2, 5)
    widths = dist[skel > 0]
    if len(widths) > 5:
        w_mean = widths.mean() / 50.0
        w_std  = widths.std()  / 50.0
        w_min  = widths.min()  / 20.0
    else:
        w_mean = w_std = w_min = 0.0

    # Skeleton elongation via PCA
    coords = np.column_stack(np.where(skel > 0)).astype(np.float32)
    elongation = 0.0
    if len(coords) > 10:
        mean = coords.mean(0)
        cov  = np.cov((coords - mean).T)
        ev   = np.linalg.eigvalsh(cov)
        elongation = float(ev[-1] / (ev[-2] + 1e-5)) / 100.0

    return np.array([
        solidity,
        min(max_depth / 100.0, 1.0),
        min(sig_defects / 10.0, 1.0),
        min(aspect / 10.0, 1.0),
        min(w_mean, 1.0),
        min(w_std, 1.0),
        min(w_min, 1.0),
        min(elongation, 1.0),
    ], dtype=np.float32)


def load_and_binarize(path: str, size=IMG_SIZE) -> tuple[np.ndarray, np.ndarray]:
    """Returns (rgb_uint8 [H,W,3], binary_uint8 [H,W])"""
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Cannot read {path}")

    # Binarize (shape = white region on black or black on white)
    _, binary = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Ensure shape is WHITE on BLACK (majority of pixels should be black)
    if binary.mean() > 127:
        binary = cv2.bitwise_not(binary)

    # Crop to content
    coords = cv2.findNonZero(binary)
    if coords is None:
        return np.zeros((size, size), dtype=np.uint8), np.zeros((size, size), dtype=np.uint8)
    x, y, w, h = cv2.boundingRect(coords)
    binary = binary[y:y+h, x:x+w]

    # Pad to square + resize
    s = max(w, h)
    pad = np.zeros((s, s), dtype=np.uint8)
    ox, oy = (s-w)//2, (s-h)//2
    pad[oy:oy+h, ox:ox+w] = binary
    resized = cv2.resize(pad, (size, size))
    return resized


# ── Dataset ────────────────────────────────────────────────────────────────────

class PanhandleDataset(Dataset):
    def __init__(self, records: list[dict], augment=True):
        self.records = records
        self.augment = augment

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        rec   = self.records[idx]
        label = int(rec["label"])
        path  = rec["png_path"]

        try:
            binary = load_and_binarize(path)
        except Exception:
            binary = np.zeros((IMG_SIZE, IMG_SIZE), dtype=np.uint8)

        if self.augment:
            # Random rotation (critical: panhandles point any direction)
            angle = random.uniform(0, 360)
            M = cv2.getRotationMatrix2D((IMG_SIZE//2, IMG_SIZE//2), angle, 1.0)
            binary = cv2.warpAffine(binary, M, (IMG_SIZE, IMG_SIZE))
            # Random flip
            if random.random() > 0.5:
                binary = cv2.flip(binary, 1)
            if random.random() > 0.5:
                binary = cv2.flip(binary, 0)
            # Random thin dilation/erosion (simulate different border widths)
            k = random.choice([1, 2, 3])
            kernel = np.ones((k, k), np.uint8)
            if random.random() > 0.5:
                binary = cv2.dilate(binary, kernel)
            else:
                binary = cv2.erode(binary, kernel)

        # Image tensor [1, H, W]
        img_t = torch.tensor(binary, dtype=torch.float32).unsqueeze(0) / 255.0

        # Geometric features [8]
        geo_t = torch.tensor(extract_geo_features(binary), dtype=torch.float32)

        return img_t, geo_t, torch.tensor(label, dtype=torch.float32)


# ── Model ──────────────────────────────────────────────────────────────────────

class PanhandleDetector(nn.Module):
    def __init__(self):
        super().__init__()

        self.cnn = nn.Sequential(
            # 256 → 128
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.GELU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.BatchNorm2d(32), nn.GELU(),
            nn.MaxPool2d(2),
            # 128 → 64
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.GELU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.GELU(),
            nn.MaxPool2d(2),
            # 64 → 32
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.GELU(),
            nn.Conv2d(128, 128, 3, padding=1), nn.BatchNorm2d(128), nn.GELU(),
            nn.MaxPool2d(2),
            # 32 → 4×4
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.GELU(),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.cnn_head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256*4*4, 256), nn.GELU(), nn.Dropout(0.4),
        )
        self.geo_head = nn.Sequential(
            nn.Linear(8, 64), nn.GELU(),
            nn.Linear(64, 64), nn.GELU(),
        )
        self.fusion = nn.Sequential(
            nn.Linear(256 + 64, 128), nn.GELU(), nn.Dropout(0.3),
            nn.Linear(128, 32), nn.GELU(),
            nn.Linear(32, 1),
        )
        self._last_conv_layer = None  # for Grad-CAM

    def forward(self, img, geo):
        c = self.cnn_head(self.cnn(img))
        g = self.geo_head(geo)
        return self.fusion(torch.cat([c, g], dim=1)).squeeze(1)

    def predict(self, img, geo, threshold=0.5):
        self.eval()
        with torch.no_grad():
            prob = torch.sigmoid(self(img, geo)).item()
        return {"has_panhandle": prob >= threshold, "confidence": round(prob, 4)}


# ── Training ───────────────────────────────────────────────────────────────────

def build_splits(csv_path: str, val_ratio=0.15, test_ratio=0.15):
    with open(csv_path) as f:
        records = [r for r in csv.DictReader(f) if os.path.exists(r["png_path"])]

    random.seed(42)
    random.shuffle(records)
    n     = len(records)
    n_val = int(n * val_ratio)
    n_tst = int(n * test_ratio)
    return records[n_val+n_tst:], records[:n_val], records[n_val:n_val+n_tst]


def make_sampler(records):
    """Weighted sampler to handle class imbalance."""
    labels  = [int(r["label"]) for r in records]
    counts  = [labels.count(0), labels.count(1)]
    weights = [1.0 / counts[l] for l in labels]
    return WeightedRandomSampler(weights, len(weights))


def train():
    train_recs, val_recs, test_recs = build_splits(DATASET_CSV)
    log.info(f"Split — train:{len(train_recs)} val:{len(val_recs)} test:{len(test_recs)}")

    train_ds = PanhandleDataset(train_recs, augment=True)
    val_ds   = PanhandleDataset(val_recs,   augment=False)
    test_ds  = PanhandleDataset(test_recs,  augment=False)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE,
                              sampler=make_sampler(train_recs), num_workers=2)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False)
    test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE, shuffle=False)

    model     = PanhandleDetector().to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS)
    criterion = nn.BCEWithLogitsLoss()

    best_val_acc = 0.0

    for epoch in range(1, EPOCHS + 1):
        # --- train ---
        model.train()
        t_loss, t_correct = 0, 0
        for imgs, geos, labels in train_loader:
            imgs, geos, labels = imgs.to(DEVICE), geos.to(DEVICE), labels.to(DEVICE)
            optimizer.zero_grad()
            logits = model(imgs, geos)
            loss   = criterion(logits, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            t_loss    += loss.item()
            t_correct += ((torch.sigmoid(logits) >= 0.5) == labels.bool()).sum().item()
        scheduler.step()

        # --- validate ---
        model.eval()
        v_correct = 0
        with torch.no_grad():
            for imgs, geos, labels in val_loader:
                imgs, geos, labels = imgs.to(DEVICE), geos.to(DEVICE), labels.to(DEVICE)
                logits = model(imgs, geos)
                v_correct += ((torch.sigmoid(logits) >= 0.5) == labels.bool()).sum().item()

        t_acc = t_correct / len(train_ds)
        v_acc = v_correct / len(val_ds)
        log.info(f"Ep {epoch:3d} | loss {t_loss/len(train_loader):.4f} "
                 f"| train {t_acc:.3f} | val {v_acc:.3f}")

        if v_acc > best_val_acc:
            best_val_acc = v_acc
            torch.save(model.state_dict(), CHECKPOINT)
            log.info(f"  → saved (best val acc: {best_val_acc:.3f})")

    # --- test ---
    model.load_state_dict(torch.load(CHECKPOINT))
    model.eval()
    tp, fp, tn, fn = 0, 0, 0, 0
    with torch.no_grad():
        for imgs, geos, labels in test_loader:
            imgs, geos, labels = imgs.to(DEVICE), geos.to(DEVICE), labels.to(DEVICE)
            preds = (torch.sigmoid(model(imgs, geos)) >= 0.5)
            lbls  = labels.bool()
            tp += (preds & lbls).sum().item()
            fp += (preds & ~lbls).sum().item()
            tn += (~preds & ~lbls).sum().item()
            fn += (~preds & lbls).sum().item()

    prec = tp / (tp + fp + 1e-5)
    rec  = tp / (tp + fn + 1e-5)
    f1   = 2 * prec * rec / (prec + rec + 1e-5)
    log.info(f"\n=== Test Results ===")
    log.info(f"  Precision: {prec:.3f} | Recall: {rec:.3f} | F1: {f1:.3f}")
    log.info(f"  TP:{tp} FP:{fp} TN:{tn} FN:{fn}")


if __name__ == "__main__":
    train()