import argparse
import os, math, warnings
warnings.filterwarnings("ignore")

import numpy as np
from PIL import Image, ImageOps
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms import functional as TF
from scipy.ndimage import distance_transform_edt
from tqdm import tqdm

# ========= Prétraitements (CLAHE) =========
def apply_clahe_uint8(gray_uint8):
    """
    gray_uint8: np.uint8 [H,W] (0..255)
    Renvoie np.uint8 [H,W] après CLAHE (si cv2 dispo), sinon equalize simple.
    """
    try:
        import cv2
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        out = clahe.apply(gray_uint8)
        return out
    except Exception:
        # Fallback: equalize via PIL
        pil = Image.fromarray(gray_uint8, mode="L")
        pil = ImageOps.equalize(pil)
        return np.array(pil, dtype=np.uint8)

# ========= Modèle U-Net (binaire) =========
class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )
    def forward(self, x): return self.conv(x)

class UNet(nn.Module):
    def __init__(self, in_ch=1, num_classes=1):
        super().__init__()
        self.enc1 = DoubleConv(in_ch, 64)
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = DoubleConv(64, 128)
        self.pool2 = nn.MaxPool2d(2)
        self.enc3 = DoubleConv(128, 256)
        self.pool3 = nn.MaxPool2d(2)
        self.enc4 = DoubleConv(256, 512)
        self.pool4 = nn.MaxPool2d(2)

        self.bottleneck = DoubleConv(512, 1024)

        self.up1 = nn.ConvTranspose2d(1024, 512, 2, stride=2)
        self.dec1 = DoubleConv(1024, 512)
        self.up2 = nn.ConvTranspose2d(512, 256, 2, stride=2)
        self.dec2 = DoubleConv(512, 256)
        self.up3 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.dec3 = DoubleConv(256, 128)
        self.up4 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.dec4 = DoubleConv(128, 64)

        self.out = nn.Conv2d(64, num_classes, 1)  # logits

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))
        e4 = self.enc4(self.pool3(e3))

        b  = self.bottleneck(self.pool4(e4))

        d1 = self.dec1(torch.cat([self.up1(b),  e4], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d1), e3], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d2), e2], dim=1))
        d4 = self.dec4(torch.cat([self.up4(d3), e1], dim=1))
        return self.out(d4)

# ========= Dataset avec label_mask =========
class SegmentationDataset(Dataset):
    """
    - Lit image & masque (partiel autorisé).
    - Applique CLAHE (grayscale) et normalise en [0,1].
    - Construit label_mask = 1 pour:
        * les pixels positifs (masque==1)
        * le fond "loin" des vaisseaux (distance > dist_neg_radius)
      => Les autres pixels (proches) sont ignorés dans la perte.
    """
    def __init__(self, root_dir, split='train', img_size=512, dist_neg_radius=8):
        super().__init__()
        self.root_dir = os.path.join(root_dir, split)
        self.img_dir  = os.path.join(self.root_dir, 'images')
        self.mask_dir = os.path.join(self.root_dir, 'masks')
        self.img_size = img_size
        self.dist_neg_radius = dist_neg_radius

        self.images = sorted([f for f in os.listdir(self.img_dir)
                              if f.lower().endswith(('.jpg','.jpeg','.png','tif','tiff'))])
        if len(self.images) == 0:
            raise RuntimeError(f"Aucune image trouvée dans {self.img_dir}")

    def _load_image(self, path):
        img = Image.open(path).convert('L')           # grayscale
        img = img.resize((self.img_size, self.img_size), Image.BILINEAR)
        # CLAHE
        arr = np.array(img, dtype=np.uint8)
        arr = apply_clahe_uint8(arr)
        # normalisation [0,1]
        arr = arr.astype(np.float32) / 255.0
        tensor = torch.from_numpy(arr)[None, ...]     # [1,H,W]
        return tensor

    def _load_mask(self, path_like_img):
        mask_name = os.path.basename(path_like_img)
        mask_name = mask_name.rsplit('.',1)[0] + '.png'
        mpath = os.path.join(self.mask_dir, mask_name)
        if os.path.exists(mpath):
            m = Image.open(mpath).convert('L')
            m = m.resize((self.img_size, self.img_size), Image.NEAREST)
            m = np.array(m, dtype=np.uint8)
            y = (m > 0).astype(np.float32)            # {0,1}
        else:
            y = np.zeros((self.img_size, self.img_size), dtype=np.float32)
        return y

    def __len__(self): return len(self.images)

    def __getitem__(self, idx):
        img_name = self.images[idx]
        img_path = os.path.join(self.img_dir, img_name)

        x  = self._load_image(img_path)               # [1,H,W], float32
        y  = self._load_mask(img_path)                # [H,W],   float32 {0,1}

        # label_mask = positifs + fond lointain
        m_np = y.astype(np.uint8)
        dist = distance_transform_edt(1 - m_np)       # distance sur le fond
        far_bg = (dist > self.dist_neg_radius).astype(np.float32)
        label_mask = np.clip(m_np + far_bg, 0, 1)     # {0,1}

        y  = torch.from_numpy(y)[None, ...]           # [1,H,W]
        lm = torch.from_numpy(label_mask)[None, ...]  # [1,H,W]
        return x, y, lm

# ========= Pertes & métriques (masquées) =========
def masked_bce_dice_loss(logits, y, label_mask, eps=1e-6):
    """
    logits: [B,1,H,W]  (sortie du modèle, non sigmoïdée)
    y:      [B,1,H,W]  (0/1)
    label_mask: [B,1,H,W] (1 = utiliser, 0 = ignorer)
    """
    p = torch.sigmoid(logits)
    # BCE masquée
    bce = F.binary_cross_entropy(p, y, reduction='none')
    bce = (bce * label_mask).sum() / (label_mask.sum() + eps)

    # Dice masqué (soft)
    inter = (p * y * label_mask).sum()
    denom = (p * label_mask).sum() + (y * label_mask).sum() + eps
    dice = 1.0 - (2.0 * inter / denom)

    return bce + dice

@torch.no_grad()
def masked_dice_score_from_logits(logits, y, label_mask, thr=0.5, eps=1e-6):
    p = (torch.sigmoid(logits) > thr).float()
    inter = (p * y * label_mask).sum()
    denom = (p * label_mask).sum() + (y * label_mask).sum() + eps
    return (2.0 * inter / denom).item()

# ========= Entraînement & Validation =========
def train_epoch(model, loader, optimizer, device):
    model.train(); tot_loss=tot_dice=0.0
    pbar = tqdm(loader, desc="Training", leave=False)
    for x, y, lm in pbar:
        x, y, lm = x.to(device), y.to(device), lm.to(device)
        optimizer.zero_grad()
        logits = model(x)
        loss = masked_bce_dice_loss(logits, y, lm)
        loss.backward()
        optimizer.step()

        dice = masked_dice_score_from_logits(logits, y, lm)
        tot_loss += loss.item(); tot_dice += dice
        pbar.set_postfix(loss=f"{loss.item():.4f}", dice=f"{dice:.4f}")
    n = len(loader)
    return tot_loss/n, tot_dice/n

@torch.no_grad()
def validate(model, loader, device):
    model.eval(); tot_loss=tot_dice=0.0
    for x, y, lm in tqdm(loader, desc="Validation", leave=False):
        x, y, lm = x.to(device), y.to(device), lm.to(device)
        logits = model(x)
        loss = masked_bce_dice_loss(logits, y, lm)
        dice = masked_dice_score_from_logits(logits, y, lm)
        tot_loss += loss.item(); tot_dice += dice
    n = len(loader)
    return tot_loss/n, tot_dice/n


# ========= Ajout de la gestion d'arguments =========
def get_args():
    parser = argparse.ArgumentParser(description="UNet Masked Training portable")
    parser.add_argument('--data_dir', type=str, required=True, help='Chemin racine du dataset')
    parser.add_argument('--epochs', type=int, default=30, help='Nombre d\'époques')
    parser.add_argument('--img_size', type=int, default=512)
    parser.add_argument('--batch_size', type=int, default=1)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--dist_neg_radius', type=int, default=8)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--save_path', type=str, default='best_unet_masked.pth', help="Chemin pour sauvegarder le modèle")
    return parser.parse_args()

# ========= Main modifié =========
def main(args):
    DATA_DIR = args.data_dir
    IMG_SIZE = args.img_size
    BATCH_SIZE = args.batch_size
    EPOCHS = args.epochs
    LR = args.lr
    WEIGHT_DEC = args.weight_decay
    DIST_NEG_R = args.dist_neg_radius
    NUM_WORKERS = args.num_workers
    SAVE_PATH = args.save_path

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    train_ds = SegmentationDataset(DATA_DIR, 'train', IMG_SIZE, DIST_NEG_R)
    val_ds   = SegmentationDataset(DATA_DIR, 'val',   IMG_SIZE, DIST_NEG_R)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, pin_memory=True)
    val_loader   = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)
    print(f"Train: {len(train_ds)} images | Val: {len(val_ds)} images")

    model = UNet(in_ch=1, num_classes=1).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DEC)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=8, factor=0.5)

    best_dice = 0.0
    history = {"train_loss":[], "train_dice":[], "val_loss":[], "val_dice":[]}

    for epoch in range(1, EPOCHS+1):
        print(f"\nEpoch {epoch}/{EPOCHS}")
        tr_loss, tr_dice = train_epoch(model, train_loader, optimizer, device)
        va_loss, va_dice = validate(model, val_loader, device)
        scheduler.step(va_loss)
        history["train_loss"].append(tr_loss); history["train_dice"].append(tr_dice)
        history["val_loss"].append(va_loss);   history["val_dice"].append(va_dice)
        print(f"Train  - Loss: {tr_loss:.4f} | Dice: {tr_dice:.4f}")
        print(f"Val    - Loss: {va_loss:.4f} | Dice: {va_dice:.4f}")
        if va_dice > best_dice:
            best_dice = va_dice
            torch.save(model.state_dict(), SAVE_PATH)
            print(f"✅ Modèle sauvegardé: {SAVE_PATH} (val Dice={best_dice:.4f})")
    torch.save(history, "training_history_masked.pth")
    print("\nTerminé. Best val Dice:", f"{best_dice:.4f}")

if __name__ == "__main__":
    args = get_args()
    main(args)
