import argparse
import os, warnings
warnings.filterwarnings("ignore")

import numpy as np
from PIL import Image, ImageOps
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt
from tqdm import tqdm

# ... (Définitions des classes/datasets identiques)
# ========== Utils: CLAHE (comme à l'entraînement) ==========
def apply_clahe_uint8(gray_uint8):
    try:
        import cv2
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        return clahe.apply(gray_uint8)
    except Exception:
        pil = Image.fromarray(gray_uint8, mode="L")
        pil = ImageOps.equalize(pil)
        return np.array(pil, dtype=np.uint8)

# ========== Modèle U-Net (identique au train) ==========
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
        self.enc1 = DoubleConv(in_ch, 64);   self.pool1 = nn.MaxPool2d(2)
        self.enc2 = DoubleConv(64, 128);     self.pool2 = nn.MaxPool2d(2)
        self.enc3 = DoubleConv(128, 256);    self.pool3 = nn.MaxPool2d(2)
        self.enc4 = DoubleConv(256, 512);    self.pool4 = nn.MaxPool2d(2)
        self.bottleneck = DoubleConv(512, 1024)
        self.up1 = nn.ConvTranspose2d(1024, 512, 2, stride=2); self.dec1 = DoubleConv(1024, 512)
        self.up2 = nn.ConvTranspose2d(512, 256, 2, stride=2);  self.dec2 = DoubleConv(512, 256)
        self.up3 = nn.ConvTranspose2d(256, 128, 2, stride=2);  self.dec3 = DoubleConv(256, 128)
        self.up4 = nn.ConvTranspose2d(128, 64, 2, stride=2);   self.dec4 = DoubleConv(128, 64)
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

# ========== Dataset Test ==========
class TestDataset(Dataset):
    """
    Lit images de test (+ masques optionnels) et applique la même préproc.
    Construit label_mask (positifs + fond lointain) pour un Dice masqué cohérent.
    """
    def __init__(self, root="./Dataset", split="test", img_size=512, dist_neg_radius=8):
        self.img_dir  = os.path.join(root, split, "images")
        self.mask_dir = os.path.join(root, split, "masks")
        self.img_size = img_size
        self.dist_neg_radius = dist_neg_radius

        self.images = sorted([f for f in os.listdir(self.img_dir)
                              if f.lower().endswith(('.png','.jpg','.jpeg','.tif','.tiff'))])
        if not self.images:
            raise RuntimeError(f"Aucune image trouvée dans {self.img_dir}")

    def _load_x(self, path):
        img = Image.open(path).convert("L")
        img = img.resize((self.img_size, self.img_size), Image.BILINEAR)
        arr = np.array(img, dtype=np.uint8)
        arr = apply_clahe_uint8(arr)
        arr = arr.astype(np.float32)/255.0
        return torch.from_numpy(arr)[None, ...]   # [1,H,W], float

    def _load_y(self, name):
        mname = name.rsplit('.',1)[0] + ".png"
        mpath = os.path.join(self.mask_dir, mname)
        if os.path.exists(mpath):
            m = Image.open(mpath).convert("L")
            m = m.resize((self.img_size, self.img_size), Image.NEAREST)
            y = (np.array(m, dtype=np.uint8) > 0).astype(np.float32)  # {0,1}
            return y
        return None

    def __len__(self): return len(self.images)

    def __getitem__(self, idx):
        name = self.images[idx]
        x = self._load_x(os.path.join(self.img_dir, name))
        y = self._load_y(name)  # None si masque absent
        if y is not None:
            m_np  = y.astype(np.uint8)
            dist  = distance_transform_edt(1 - m_np)
            farbg = (dist > self.dist_neg_radius).astype(np.float32)
            label_mask = np.clip(m_np + farbg, 0, 1).astype(np.float32)
            y  = torch.from_numpy(y)[None, ...]
            lm = torch.from_numpy(label_mask)[None, ...]
        else:
            lm = None
        return x, y, lm, name

# ========== Post-traitement léger ==========
def postprocess_binary(mask_bin, min_size=64, closing_radius=1):
    try:
        from skimage.morphology import remove_small_objects, binary_closing, disk
        mb = mask_bin.astype(bool)
        mb = remove_small_objects(mb, min_size=min_size)
        if closing_radius > 0:
            mb = binary_closing(mb, footprint=disk(closing_radius))
        return mb.astype(np.uint8)
    except Exception:
        return mask_bin

# ========== Sauvegardes ==========
def save_gray_png(path, arr_float01):
    arr = (np.clip(arr_float01, 0, 1) * 255).astype(np.uint8)
    Image.fromarray(arr).save(path)

def save_binary_png(path, arr_bin01):
    arr = (arr_bin01 > 0).astype(np.uint8) * 255
    Image.fromarray(arr).save(path)

def save_overlay(path, base_uint8, mask_bin01, alpha=0.5):
    base = Image.fromarray(base_uint8).convert('RGB')
    r,g,b = base.split()
    r = np.maximum(np.array(r), (mask_bin01.astype(np.uint8)*255))
    g = (np.array(g) * (1 - alpha*(mask_bin01>0))).astype(np.uint8)
    b = (np.array(b) * (1 - alpha*(mask_bin01>0))).astype(np.uint8)
    Image.merge('RGB', (Image.fromarray(r), Image.fromarray(g), Image.fromarray(b))).save(path)

# ========== Métrique Dice masqué ==========
@torch.no_grad()
def masked_dice_from_probs(probs_01, y, label_mask, thr=0.5, eps=1e-6):
    p = (probs_01 > thr).float()
    inter = (p * y * label_mask).sum()
    denom = (p * label_mask).sum() + (y * label_mask).sum() + eps
    return (2.0 * inter / denom).item()

def get_args():
    parser = argparse.ArgumentParser(description="UNet Masked Testing portable")
    parser.add_argument('--data_dir', type=str, required=True, help='Chemin dataset')
    parser.add_argument('--split', type=str, default='test', help='split à tester (default: test)')
    parser.add_argument('--checkpoint', type=str, required=True, help='Poids du modèle (.pth)')
    parser.add_argument('--out_dir', type=str, default='./predictions_test', help="Dossier de sortie")
    parser.add_argument('--img_size', type=int, default=512)
    parser.add_argument('--threshold', type=float, default=0.5)
    parser.add_argument('--min_size', type=int, default=64)
    parser.add_argument('--closing_radius', type=int, default=1)
    parser.add_argument('--dist_neg_radius', type=int, default=8)
    parser.add_argument('--num_workers', type=int, default=2)
    parser.add_argument('--cpu', action='store_true', help='Force le test sur CPU')
    return parser.parse_args()

def main(args):
    DATA_DIR        = args.data_dir
    SPLIT           = args.split
    CHECKPOINT_PATH = args.checkpoint
    OUT_DIR         = args.out_dir
    IMG_SIZE        = args.img_size
    THRESH          = args.threshold
    MIN_SIZE        = args.min_size
    CLOSING_RADIUS  = args.closing_radius
    DIST_NEG_R      = args.dist_neg_radius
    NUM_WORKERS     = args.num_workers
    FORCE_CPU       = args.cpu

    device = torch.device("cpu" if FORCE_CPU or not torch.cuda.is_available() else "cuda")
    print("Device:", device)

    ds = TestDataset(DATA_DIR, SPLIT, IMG_SIZE, DIST_NEG_R)
    dl = DataLoader(ds, batch_size=1, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)
    model = UNet(in_ch=1, num_classes=1).to(device)
    state = torch.load(CHECKPOINT_PATH, map_location=device)
    model.load_state_dict(state)
    model.eval()

    out_root = os.path.join(OUT_DIR, SPLIT)
    os.makedirs(os.path.join(out_root, "probs"), exist_ok=True)
    os.makedirs(os.path.join(out_root, "masks_bin"), exist_ok=True)
    os.makedirs(os.path.join(out_root, "overlays"), exist_ok=True)

    dices = []
    with torch.no_grad():
        pbar = tqdm(dl, desc=f"Testing on {SPLIT}")
        for x, y, lm, name in pbar:
            x = x.to(device)
            logits = model(x)
            probs  = torch.sigmoid(logits).cpu()[0,0]
            bin_mask = (probs.numpy() > THRESH).astype(np.uint8)
            bin_mask = postprocess_binary(bin_mask, MIN_SIZE, CLOSING_RADIUS)
            stem = name[0].rsplit('.',1)[0]
            save_gray_png(os.path.join(out_root,"probs",    f"{stem}_prob.png"), probs.numpy())
            save_binary_png(os.path.join(out_root,"masks_bin",f"{stem}_bin.png"), bin_mask)
            x_uint8 = (x.cpu().numpy()[0,0] * 255).astype(np.uint8)
            save_overlay(os.path.join(out_root,"overlays", f"{stem}_overlay.png"), x_uint8, bin_mask, alpha=0.5)
            if y[0] is not None and lm[0] is not None:
                d = masked_dice_from_probs(probs, y[0].float(), lm[0].float(), thr=THRESH)
                dices.append(d); pbar.set_postfix(dice=f"{d:.4f}")
    if dices:
        print(f"Dice masqué moyen ({SPLIT}) : {np.mean(dices):.4f}")
    else:
        print("Aucun masque GT trouvé dans test/masks — métriques non calculées.")

if __name__ == "__main__":
    args = get_args()
    main(args)
