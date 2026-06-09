import os
from pathlib import Path
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms

# Default image dimensions
IMG_H, IMG_W = 64, 256

# Augmentation and transformation pipeline for training
train_tfm = transforms.Compose([
    transforms.Grayscale(),
    transforms.Resize((IMG_H, IMG_W)),
    transforms.RandomApply([transforms.GaussianBlur(3)], p=0.25),
    transforms.ColorJitter(brightness=0.3, contrast=0.3),
    transforms.RandomRotation(2),
    transforms.RandomPerspective(distortion_scale=0.2, p=0.2),
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5]),
])

# Transformation pipeline for validation and test
val_tfm = transforms.Compose([
    transforms.Grayscale(),
    transforms.Resize((IMG_H, IMG_W)),
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5]),
])

def resolve_img(base_dir, fname, dataset_root=None):
    """
    Search recursively for the image name if it's not directly under base_dir.
    """
    p = Path(base_dir) / fname
    if p.exists():
        return p
    p2 = Path(base_dir).parent / fname
    if p2.exists():
        return p2
    
    # Fallback to general search under dataset root
    search_root = dataset_root if dataset_root else Path(base_dir).parent
    matches = list(Path(search_root).rglob(fname))
    if matches:
        return matches[0]
        
    raise FileNotFoundError(f"Cannot find image file '{fname}' anywhere under '{search_root}'")

class CaptchaDataset(Dataset):
    """Dataset for training captcha recognition."""
    def __init__(self, img_dir, df, img_col, label_col, char2idx, tfm=None, dataset_root=None):
        self.img_dir   = Path(img_dir)
        self.df        = df.reset_index(drop=True)
        self.img_col   = img_col
        self.label_col = label_col
        self.char2idx  = char2idx
        self.tfm       = tfm
        self.dataset_root = dataset_root

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row   = self.df.iloc[idx]
        fname = str(row[self.img_col])
        label = str(row[self.label_col])
        img_path = resolve_img(self.img_dir, fname, self.dataset_root)
        img   = Image.open(img_path).convert("L")
        
        if self.tfm:
            img = self.tfm(img)
            
        encoded = torch.tensor([self.char2idx[c] for c in label if c in self.char2idx], dtype=torch.long)
        return img, encoded, label

class ValDataset(Dataset):
    """
    Validation dataset subset wrapping CaptchaDataset.
    Re-reads from disk using val_tfm so that train augmentations do not leak into validation.
    """
    def __init__(self, subset, base_ds, tfm):
        self.indices = subset.indices
        self.base_ds = base_ds
        self.tfm     = tfm

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        row   = self.base_ds.df.iloc[self.indices[idx]]
        fname = str(row[self.base_ds.img_col])
        label = str(row[self.base_ds.label_col])
        img_path = resolve_img(self.base_ds.img_dir, fname, self.base_ds.dataset_root)
        img   = Image.open(img_path).convert("L")
        
        if self.tfm:
            img = self.tfm(img)
            
        encoded = torch.tensor([self.base_ds.char2idx[c] for c in label if c in self.base_ds.char2idx], dtype=torch.long)
        return img, encoded, label

class TestDataset(Dataset):
    """Inference dataset for test images (without labels)."""
    def __init__(self, img_dir, tfm=None):
        self.files = sorted(list(Path(img_dir).glob("*.png")) + list(Path(img_dir).glob("*.jpg")))
        self.tfm   = tfm

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        p   = self.files[idx]
        img = Image.open(p).convert("L")
        if self.tfm:
            img = self.tfm(img)
        return img, p.name

def collate_fn(batch):
    """
    Collate function to prepare batch for CTC Loss.
    CTC loss in PyTorch expects targets flattened into a 1D tensor and target lengths.
    """
    imgs, labels, raw = zip(*batch)
    imgs       = torch.stack(imgs)
    tgt_lens   = torch.tensor([len(l) for l in labels], dtype=torch.long)
    tgt_concat = torch.cat(labels)
    return imgs, tgt_concat, tgt_lens, list(raw)
