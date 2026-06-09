import os
import random
import argparse
import zipfile
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from collections import Counter, defaultdict

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
import gdown

# Import local modules
from utils import set_seed, ctc_decode, mean_cer
from dataset import CaptchaDataset, ValDataset, train_tfm, val_tfm, collate_fn
from model import CRNN

warnings.filterwarnings("ignore")

# Default settings
DEFAULT_FOLDER_ID = "1lRUA-1uCCXfks8kpypFV-4f0UepWoLkU"
DEFAULT_DATA_DIR = "./dataset"

def parse_args():
    parser = argparse.ArgumentParser(description="Train CRNN + CTC on distorted text sequence images")
    parser.add_argument("--data_dir", type=str, default=DEFAULT_DATA_DIR, help="Path to extract dataset")
    parser.add_argument("--epochs", type=int, default=35, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--patience", type=int, default=8, help="Early stopping patience")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--save_path", type=str, default="./best_crnn.pth", help="Path to save best model weight file")
    return parser.parse_args()

def download_and_extract_dataset(folder_id, data_dir):
    data_path = Path(data_dir)
    data_path.mkdir(exist_ok=True)
    
    # Check if images already exist
    imgs = list(data_path.rglob("*.png")) + list(data_path.rglob("*.jpg"))
    if len(imgs) >= 25000:
        print(f"Dataset already present under {data_dir} with {len(imgs)} images.")
        return
        
    print(f"Downloading dataset from Google Drive folder ID {folder_id}...")
    try:
        gdown.download_folder(
            f"https://drive.google.com/drive/folders/{folder_id}",
            output=str(data_path),
            quiet=False,
            use_cookies=False
        )
        for zp in data_path.rglob("*.zip"):
            print(f"Extracting {zp.name}...")
            with zipfile.ZipFile(zp) as z:
                z.extractall(data_path)
            zp.unlink()
    except Exception as e:
        print(f"Download failed: {e}. Please check connection or folder permissions.")

def run_epoch(model, loader, ctc_loss, device, idx2char, opt=None):
    is_train = opt is not None
    model.train() if is_train else model.eval()
    total_loss, n_batches = 0.0, 0
    all_preds, all_targets = [], []

    ctx = torch.enable_grad() if is_train else torch.no_grad()
    with ctx:
        for imgs, tgt, tgt_lens, raw in loader:
            imgs     = imgs.to(device)
            tgt      = tgt.to(device)
            tgt_lens = tgt_lens.to(device)

            logp     = model(imgs)
            T, B, _  = logp.shape
            inp_lens = torch.full((B,), T, dtype=torch.long, device=device)
            loss     = ctc_loss(logp, tgt, inp_lens, tgt_lens)

            if is_train:
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                opt.step()

            total_loss  += loss.item()
            n_batches   += 1
            all_preds.extend(ctc_decode(logp, idx2char))
            all_targets.extend(raw)

    return total_loss / max(n_batches, 1), mean_cer(all_preds, all_targets), all_preds, all_targets

def main():
    args = parse_args()
    set_seed(args.seed)
    
    # Device setup: GPU, MPS (Apple Silicon), or CPU
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print("Using device:", device)

    # 1. Download and Extract Data
    download_and_extract_dataset(DEFAULT_FOLDER_ID, args.data_dir)
    
    # Locate directories
    data_path = Path(args.data_dir)
    all_img_dirs = {}
    for d in [data_path] + [p for p in data_path.rglob("*") if p.is_dir()]:
        imgs = list(d.glob("*.png")) + list(d.glob("*.jpg"))
        if imgs:
            all_img_dirs[d] = len(imgs)
            
    sorted_dirs = sorted(all_img_dirs, key=all_img_dirs.get, reverse=True)
    train_candidates = [d for d in sorted_dirs if "train" in d.name.lower()]
    test_candidates  = [d for d in sorted_dirs if "test"  in d.name.lower()]
    
    train_dir = train_candidates[0] if train_candidates else sorted_dirs[0]
    csv_candidates = sorted(data_path.rglob("*.csv"),
        key=lambda p: 0 if any(k in p.stem.lower() for k in ("label","train","gt","annotation")) else 1)
    label_csv = csv_candidates[0] if csv_candidates else None
    
    print(f"TRAIN_DIR: {train_dir}")
    print(f"LABEL_CSV: {label_csv}")
    
    if not label_csv:
        raise FileNotFoundError("Could not locate label CSV file in dataset directory.")
        
    df = pd.read_csv(label_csv)
    img_keywords   = ("image","file","filename","img","name","path")
    label_keywords = ("label","text","seq","target","gt","word","caption")
    
    img_col   = next((c for c in df.columns if c.lower() in img_keywords),   df.columns[0])
    label_col = next((c for c in df.columns if c.lower() in label_keywords),
                     next((c for c in df.columns if c != img_col), df.columns[-1]))
                     
    df[img_col]   = df[img_col].astype(str)
    df[label_col] = df[label_col].astype(str)
    labels        = df[label_col].tolist()
    
    # Vocab definitions
    CHARSET     = sorted(set("".join(labels)))
    num_classes = len(CHARSET) + 1
    char2idx    = {c: i+1 for i, c in enumerate(CHARSET)}
    idx2char    = {v: k for k, v in char2idx.items()}
    idx2char[0] = ""
    
    print(f"Vocab size: {len(CHARSET)}")
    print(f"Sequence length: min={min(len(l) for l in labels)} max={max(len(l) for l in labels)}")

    # 2. EDA Statistics & Plots
    assets_dir = Path("./assets")
    assets_dir.mkdir(exist_ok=True)
    
    # Save label statistics EDA chart
    freq = Counter("".join(labels))
    chars_s = sorted(freq, key=freq.get, reverse=True)
    seq_lens = [len(l) for l in labels]
    digits = sum(v for k,v in freq.items() if k.isdigit())
    uppers = sum(v for k,v in freq.items() if k.isupper())
    lowers = sum(v for k,v in freq.items() if k.islower())
    others = sum(v for k,v in freq.items() if not k.isalnum())
    
    fig = plt.figure(figsize=(16, 5))
    gs  = gridspec.GridSpec(1, 3, figure=fig, wspace=0.35)
    
    ax1 = fig.add_subplot(gs[0])
    ax1.hist(seq_lens, bins=range(min(seq_lens), max(seq_lens)+2), color="steelblue", edgecolor="white", alpha=0.85)
    ax1.set(title="Sequence Length Distribution", xlabel="Length", ylabel="Count")
    ax1.grid(axis="y", alpha=0.3)
    
    ax2 = fig.add_subplot(gs[1])
    ax2.bar(chars_s, [freq[c] for c in chars_s], color="coral", edgecolor="white")
    ax2.set(title="Character Frequency", xlabel="Character", ylabel="Count")
    ax2.tick_params(axis="x", rotation=60)
    ax2.grid(axis="y", alpha=0.3)
    
    ax3 = fig.add_subplot(gs[2])
    vals = [x for x in [digits, uppers, lowers, others] if x > 0]
    lbls = [l for l,x in zip(["Digits","Uppercase","Lowercase","Others"], [digits, uppers, lowers, others]) if x > 0]
    ax3.pie(vals, labels=lbls, autopct="%1.1f%%", startangle=140, colors=["#4C72B0","#DD8452","#55A868","#C44E52"])
    ax3.set_title("Character Type Breakdown")
    
    plt.suptitle("Label Statistics", fontsize=14, fontweight="bold")
    plt.savefig(assets_dir / "eda_charts.png", bbox_inches="tight", dpi=150)
    plt.close()

    # 3. Create Dataset splits
    base_ds = CaptchaDataset(train_dir, df, img_col, label_col, char2idx, train_tfm, dataset_root=args.data_dir)
    n_val   = max(1, int(len(base_ds) * 0.1))
    n_train = len(base_ds) - n_val
    train_sub, val_sub = random_split(base_ds, [n_train, n_val], generator=torch.Generator().manual_seed(args.seed))
    
    val_ds_clean = ValDataset(val_sub, base_ds, val_tfm)
    train_loader = DataLoader(train_sub, args.batch_size, shuffle=True, collate_fn=collate_fn, num_workers=2, pin_memory=True)
    val_loader   = DataLoader(val_ds_clean, args.batch_size, shuffle=False, collate_fn=collate_fn, num_workers=2, pin_memory=True)

    # 4. Model and Training setup
    model = CRNN(num_classes).to(device)
    ctc_loss = nn.CTCLoss(blank=0, zero_infinity=True).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-5)

    best_cer = float("inf")
    best_state = None
    history = {"train_loss": [], "val_loss": [], "train_cer": [], "val_cer": []}
    no_imp = 0

    print("Beginning training loop...")
    for epoch in range(1, args.epochs + 1):
        t_loss, t_cer, _, _          = run_epoch(model, train_loader, ctc_loss, device, idx2char, opt)
        v_loss, v_cer, v_preds, v_gt = run_epoch(model, val_loader,   ctc_loss, device, idx2char, None)
        sched.step()

        history["train_loss"].append(t_loss)
        history["val_loss"].append(v_loss)
        history["train_cer"].append(t_cer)
        history["val_cer"].append(v_cer)

        print(f"epoch {epoch:02d}/{args.epochs} | loss {t_loss:.4f}/{v_loss:.4f} | CER {t_cer:.4f}/{v_cer:.4f}")

        if v_cer < best_cer:
            best_cer = v_cer
            no_imp = 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            torch.save(best_state, args.save_path)
            print(f"  -> Saved new best checkpoint to {args.save_path}")
        else:
            no_imp += 1
            if no_imp >= args.patience:
                print(f"Early stopped! Best val CER: {best_cer:.4f}")
                break

    # Save training curves plot
    epochs_ran = range(1, len(history["train_loss"]) + 1)
    fig, axes  = plt.subplots(1, 2, figsize=(13, 4))
    
    axes[0].plot(epochs_ran, history["train_loss"], label="train")
    axes[0].plot(epochs_ran, history["val_loss"],   label="val")
    axes[0].set_title("CTC Loss")
    axes[0].set_xlabel("epoch")
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    
    axes[1].plot(epochs_ran, history["train_cer"], label="train CER")
    axes[1].plot(epochs_ran, history["val_cer"],   label="val CER")
    axes[1].set_title(f"CER (best val = {best_cer:.4f})")
    axes[1].set_xlabel("epoch")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(assets_dir / "training_curves.png", dpi=120)
    plt.close()
    
    print(f"Training successfully completed. Best Validation CER: {best_cer:.4f}")

if __name__ == "__main__":
    main()
