import os
import argparse
from pathlib import Path
import pandas as pd
import torch
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

# Import local modules
from utils import set_seed, ctc_decode
from dataset import TestDataset, val_tfm
from model import CRNN

# Standard fallback vocabulary if label CSV is not present
DEFAULT_CHARSET = list("+-.0123456789ABDEFGHJKMNPRSTUVWXYZa")  # 35 characters
# Wait, let's list the exact 38 characters:
# '+', '-', '.', '0'-'9' (10), 'A'-'Z' except I, O, L (23), 'a', 'r' (2)
EXACT_CHARSET = sorted(list("+-.") + [str(i) for i in range(10)] + 
                       [c for c in "ABCDEFGHJKMNPQRSTUVWXYZ"] + ["a", "r"])

def parse_args():
    parser = argparse.ArgumentParser(description="Predict sequence text from test captcha images")
    parser.add_argument("--test_dir", type=str, default="./dataset/cig_ps/test_images", help="Path to test images folder")
    parser.add_argument("--model_path", type=str, default="./best_crnn.pth", help="Path to saved model weights")
    parser.add_argument("--output_csv", type=str, default="./submission_Anubhav_24124005.csv", help="Path to output submission file")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--data_dir", type=str, default="./dataset", help="Dataset root to find training CSV for dynamic vocab")
    return parser.parse_args()

def load_vocab(data_dir):
    """
    Tries to dynamically load vocabulary from the training dataset label CSV.
    Falls back to the exact pre-defined 38 captcha characters if missing.
    """
    data_path = Path(data_dir)
    csv_candidates = sorted(data_path.rglob("*.csv"),
        key=lambda p: 0 if any(k in p.stem.lower() for k in ("label","train","gt","annotation")) else 1)
        
    if csv_candidates:
        csv_file = csv_candidates[0]
        try:
            df = pd.read_csv(csv_file)
            label_keywords = ("label","text","seq","target","gt","word","caption")
            label_col = next((c for c in df.columns if c.lower() in label_keywords), df.columns[-1])
            labels = df[label_col].astype(str).tolist()
            charset = sorted(set("".join(labels)))
            print(f"Dynamically loaded vocabulary of size {len(charset)} from {csv_file.name}")
            return charset
        except Exception as e:
            print(f"Could not load vocabulary dynamically: {e}. Using fallback.")
            
    print(f"Using exact pre-defined vocabulary of size {len(EXACT_CHARSET)}")
    return EXACT_CHARSET

def main():
    args = parse_args()
    
    # Device setup: GPU, MPS, or CPU
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print("Using device:", device)

    # 1. Load Vocab mapping
    charset = load_vocab(args.data_dir)
    num_classes = len(charset) + 1
    
    # Map index to char
    char2idx = {c: i+1 for i, c in enumerate(charset)}
    idx2char = {v: k for k, v in char2idx.items()}
    idx2char[0] = ""

    # 2. Setup Test Dataloader
    if not Path(args.test_dir).exists():
        raise FileNotFoundError(f"Test directory not found: {args.test_dir}")
        
    test_ds = TestDataset(args.test_dir, val_tfm)
    test_loader = DataLoader(test_ds, args.batch_size, shuffle=False, num_workers=2)
    print(f"Total test images: {len(test_ds)}")

    # 3. Load Model and Weights
    model = CRNN(num_classes).to(device)
    if not Path(args.model_path).exists():
        raise FileNotFoundError(f"Model weight file not found: {args.model_path}")
        
    checkpoint = torch.load(args.model_path, map_location=device)
    model.load_state_dict(checkpoint)
    model.eval()
    print(f"Loaded weights successfully from {args.model_path}")

    # 4. Inference loop
    rows = []
    vis_imgs = []
    vis_preds = []
    
    print("Running inference...")
    with torch.no_grad():
        for imgs, fnames in test_loader:
            logp = model(imgs.to(device))
            preds = ctc_decode(logp, idx2char)
            for fname, pred in zip(fnames, preds):
                rows.append({"image": fname, "prediction": pred})
            
            # Save a few samples for visualization
            if len(vis_imgs) < 16:
                vis_imgs.extend(imgs)
                vis_preds.extend(preds)

    # 5. Export to CSV
    sub = pd.DataFrame(rows)
    # Ensure folder path exists
    Path(args.output_csv).parent.mkdir(exist_ok=True)
    sub.to_csv(args.output_csv, index=False)
    print(f"Predictions saved to: {args.output_csv}")
    print("\nSample predictions:")
    print(sub.head(10).to_string(index=False))

    # 6. Save visual test prediction grid plot
    assets_dir = Path("./assets")
    assets_dir.mkdir(exist_ok=True)
    
    n_sample = min(16, len(vis_preds))
    fig, axes = plt.subplots(4, 4, figsize=(15, 8))
    for i, ax in enumerate(axes.flat):
        if i >= n_sample:
            ax.axis("off")
            continue
        # Un-normalize image back to [0.0, 1.0] range
        img = (vis_imgs[i] * 0.5 + 0.5).clamp(0, 1).squeeze().cpu().numpy()
        pred = vis_preds[i]
        ax.imshow(img, cmap="gray")
        ax.set_title(f"Prediction: {pred}", fontsize=9, color="blue")
        ax.axis("off")
    plt.suptitle("Test set sample predictions check", y=1.01)
    plt.tight_layout()
    plt.savefig(assets_dir / "test_predictions_check.png", dpi=120)
    plt.close()
    print(f"Saved test predictions check visualization to {assets_dir / 'test_predictions_check.png'}")

if __name__ == "__main__":
    main()
