import random
import numpy as np
import torch
import editdistance

def set_seed(seed=42):
    """Fix random seeds across python, numpy, torch and cudnn for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # MPS seed setup (though manual_seed already sets it generally)
    torch.backends.cudnn.deterministic = True
    print("Seeds successfully set to:", seed)

def ctc_decode(log_probs, idx2char):
    """
    Greedy CTC decode: argmax over class logits at each time step,
    collapsing consecutive duplicates and removing CTC blank tokens.
    
    Args:
        log_probs: Tensor of shape (T, B, C)
        idx2char: Dictionary mapping class index to character string. Blank is at index 0.
        
    Returns:
        List of decoded strings of length B.
    """
    # log_probs shape: (T, B, C)
    indices = log_probs.argmax(2).permute(1, 0).cpu().numpy()  # shape -> (B, T)
    results = []
    for seq in indices:
        chars = []
        prev = -1
        for idx in seq:
            idx = int(idx)
            # 0 is the index for CTC blank token
            if idx != 0 and idx != prev:
                char = idx2char.get(idx, "")
                if char:
                    chars.append(char)
            prev = idx
        results.append("".join(chars))
    return results

def mean_cer(preds, targets):
    """
    Computes the Mean Character Error Rate (CER) using Levenshtein distance.
    
    Args:
        preds: List of predicted string sequences
        targets: List of ground-truth string sequences
        
    Returns:
        Float value representing the mean CER across the batch.
    """
    total_err = 0
    total_len = 0
    for p, t in zip(preds, targets):
        total_err += editdistance.eval(p, t)
        total_len += max(len(t), 1)
    return total_err / total_len if total_len > 0 else 0.0
