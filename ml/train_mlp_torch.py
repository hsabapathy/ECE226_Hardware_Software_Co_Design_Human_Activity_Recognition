"""PyTorch MLP on UCI HAR 561 features: 561 -> 64 -> 32 -> 6.

Optional PCA front end:  --pca 32  gives  561 -(PCA)-> 32 -> 64 -> 32 -> 6.
The standardize+PCA step is one affine map saved to har_pca{K}_proj.npz
(W: (K, 561), b: (K,)) so it can run outside the network (e.g. on the CPU).
"""
import argparse
import copy
from pathlib import Path

import numpy as np
import torch
from torch import nn

from har_torch import get_dataloaders

ROOT = Path(__file__).resolve().parent


def build_model(in_features: int = 561) -> nn.Sequential:
    # No softmax layer: nn.CrossEntropyLoss applies log-softmax itself.
    return nn.Sequential(
        nn.Linear(in_features, 64), nn.ReLU(),
        nn.Linear(64, 32), nn.ReLU(),
        nn.Linear(32, 6),
    )


@torch.no_grad()
def evaluate(model, dl, loss_fn):
    model.eval()
    total_loss, correct, n = 0.0, 0, 0
    for xb, yb in dl:
        logits = model(xb)
        total_loss += loss_fn(logits, yb).item() * len(yb)
        correct += (logits.argmax(1) == yb).sum().item()
        n += len(yb)
    return total_loss / n, correct / n


def train(pca=None, seed=0, epochs=50, batch=64, lr=1e-3, patience=8, verbose=True,
          whiten=True):
    """Train one model. Returns (model, info, test_acc, test_loss, best_val_acc, best_epoch)."""
    torch.manual_seed(seed)
    train_dl, val_dl, test_dl, info = get_dataloaders(batch_size=batch, seed=seed,
                                                      pca_components=pca, whiten=whiten)
    model = build_model(info["num_features"])  # CPU: tiny model, MPS overhead not worth it
    loss_fn = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    best_acc, best_state, best_epoch, bad = -1.0, None, 0, 0
    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss, tr_correct, n = 0.0, 0, 0
        for xb, yb in train_dl:
            opt.zero_grad()
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            opt.step()
            tr_loss += loss.item() * len(yb)
            tr_correct += (logits.argmax(1) == yb).sum().item()
            n += len(yb)
        val_loss, val_acc = evaluate(model, val_dl, loss_fn)
        if verbose:
            print(f"epoch {epoch:2d}  train loss {tr_loss/n:.4f} acc {tr_correct/n:.4f}  "
                  f"val loss {val_loss:.4f} acc {val_acc:.4f}")
        if val_acc > best_acc:
            best_acc, best_state, best_epoch, bad = val_acc, copy.deepcopy(model.state_dict()), epoch, 0
        else:
            bad += 1
            if bad >= patience:
                if verbose:
                    print(f"early stopping at epoch {epoch}")
                break

    model.load_state_dict(best_state)
    test_loss, test_acc = evaluate(model, test_dl, loss_fn)
    return model, info, test_acc, test_loss, best_acc, best_epoch


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pca", type=int, default=None, help="number of PCA components (default: none)")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    model, info, test_acc, test_loss, best_acc, best_epoch = train(
        args.pca, args.seed, args.epochs, args.batch, args.lr, args.patience)
    print(model)
    print("params:", sum(p.numel() for p in model.parameters()))
    if args.pca:
        evr = info["explained_variance_ratio"]
        print(f"PCA: {args.pca} components keep {evr.sum():.1%} of the variance")
    print(f"\nbest val acc {best_acc:.4f} at epoch {best_epoch}")
    tag = f"pca{args.pca}" if args.pca else "full561"
    print(f"Test accuracy (float32 PyTorch MLP, {tag}): {test_acc:.4f}  (loss {test_loss:.4f})")

    suffix = f"_pca{args.pca}" if args.pca else ""
    out = ROOT / f"har_mlp_torch{suffix}.pt"
    torch.save(model.state_dict(), out)
    print("saved", out)
    if args.pca:
        proj = ROOT / f"har_pca{args.pca}_proj.npz"
        np.savez(proj, W=info["proj_W"], b=info["proj_b"], mean=info["mean"], std=info["std"],
                 components=info["pca_components"], scale=info["pca_scale"],
                 explained_variance_ratio=info["explained_variance_ratio"])
        print("saved", proj, "  (x_pca = W @ x_raw + b)")


if __name__ == "__main__":
    main()
