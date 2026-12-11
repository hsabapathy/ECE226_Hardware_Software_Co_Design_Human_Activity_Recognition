"""PyTorch MLP on UCI HAR 561 features: 561 -> 64 -> 32 -> 6.

Setup: Adam, batch 64, 10% val, best weights
"""
import argparse
import copy
from pathlib import Path
s
import torch
from torch import nn

from har_torch import get_dataloaders


def build_model() -> nn.Sequential:
    # No softmax layer
    return nn.Sequential(
        nn.Linear(561, 64), nn.ReLU(),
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


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    train_dl, val_dl, test_dl, _ = get_dataloaders(batch_size=args.batch, seed=args.seed)

    model = build_model()  #CPU
    print(model)
    print("params:", sum(p.numel() for p in model.parameters()))
    loss_fn = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    best_acc, best_state, best_epoch, bad = -1.0, None, 0, 0
    for epoch in range(1, args.epochs + 1):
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
        print(f"epoch {epoch:2d}  train loss {tr_loss/n:.4f} acc {tr_correct/n:.4f}  "
              f"val loss {val_loss:.4f} acc {val_acc:.4f}")
        if val_acc > best_acc:
            best_acc, best_state, best_epoch, bad = val_acc, copy.deepcopy(model.state_dict()), epoch, 0
        else:
            bad += 1
            if bad >= args.patience:
                print(f"early stopping at epoch {epoch}")
                break

    model.load_state_dict(best_state)
    test_loss, test_acc = evaluate(model, test_dl, loss_fn)
    print(f"\nbest val acc {best_acc:.4f} at epoch {best_epoch}")
    print(f"Test accuracy (float32 PyTorch MLP): {test_acc:.4f}  (loss {test_loss:.4f})")

    out = Path(__file__).resolve().parent / "har_mlp_torch.pt"
    torch.save(model.state_dict(), out)
    print("saved", out)


if __name__ == "__main__":
    main()
