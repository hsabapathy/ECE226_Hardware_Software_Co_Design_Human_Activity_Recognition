"""Test accuracy vs number of PCA inputs, averaged over several seeds.

Run:  python pca_sweep.py [--ks 0 64 32 16 8] [--seeds 5]     (0 = no PCA, all 561)
"""
import argparse

import numpy as np

from train_mlp_torch import train


def first_layer_mults(k):
    return k * 64


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ks", type=int, nargs="+", default=[0, 64, 48, 32, 24, 16, 8])
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--no-whiten", action="store_true")
    args = p.parse_args()

    print(f"{'inputs':>7} {'var kept':>9} {'1st-layer mults':>16} {'params':>7} "
          f"{'test acc mean ± std':>21} {'min':>7} {'max':>7}")
    for k in args.ks:
        accs, evr, params = [], None, None
        for s in range(args.seeds):
            model, info, acc, *_ = train(pca=k or None, seed=s, verbose=False, whiten=not args.no_whiten)
            accs.append(acc)
            params = sum(p.numel() for p in model.parameters())
            evr = info.get("explained_variance_ratio")
        accs = np.array(accs) * 100
        n_in = k or 561
        kept = f"{evr.sum():.1%}" if evr is not None else "100%"
        print(f"{n_in:>7} {kept:>9} {first_layer_mults(n_in):>16,} {params:>7,} "
              f"{accs.mean():>13.2f} ± {accs.std():.2f} {accs.min():>7.2f} {accs.max():>7.2f}",
              flush=True)


if __name__ == "__main__":
    main()
