"""Fit only a three-outcome linear VGH head on precomputed training pairs.

The input contract is documented in docs/method.md. Never load evaluation
outcomes from results/ as training data. This CLI writes a new file exclusively.
"""

import argparse
import math
from pathlib import Path

import numpy as np


def prepare(v, g, h):
    """Fit scales only on the training rows. Each block has a different scale."""
    v, g, h = (np.asarray(a, dtype=np.float64) for a in (v, g, h))
    n = len(v)
    if not n or v.shape != (n, 2048) or g.shape != (n, 6) or h.shape != (n, 3):
        raise ValueError("Expected aligned V[n,2048], G[n,6], H[n,3]")
    if not np.allclose(np.linalg.norm(v, axis=1), 1, atol=1e-8, rtol=0):
        raise ValueError("Expected unit-normalized V")
    if not np.isfinite(g).all() or not np.isfinite(h[:, [0, 2]]).all():
        raise ValueError("Invalid scalar features")
    missing = h[:, 0] == 0
    if (
        np.any(h[:, [0, 2]] < 0)
        or not np.isnan(h[missing, 1]).all()
        or np.any(h[missing, 2] != 0)
        or not np.isfinite(h[~missing, 1]).all()
    ):
        raise ValueError("With no independent history use [0, NaN, 0]")

    center = v.mean(axis=0)
    radius = float(np.sqrt(np.mean(np.sum((v - center) ** 2, axis=1))))
    if np.all(v == v[0]):
        radius = 0.0
    blocks = [(v - center) / radius if radius > 0 else np.zeros_like(v)]
    params = {"V_mean": center, "V_scale": np.asarray(radius)}
    for name, a in (("G", g), ("H", h)):
        mu = np.zeros(a.shape[1])
        sd = np.zeros_like(mu)
        out = np.zeros_like(a)
        for j in range(a.shape[1]):
            keep = np.isfinite(a[:, j])
            vals = a[keep, j]
            if not len(vals):
                continue
            mu[j] = vals.mean()
            if vals.max() == vals.min():
                continue
            sd[j] = vals.std(ddof=0)
            out[keep, j] = np.clip((vals - mu[j]) / sd[j], -3, 3)
        blocks.append(out / math.sqrt(a.shape[1]))
        params[name + "_mean"] = mu
        params[name + "_scale"] = sd
    return np.concatenate(blocks, axis=1), params


def targets(scene, y0, y1):
    """Equal total weight per scene. Failure/success refers to the official endpoints."""
    scene, y0, y1 = map(np.asarray, (scene, y0, y1))
    if scene.ndim != 1 or not scene.size or y0.shape != scene.shape or y1.shape != scene.shape:
        raise ValueError("Expected one scene, Y0 and Y1 per strict training pair")
    if not np.isin(y0, [0, 1]).all() or not np.isin(y1, [0, 1]).all():
        raise ValueError("Both arms must have observed binary outcomes")
    _, inv, counts = np.unique(scene, return_inverse=True, return_counts=True)
    weights = scene.size / (len(counts) * counts[inv])
    classes = y1.astype(np.int64) - y0.astype(np.int64) + 1
    return classes, weights


def fit(x, classes, weights):
    import torch
    from torch.nn.functional import cross_entropy

    torch.manual_seed(100)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    if x.shape[0] != len(classes):
        raise ValueError("Input features and labels do not align")
    z = torch.from_numpy(x)
    labels = torch.from_numpy(classes)
    w = torch.from_numpy(weights)
    theta = torch.zeros((x.shape[1] + 1, 3), dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS(
        [theta],
        lr=1.0,
        line_search_fn="strong_wolfe",
        history_size=50,
        max_iter=150,
        max_eval=350,
        tolerance_grad=1e-9,
        tolerance_change=1e-12,
    )

    def closure():
        optimizer.zero_grad(set_to_none=True)
        logits = z @ theta[:-1] + theta[-1]
        losses = cross_entropy(logits, labels, reduction="none")
        # The intercept in the last row is regularized as well.
        objective = w @ losses + 0.5 * theta.square().sum()
        objective.backward()
        return objective

    start = float(optimizer.step(closure).detach())
    final = float(closure().detach())
    if not math.isfinite(final) or final > start or not torch.isfinite(theta).all():
        raise RuntimeError("Invalid optimization result")
    return theta.detach().numpy().copy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pairs", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists() or args.output.suffix != ".npz":
        parser.error("Use a new .npz path. The deployed head is read-only.")
    with np.load(args.pairs, allow_pickle=False) as data:
        x, params = prepare(data["V"], data["G"], data["H"])
        classes, weights = targets(data["scene"], data["y0"], data["y1"])
    theta = fit(x, classes, weights)
    with args.output.open("xb") as out:
        np.savez(out, theta=theta, **params)


if __name__ == "__main__":
    main()
