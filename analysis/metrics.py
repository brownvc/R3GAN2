# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

"""The measurements the analyses report: AUROC, top-1 accuracy, a linear probe, and nearest-neighbour search."""

import numpy as np
import torch
from scipy.stats import rankdata

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


def auroc(positives, negatives):
    """Probability that a positive scores above a negative, ties counting half (Mann-Whitney). 0.5: no separation."""
    ranks = rankdata(np.concatenate([positives, negatives]))
    n1, n0 = len(positives), len(negatives)
    return float((ranks[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def top1_accuracy(scores, labels):
    """Fraction of rows whose highest score is at their label (ties go to the lower index)."""
    return float(np.mean(np.argmax(np.asarray(scores), axis=1) == np.asarray(labels)))


def _fit_logistic_regression(x, y, num_classes, l2, iters=100):
    W = torch.zeros(x.shape[1], num_classes, device=DEVICE, requires_grad=True)
    b = torch.zeros(num_classes, device=DEVICE, requires_grad=True)
    optimizer = torch.optim.LBFGS([W, b], max_iter=iters, history_size=20, line_search_fn='strong_wolfe')

    def closure():
        optimizer.zero_grad()
        loss = torch.nn.functional.cross_entropy(x @ W + b, y) + l2 * (W * W).sum()
        loss.backward()
        return loss
    optimizer.step(closure)
    return W.detach(), b.detach()


def linear_probe(train_x, train_y, test_x, test_y, l2_grid=(1e-6, 1e-5, 1e-4, 1e-3, 1e-2), val_fraction=0.1, seed=0):
    """Top-1 test accuracy of multinomial logistic regression on standardized features. The L2 weight is the one that
    does best on a held-out tenth of the training set; the model is then refit on all of it."""
    x = torch.as_tensor(np.asarray(train_x), dtype=torch.float32, device=DEVICE)
    mean, std = x.mean(0), x.std(0).clamp_min(1e-6)
    x = (x - mean) / std
    q = (torch.as_tensor(np.asarray(test_x), dtype=torch.float32, device=DEVICE) - mean) / std
    y = torch.as_tensor(np.asarray(train_y), device=DEVICE).long()
    num_classes = int(max(int(y.max()), int(np.max(test_y)))) + 1
    order = torch.as_tensor(np.random.default_rng(seed).permutation(len(x)), device=DEVICE)
    held_out, fit = order[:int(len(x) * val_fraction)], order[int(len(x) * val_fraction):]
    accuracy = {}
    for l2 in l2_grid:
        W, b = _fit_logistic_regression(x[fit], y[fit], num_classes, l2)
        accuracy[l2] = ((x[held_out] @ W + b).argmax(1) == y[held_out]).float().mean().item()
    W, b = _fit_logistic_regression(x, y, num_classes, max(l2_grid, key=lambda l: accuracy[l]))
    return top1_accuracy((q @ W + b).cpu().numpy(), test_y)


@torch.no_grad()
def nearest(index, queries, k=5, chunk=1024):
    """The k most similar rows of `index` to each query, by the dot product of float16 features: their cosine
    similarity, since the rows must already be L2-normalized (the sscd and dinov3 features are). Float16, not
    evaluate_checkpoint.nearest_neighbors' float64: the paper's numbers were computed this way, and 1,024 queries
    against 1.28M training images fit a GPU in float16."""
    sims, rows = [], []
    for start in range(0, len(queries), chunk):
        values, indices = (queries[start:start + chunk] @ index.T).topk(k, dim=1)
        sims.append(values.float().cpu())
        rows.append(indices.cpu())
    return torch.cat(sims).numpy(), torch.cat(rows).numpy()
