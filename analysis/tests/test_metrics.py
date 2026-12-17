# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

import numpy as np
import torch

from analysis import metrics


def clusters(n=200, seed=0):
    rng = np.random.default_rng(seed)
    x = np.concatenate([rng.normal(size=(n, 8)) + 6 * np.eye(8)[c] for c in range(3)]).astype(np.float32)
    return x, np.repeat(np.arange(3), n)


def test_auroc_separated_and_random():
    assert metrics.auroc(np.array([2.0, 3.0]), np.array([0.0, 1.0])) == 1.0
    rng = np.random.default_rng(0)
    assert abs(metrics.auroc(rng.normal(size=10000), rng.normal(size=10000)) - 0.5) < 0.02


def test_linear_probe_separable():
    (x, y), (q, qy) = clusters(), clusters(seed=1)
    assert metrics.linear_probe(x, y, q, qy) > 0.95


def test_top1_accuracy_example():
    scores = np.array([[0.1, 0.9, 0.0, 0.0], [0.5, 0.2, 0.3, 0.0], [0.0, 0.1, 0.2, 0.7]])
    assert metrics.top1_accuracy(scores, np.array([1, 2, 0])) == 1 / 3


def test_nearest_equals_brute_force():
    generator = torch.Generator().manual_seed(0)
    index = torch.nn.functional.normalize(torch.randn(50, 16, generator=generator), dim=1).half()
    queries = torch.nn.functional.normalize(torch.randn(20, 16, generator=generator), dim=1).half()
    sims, rows = metrics.nearest(index, queries, k=5, chunk=7)
    expected_sims, expected_rows = (queries.float() @ index.float().T).topk(5, dim=1)
    assert sims.shape == (20, 5) and sims.dtype == np.float32 and rows.dtype == np.int64
    assert np.array_equal(rows, expected_rows.numpy())
    assert np.allclose(sims, expected_sims.numpy(), atol=1e-2)
