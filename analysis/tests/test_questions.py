# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

import io
import json
import zipfile

import numpy as np
import pytest
import torch

from analysis import classifier, memorization, robustness


def toy_features(n_per_class=40, seed=0):
    """Two classes: heads point along their class's embedding; 'stage2' features are two separated clusters."""
    rng = np.random.default_rng(seed)
    labels = np.repeat([0, 1], n_per_class)
    embeddings = np.eye(2, 4, dtype=np.float32)
    head = (embeddings[labels] * 3 + 0.1 * rng.normal(size=(len(labels), 4))).astype(np.float16)
    stage2 = (np.eye(2, 6)[labels] * 5 + rng.normal(size=(len(labels), 6))).astype(np.float16)
    return dict(ids=np.arange(len(labels)), labels=labels, head=head, stage2=stage2, embeddings=embeddings)


def test_highest_score_and_probe_on_separable_classes():
    val, train = toy_features(seed=1), toy_features(seed=2)
    assert classifier.highest_score_accuracy(val) == 1.0
    assert classifier.probe_accuracy(train, val, 'stage2') == 1.0


def test_discriminator_auroc_refuses_without_passed_check(tmp_path):
    with pytest.raises(SystemExit, match='encoding_check.json'):
        memorization.discriminator_auroc(tmp_path, tmp_path / 'encoding_check.json')
    (tmp_path / 'encoding_check.json').write_text(json.dumps(dict(ratio=0.3, passed=False)))
    with pytest.raises(SystemExit, match='encoding_check.json'):
        memorization.discriminator_auroc(tmp_path, tmp_path / 'encoding_check.json')


def test_nearest_summary_statistics():
    sims = np.array([[0.2, 0.1], [0.6, 0.5], [0.95, 0.9], [0.4, 0.3]], np.float32)
    summary = memorization.nearest_summary(sims)
    assert summary == dict(max=pytest.approx(0.95), median=pytest.approx(0.5), above_0_5=0.5, above_0_9=0.25)


def test_stored_latents_reads_mmap_and_zip(tmp_path):
    latents = np.random.default_rng(0).normal(size=(6, 64, 2, 2)).astype(np.float32)
    mmap = tmp_path / 'mmap'
    mmap.mkdir()
    latents.tofile(mmap / 'images.dat')
    (mmap / 'metadata.json').write_text(json.dumps(dict(format='r3gan2_latent_mmap_v1', images='images.dat',
                                                        dtype='float32', shape=list(latents.shape))))
    archive = tmp_path / 'latents.zip'
    with zipfile.ZipFile(archive, 'w') as z:
        for i, latent in enumerate(latents):
            buffer = io.BytesIO()
            np.save(buffer, latent)
            z.writestr(f'{i:08d}'[:5] + f'/img-mean-std-{i:08d}.npy', buffer.getvalue())
    rows = np.array([4, 0, 2])
    assert np.array_equal(memorization.stored_latents(mmap, rows), latents[rows])
    assert np.array_equal(memorization.stored_latents(archive, rows), latents[rows])


def test_check_encoding_encodes_in_strict_fp32(monkeypatch):
    # TF32 alone moved the ratio from 0.0018 to 0.0055 on an RTX 3090, past the tolerance.
    seen = []

    def encode(encoder, pixels):
        seen.append((torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32))
        return torch.zeros(len(pixels), 64, 2, 2)
    monkeypatch.setattr(memorization.images, 'training_subset_ids', lambda path: np.arange(2))
    monkeypatch.setattr(memorization.images, 'training_by_id', lambda path, ids, batch: iter(
        [memorization.images.Batch(ids, np.zeros((len(ids), 4, 4, 3), np.uint8), None)]))
    monkeypatch.setattr(memorization.features, 'make_encoder', lambda device: None)
    monkeypatch.setattr(memorization.features, 'encode', encode)
    monkeypatch.setattr(memorization, 'stored_latents', lambda path, rows: np.ones((len(rows), 64, 2, 2), np.float32))
    torch.backends.cudnn.allow_tf32 = True
    memorization.check_encoding('train.zip', 'latents', 'cpu')
    assert seen == [(False, False)]
    assert torch.backends.cudnn.allow_tf32  # restored afterwards


def test_pgd_stays_in_budget():
    weights = torch.linspace(-1, 1, 3 * 8 * 8).reshape(1, 3, 8, 8)
    score = lambda x, labels: (x * weights).flatten(1).sum(1)  # a linear score of the pixels
    images = torch.rand(10, 3, 8, 8) * 255
    images[0] = 0  # at the lower bound of the pixel range
    labels = torch.zeros(10, dtype=torch.long)
    for direction in (-1, +1):
        attacked = robustness.pgd(score, images, labels, 2.0, direction, torch.Generator().manual_seed(0))
        assert (attacked - images).abs().max() <= 2.0 + 1e-4
        assert attacked.min() >= 0 and attacked.max() <= 255
        assert (direction * (score(attacked, labels) - score(images, labels)) > 0).all()


def test_attack_draws_come_from_the_given_rng():
    score = lambda x, labels: x.flatten(1).sum(1)
    images = torch.rand(10, 3, 8, 8) * 255
    labels = torch.zeros(10, dtype=torch.long)
    first = robustness.pgd(score, images, labels, 2.0, -1, torch.Generator().manual_seed(0))
    torch.manual_seed(123)  # the global generator must not matter
    again = robustness.pgd(score, images, labels, 2.0, -1, torch.Generator().manual_seed(0))
    assert torch.equal(first, again)
    noisy = robustness.random_sign(images, 2.0, torch.Generator().manual_seed(0))
    assert torch.equal(noisy, robustness.random_sign(images, 2.0, torch.Generator().manual_seed(0)))


def test_models_run_in_the_order_s_m_l():
    # One random number generator serves every model in turn, so the order fixes the results.
    models = robustness.parse_models(['L=l.pkl,ld.pkl', 'S=s.pkl,sd.pkl', 'M=m.pkl,md.pkl'])
    assert list(models) == ['S', 'M', 'L'] and models['L'] == ['l.pkl', 'ld.pkl']
    with pytest.raises(ValueError, match='S, M, L'):
        robustness.parse_models(['XL=x.pkl,xd.pkl'])
