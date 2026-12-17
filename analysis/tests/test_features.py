# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

import pickle

import numpy as np
import pytest
import torch

from analysis import features
from analysis.images import Batch

TOY = dict(WidthPerStage=[64, 64, 64], BlocksPerStage=[['FFN']] * 3, ClassEmbeddingDimension=64, NumberOfClasses=10,
           InputChannels=32)


def toy_d():
    torch.manual_seed(0)
    D = features._build_discriminator(**TOY)
    D.EmbeddingLayer.Weight.Weight.data.normal_()  # the model's init gives every class one embedding
    return D


class StubEncoder:
    """encode_pixels gives raw latents (mean | std) of zeros and ones; scale 1, bias 0."""
    scale, bias = np.ones(32, np.float32), np.zeros(32, np.float32)

    def encode_pixels(self, x):
        n = len(x)
        return torch.cat([torch.zeros(n, 32, 32, 32), torch.ones(n, 32, 32, 32)], 1)


def batch(n, offset=0):
    ids = np.arange(offset, offset + n)
    return Batch(ids, np.full((n, 256, 256, 3), 7, np.uint8), ids % 10, ids + 100)


def test_head_scores_match_forward():
    D = toy_d()
    x, y = torch.randn(4, 32, 32, 32), torch.tensor([0, 3, 3, 9])
    with torch.no_grad():
        scores = features.class_scores(features.d_features(D, x)['head'], features.class_embeddings(D))
        reference = D(x, torch.nn.functional.one_hot(y, 10).float())
    assert scores.shape == (4, 10)
    assert scores.std(1).min() > 1e-3, 'every class scoring the same would hide a class-index error'
    assert torch.allclose(scores[torch.arange(4), y], reference, atol=1e-5)


def test_d_features_shapes_and_deterministic():
    D, x = toy_d(), torch.randn(3, 32, 32, 32)
    with torch.no_grad():
        a, b = features.d_features(D, x), features.d_features(D, x)
    assert sorted(a) == ['head', 'stage1', 'stage2', 'stage3']
    assert all(a[k].shape == (3, 64) and torch.equal(a[k], b[k]) for k in a)


def test_random_d_embeddings_distinct():
    E = features.class_embeddings(features._random_discriminator()).detach()
    assert E.shape == (1000, 512)
    assert (torch.cdist(E, E) + torch.eye(1000) * 9).min() > 1e-3


def test_random_d_reproducible():
    a, b = features._random_discriminator(), features._random_discriminator()
    assert all(torch.equal(p, q) for p, q in zip(a.state_dict().values(), b.state_dict().values()))


def test_load_d_from_pickled_wrapper(tmp_path):
    import training.networks
    torch.manual_seed(0)
    kw = {k: v for k, v in TOY.items() if k not in ('NumberOfClasses', 'InputChannels')}
    wrapper = training.networks.Discriminator(c_dim=10, img_resolution=32, img_channels=32, FFNWidthRatio=2,
                                              ChannelsPerConvolutionGroup=32, **kw)
    path = tmp_path / 'D.pkl'
    path.write_bytes(pickle.dumps({'D': wrapper}))
    D = features.load_discriminator(path)
    assert type(D).__name__ == 'Discriminator' and type(D).__module__ == 'R3GAN2.Networks'
    assert not D.training and not any(p.requires_grad for p in D.parameters())


def test_posterior_sample_independent_of_batch():
    raw = torch.randn(3, 64, 32, 32)
    a = features.posterior_sample(raw, np.array([3, 5, 7]), StubEncoder())
    b = features.posterior_sample(raw[1:], np.array([5, 7]), StubEncoder())
    assert a.shape == (3, 32, 32, 32) and torch.equal(a[1:], b)
    assert not torch.equal(a[0], features.posterior_sample(raw[:1], np.array([4]), StubEncoder())[0])


def test_posterior_sample_uses_scale_and_bias():
    encoder = StubEncoder()
    encoder.scale, encoder.bias = np.full(32, 2, np.float32), np.full(32, 1, np.float32)
    raw = torch.cat([torch.ones(1, 32, 4, 4), torch.zeros(1, 32, 4, 4)], 1)  # std 0: the sample is the mean
    assert torch.allclose(features.posterior_sample(raw, np.array([0]), encoder), torch.full((1, 32, 4, 4), 3.0))


def test_latent_pool_shape():
    out = features.flux_latents().run(torch.randn(2, 32, 32, 32), batch(2))
    assert out['feat'].shape == (2, 512)


def pixel_mean(name='pixel_mean', fail_after=None):
    calls = []

    def run(x, b):
        calls.append(len(x))
        if fail_after is not None and len(calls) > fail_after:
            raise RuntimeError('interrupted')
        return {'feat': x.float().mean(dim=(1, 2))}
    return features.Extractor(name, 'pixels', run, {'embeddings': np.eye(3, dtype=np.float32)}), calls


def test_cached_features_atomic_and_skips_complete(tmp_path):
    failing, _ = pixel_mean(fail_after=1)
    with pytest.raises(RuntimeError, match='interrupted'):
        features.extract([batch(2), batch(2, 2)], [failing], tmp_path, device='cpu')
    assert not any(tmp_path.iterdir())
    working, calls = pixel_mean()
    features.extract([batch(2), batch(2, 2)], [working], tmp_path, device='cpu')
    assert calls == [2, 2] and np.array_equal(features.load_features(tmp_path, 'pixel_mean')['ids'], np.arange(4))
    never, _ = pixel_mean(fail_after=0)
    features.extract([batch(2)], [never], tmp_path, device='cpu')  # complete: not run again


def test_cached_features_refused_for_another_model(tmp_path):
    # A discriminator's file stores its class embeddings, so a file made by another discriminator is recognized.
    run = lambda x, b: {'feat': torch.zeros(len(x), 2)}
    features.extract([batch(2)], [features.Extractor('d-s', 'pixels', run, {'embeddings': np.eye(3)})], tmp_path,
                     device='cpu')
    features.extract([batch(2)], [features.Extractor('d-s', 'pixels', run, {'embeddings': np.eye(3)})], tmp_path,
                     device='cpu')  # the same model: reused
    with pytest.raises(ValueError, match='d-s.npz'):
        features.extract([batch(2)], [features.Extractor('d-s', 'pixels', run, {'embeddings': 2 * np.eye(3)})],
                         tmp_path, device='cpu')


def test_extract_fewer_images_than_batch(tmp_path):
    pixels, _ = pixel_mean()
    features.extract([batch(3)], [pixels, features.flux_latents()], tmp_path, encoder=StubEncoder(), device='cpu')
    stored = features.load_features(tmp_path, 'pixel_mean')
    assert np.array_equal(stored['ids'], [0, 1, 2]) and np.array_equal(stored['labels'], [0, 1, 2])
    assert stored['feat'].shape == (3, 3) and stored['feat'].dtype == np.float16
    assert stored['embeddings'].shape == (3, 3) and stored['embeddings'].dtype == np.float32
    assert features.load_features(tmp_path, 'latents')['feat'].shape == (3, 512)


def test_make_encoder_explains_gated_vae(monkeypatch):
    import training.encoders

    def refuse(*args, **kwargs):
        raise OSError('gated')
    monkeypatch.setattr(training.encoders, 'load_flux2_vae', refuse)
    with pytest.raises(RuntimeError, match='black-forest-labs/FLUX.2-dev.*licence'):
        features.make_encoder(device='cpu')


def test_extract_keeps_features_in_their_stored_type(tmp_path):
    import tracemalloc
    wide = features.Extractor('wide', 'pixels', lambda x, b: {'feat': torch.ones(len(x), 8192)})
    batches = [Batch(np.arange(i * 256, (i + 1) * 256), np.zeros((256, 1, 1, 3), np.uint8)) for i in range(8)]
    tracemalloc.start()
    features.extract(batches, [wide], tmp_path, device='cpu')
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    # Measured: 96 MB when each batch is kept as float32 and cast at the end, 80 MB when cast per batch.
    assert peak < 88 * 2 ** 20, f'{peak / 2 ** 20:.0f} MB: features held as float32 until the end'
