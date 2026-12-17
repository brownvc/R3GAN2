# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

"""Checks of prepare_data.py on tiny synthetic sources. Run: python tests/test_prepare_data.py

CPU only, a few seconds. A real check is building cifar10 and comparing it with the paper's (prepare_data.py --verify).
"""

import io
import os
import pickle
import sys
import tarfile
import tempfile
import zipfile

import numpy as np
import PIL.Image
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import prepare_data
from training.dataset import MMapLatentDataset


class MeanImageVAE:
    """Stands in for the VAE: a latent's 'mean' is the image averaged over 4x4 blocks, so a flip shows as a mirror."""

    def encode_pixels(self, x):
        mean = torch.nn.functional.avg_pool2d(x.float(), 4)[:, :1]
        return torch.cat([mean, torch.full_like(mean, 0.5)], 1)


def test_imagenet_pipeline():
    rng = np.random.RandomState(0)
    with tempfile.TemporaryDirectory() as folder:
        source = os.path.join(folder, 'train')
        for synset in ('n02', 'n01'):  # labels follow the sorted folder names, whatever the creation order
            os.makedirs(os.path.join(source, synset))
            for i, (w, h) in enumerate(((40, 30), (30, 50), (64, 64))):
                image = PIL.Image.fromarray(rng.randint(0, 256, (h, w, 3), np.uint8))
                image.save(os.path.join(source, synset, f'{synset}_{i}.JPEG'), quality=95)
        recipe = dict(prepare_data.PAPER['imagenet256'], resolution=16)
        pixels, latents, stats = (os.path.join(folder, n) for n in ('pixels.zip', 'latents.zip', 'stats.npz'))

        prepare_data.convert(recipe, source, pixels)
        names, labels = prepare_data.zip_members(pixels, '.png')
        assert names[0] == '00000/img00000000.png' and [labels[n] for n in names] == [0, 0, 0, 1, 1, 1]
        with zipfile.ZipFile(pixels) as archive:
            assert all(PIL.Image.open(io.BytesIO(archive.read(n))).size == (16, 16) for n in names)

        prepare_data.encode(pixels, latents, MeanImageVAE())
        latent_names, latent_labels = prepare_data.zip_members(latents, '.npy')
        assert len(latent_names) == 12 and latent_names[5] == '00000/img-mean-std-00000005.npy'
        with zipfile.ZipFile(latents) as archive:
            arrays = [np.load(io.BytesIO(archive.read(n))) for n in latent_names]
        for i in range(6):  # image i at 2i, its flip at 2i+1, same label
            assert np.array_equal(arrays[2 * i][0], arrays[2 * i + 1][0][:, ::-1])
            assert latent_labels[latent_names[2 * i]] == latent_labels[latent_names[2 * i + 1]] == labels[names[i]]

        prepare_data.latent_stats(latents, stats)
        means = np.stack([a[0] for a in arrays]).astype(np.float64)
        with np.load(stats) as result:
            assert np.isclose(result['mean'][0], means.mean())
            assert np.isclose(result['std'][0], np.sqrt(np.square(means).mean() + 0.25 - means.mean() ** 2))

        mmap = os.path.join(folder, 'mmap')
        prepare_data.to_mmap(latents, __import__('pathlib').Path(mmap))
        dataset = MMapLatentDataset(mmap)  # what train.py reads
        assert len(dataset) == 12 and np.array_equal(dataset._load_raw_image(5), arrays[5])
        assert list(dataset._load_raw_labels()) == [latent_labels[n] for n in latent_names]
        dataset.close()  # release the memory map, or Windows cannot delete the folder
        del dataset
        __import__('gc').collect()


def test_cifar_reading():
    rng = np.random.RandomState(1)
    with tempfile.TemporaryDirectory() as folder:
        tarball, batches = os.path.join(folder, 'cifar.tar.gz'), []
        with tarfile.open(tarball, 'w:gz') as tar:
            for b in range(1, 6):
                batch = dict(data=rng.randint(0, 256, (2, 3072), np.uint8), labels=[b, b + 1])
                bits = pickle.dumps(batch)
                info = tarfile.TarInfo(f'cifar-10-batches-py/data_batch_{b}')
                info.size = len(bits)
                tar.addfile(info, io.BytesIO(bits))
                batches.append(batch)
        entries = prepare_data.source_images(prepare_data.PAPER['cifar10'], tarball)
        assert [label for _, label, _ in entries] == [label for b in batches for label in b['labels']]
        assert np.array_equal(entries[3][2](), batches[1]['data'][1].reshape(3, 32, 32).transpose(1, 2, 0))


def test_encode_in_strict_fp32():
    # TF32 (PyTorch's default for convolutions) makes the latents depend on the GPU model.
    seen = []

    class RecordingVAE(MeanImageVAE):
        def encode_pixels(self, x):
            seen.append((torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32))
            return super().encode_pixels(x)
    torch.backends.cudnn.allow_tf32 = True
    with tempfile.TemporaryDirectory() as folder:
        pixels = os.path.join(folder, 'pixels.zip')
        with zipfile.ZipFile(pixels, 'w') as archive:
            bits = io.BytesIO()
            PIL.Image.new('RGB', (8, 8)).save(bits, 'PNG')
            archive.writestr('00000/img00000000.png', bits.getvalue())
        prepare_data.encode(pixels, os.path.join(folder, 'latents.zip'), RecordingVAE())
    assert seen == [(False, False)]


if __name__ == '__main__':
    for name, test in list(globals().items()):
        if name.startswith('test_'):
            test()
            print('ok', name)
