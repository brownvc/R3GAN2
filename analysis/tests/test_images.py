# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

import io
import json
import tarfile
import zipfile

import numpy as np
import pytest
import scipy.io
import torch
from PIL import Image

import prepare_data
from analysis import images


def png_bytes(color, size=(300, 260)):
    buffer = io.BytesIO()
    Image.new('RGB', size, color).save(buffer, 'PNG')
    return buffer.getvalue()


def make_zip(path, labels, names=None):
    """A StyleGAN-layout zip: one PNG per label, dataset.json listing (name, label) in `names` order."""
    names = names or [f'00000/img{i:08d}.png' for i in range(len(labels))]
    with zipfile.ZipFile(path, 'w') as z:
        for i, name in enumerate(sorted(names)):
            z.writestr(name, png_bytes((i % 256, 0, 0)))
        z.writestr('dataset.json', json.dumps({'labels': [[n, int(l)] for n, l in zip(names, labels)]}))
    return path


def test_crop_adm_equals_prepare_data():
    rng = np.random.default_rng(0)
    for image in (Image.fromarray(rng.integers(0, 256, (389, 517, 3), dtype=np.uint8)),
                  Image.fromarray(rng.integers(0, 256, (1200, 300, 4), dtype=np.uint8), 'CMYK')):
        expected = prepare_data.center_crop_imagenet(256, np.asarray(image.convert('RGB')))
        crop = images.crop_adm(image)
        assert crop.shape == (256, 256, 3) and crop.flags['C_CONTIGUOUS']
        assert np.array_equal(crop, expected)


def test_training_subset_draw(tmp_path):
    labels = np.repeat(np.arange(3), 7)
    path = make_zip(tmp_path / 'train.zip', labels)
    rng = np.random.default_rng(0)
    expected = np.sort(np.concatenate([rng.choice(np.flatnonzero(labels == c), 2, replace=False) for c in range(3)]))
    batches = list(images.training_subset(path, per_class=2, batch=4))
    ids = np.concatenate([b.ids for b in batches])
    assert np.array_equal(ids, expected)
    assert np.array_equal(np.concatenate([b.labels for b in batches]), labels[expected])
    assert np.array_equal(np.concatenate([b.seeds for b in batches]), expected + 10 ** 7)
    assert np.array_equal(np.concatenate([b.ids for b in images.training_subset(path, n=3, per_class=2)]), expected[:3])


def test_training_images_ids_own_their_memory(tmp_path):
    # extract() keeps every batch's ids; a view on a loader tensor would keep that worker's shared-memory file open,
    # and 1.28M images in batches of 256 exceed the usual 1024 open files.
    path = make_zip(tmp_path / 'train.zip', [0, 1, 2, 0, 1])
    batches = list(images.training_images(path, batch=2, workers=0))
    assert np.array_equal(np.concatenate([b.ids for b in batches]), np.arange(5))
    assert all(b.ids.flags.owndata for b in batches)


def test_training_labels_require_sorted_order(tmp_path):
    names = ['00000/img00000001.png', '00000/img00000000.png']
    path = make_zip(tmp_path / 'train.zip', [0, 1], names)
    with pytest.raises(ValueError, match='sorted'):
        images.training_labels(path)


def make_val(tmp_path, gt_ids, member_order):
    """A val tar (JPEG members in `member_order`) and a devkit with three classes: ILSVRC2012 IDs 1, 2, 3 have WNIDs
    n03, n01, n02, so the sorted-WNID ranks of IDs 1, 2, 3 are 2, 0, 1."""
    devkit = tmp_path / 'devkit.tar.gz'
    meta = io.BytesIO()
    synsets = np.array([(1, 'n03'), (2, 'n01'), (3, 'n02')], dtype=[('ILSVRC2012_ID', 'O'), ('WNID', 'O')])
    scipy.io.savemat(meta, {'synsets': synsets})
    with tarfile.open(devkit, 'w:gz') as t:
        for name, data in (('ILSVRC2012_devkit_t12/data/ILSVRC2012_validation_ground_truth.txt',
                            '\n'.join(map(str, gt_ids)).encode()), ('ILSVRC2012_devkit_t12/data/meta.mat', meta.getvalue())):
            info = tarfile.TarInfo(name); info.size = len(data); t.addfile(info, io.BytesIO(data))
    val = tmp_path / 'val.tar'
    with tarfile.open(val, 'w') as t:
        for k in member_order:
            buffer = io.BytesIO(); Image.new('RGB', (300 + k, 280), (40 * k, 0, 0)).save(buffer, 'JPEG')
            info = tarfile.TarInfo(f'ILSVRC2012_val_{k + 1:08d}.JPEG'); info.size = buffer.tell()
            buffer.seek(0); t.addfile(info, buffer)
    return val, devkit


def test_imagenet_val_ids_labels_independent_of_member_order(tmp_path):
    val, devkit = make_val(tmp_path, gt_ids=[1, 2, 3, 1], member_order=[3, 2, 1, 0])
    batches = list(images.imagenet_val(val, devkit, n=3, batch=2))
    assert np.array_equal(np.concatenate([b.ids for b in batches]), [0, 1, 2])
    assert np.array_equal(np.concatenate([b.labels for b in batches]), [2, 0, 1])
    assert np.array_equal(np.concatenate([b.seeds for b in batches]), [0, 1, 2])
    with tarfile.open(val) as t:
        first = images.crop_adm(Image.open(t.extractfile('ILSVRC2012_val_00000001.JPEG')))
    assert np.array_equal(batches[0].images[0], first)


def test_strict_precision_restores_flags():
    before = (torch.backends.cudnn.benchmark, torch.backends.cudnn.allow_tf32)
    torch.backends.cudnn.benchmark, torch.backends.cudnn.allow_tf32 = True, True
    try:
        with images.strict_precision():
            assert not torch.backends.cudnn.benchmark and not torch.backends.cudnn.allow_tf32
        assert torch.backends.cudnn.benchmark and torch.backends.cudnn.allow_tf32
    finally:
        torch.backends.cudnn.benchmark, torch.backends.cudnn.allow_tf32 = before


class StubGenerator:
    """Stands in for evaluate_checkpoint.Generator: block b of `total` images, each filled with its index."""
    calls = 0

    def __init__(self, args, device):
        self.info = dict(checkpoint=args.checkpoint)

    def block(self, seed, block, total):
        StubGenerator.calls += 1
        count = min(128, total - block * 128)
        return [Image.fromarray(np.full((256, 256, 3), (block * 128 + i) % 256, np.uint8)) for i in range(count)]


def test_generated_samples_reuses_complete_output(tmp_path, monkeypatch):
    monkeypatch.setattr(images.evaluate_checkpoint, 'Generator', StubGenerator)
    monkeypatch.setattr(images, 'file_sha256', lambda path: 'stub')
    StubGenerator.calls = 0
    out = tmp_path / 'samples'
    images.generated_samples('G.pkl', 130, 100, out, device='cpu')
    assert StubGenerator.calls == 2
    batches = list(images.samples(out, batch=64))
    assert np.array_equal(np.concatenate([b.ids for b in batches]), np.arange(130))
    assert batches[-1].images[-1, 0, 0, 0] == 129
    assert np.array_equal(np.concatenate([b.labels for b in batches]),
                          images.evaluate_checkpoint.stratified_labels(np.arange(1000), 1000, 130, 100, 'fid-label-balanced'))
    images.generated_samples('G.pkl', 130, 100, out, device='cpu')
    assert StubGenerator.calls == 2  # complete: reused
    status = json.loads((out / 'samples.json').read_text())
    status['status'] = 'running'
    (out / 'samples.json').write_text(json.dumps(status))
    images.generated_samples('G.pkl', 130, 100, out, device='cpu')
    assert StubGenerator.calls == 4  # interrupted: generated again


def test_generated_samples_refuses_samples_made_differently(tmp_path, monkeypatch):
    monkeypatch.setattr(images.evaluate_checkpoint, 'Generator', StubGenerator)
    monkeypatch.setattr(images, 'file_sha256', lambda path: 'stub')
    out = tmp_path / 'samples'
    images.generated_samples('G.pkl', 4, 100, out, device='cpu')
    with pytest.raises(ValueError, match='samples.json'):
        images.generated_samples('G.pkl', 8, 100, out, device='cpu')  # another n
    monkeypatch.setattr(images, 'file_sha256', lambda path: 'another checkpoint')
    with pytest.raises(ValueError, match='samples.json'):
        images.generated_samples('G.pkl', 4, 100, out, device='cpu')


def test_generated_samples_gives_the_generator_an_indexed_device(tmp_path, monkeypatch):
    seen = []

    class Recorder(StubGenerator):
        def __init__(self, args, device):
            seen.append(device)
            super().__init__(args, device)
    monkeypatch.setattr(images.evaluate_checkpoint, 'Generator', Recorder)
    monkeypatch.setattr(images, 'file_sha256', lambda path: 'stub')
    monkeypatch.setattr(torch.cuda, 'current_device', lambda: 0)
    images.generated_samples('G.pkl', 2, 100, tmp_path / 'samples', device='cuda')
    assert seen == [torch.device('cuda', 0)]  # evaluate_checkpoint.seeded needs the index
