# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

"""Where the analyses' images come from: ImageNet validation images, training images, and a model's samples.

Every source yields `Batch`es of 256x256 RGB images with an id per image. Ids are what results are keyed by:
  validation images  id = validation number - 1 (ILSVRC2012_val_00000001.JPEG is id 0)
  training images    id = position in the sorted list of image names in img256.zip
  samples            id = position in the generated set
`seeds` are the seeds of each image's FLUX.2 posterior noise (features.py); sources whose images are never encoded
have none.
"""

import contextlib
import io
import json
import tarfile
import zipfile
from pathlib import Path
from types import SimpleNamespace
from typing import Iterator, NamedTuple

import numpy as np
import torch
from PIL import Image

import evaluate_checkpoint
from evaluate_checkpoint import file_hash as file_sha256
from prepare_data import center_crop_imagenet

TRAINING_SEED_OFFSET = 10 ** 7  # keeps the posterior noise of training images apart from that of validation images
SAMPLE_SEED = 100  # the first of the paper's evaluation seeds (paper_results.json); seed 0 chose each model's EMA


class Batch(NamedTuple):
    ids: np.ndarray            # int64 [N]
    images: np.ndarray         # uint8 [N, 256, 256, 3]
    labels: np.ndarray = None  # int64 [N] class indices, or None
    seeds: np.ndarray = None   # int64 [N] posterior-noise seeds, or None


def crop_adm(image):
    """The 256x256 centre crop ADM and EDM2 make of ImageNet (the crop of img256.zip)."""
    return np.ascontiguousarray(center_crop_imagenet(256, np.asarray(image.convert('RGB'))))


# ---------------------------------------------------------------------------------------------------- validation

def read_devkit(devkit_path):
    """Each validation image's class index (by id), from ILSVRC2012_devkit_t12.tar.gz. Class index = rank of the
    class's WNID among the sorted WNIDs, the class order of img256.zip."""
    import scipy.io
    with tarfile.open(devkit_path) as t:
        truth = t.extractfile('ILSVRC2012_devkit_t12/data/ILSVRC2012_validation_ground_truth.txt').read().split()
        meta = scipy.io.loadmat(io.BytesIO(t.extractfile('ILSVRC2012_devkit_t12/data/meta.mat').read()), squeeze_me=True)
    wnid = {int(s['ILSVRC2012_ID']): str(s['WNID']) for s in np.atleast_1d(meta['synsets']) if int(s['ILSVRC2012_ID']) <= 1000}
    rank = {w: i for i, w in enumerate(sorted(wnid.values()))}
    return np.array([rank[wnid[int(g)]] for g in truth], dtype=np.int64)


def _val_members(tar):
    """{id: tar member} of the validation JPEGs."""
    return {int(m.name.rsplit('_', 1)[1].split('.')[0]) - 1: m for m in tar.getmembers() if m.name.endswith('.JPEG')}


def imagenet_val(tar_path, devkit_path, n=50000, batch=128) -> Iterator[Batch]:
    """The first n validation images (ids 0 to n-1), in id order, cropped as img256.zip was."""
    labels = read_devkit(devkit_path)
    with tarfile.open(tar_path) as t:
        members = _val_members(t)
        ids = np.array(sorted(k for k in members if k < n), dtype=np.int64)
        for start in range(0, len(ids), batch):
            part = ids[start:start + batch]
            crops = np.stack([crop_adm(Image.open(t.extractfile(members[k]))) for k in part])
            yield Batch(part, crops, labels[part], part.copy())


def imagenet_val_images(tar_path, ids):
    """The cropped validation images with these ids, in the order given."""
    with tarfile.open(tar_path) as t:
        members = _val_members(t)
        return [crop_adm(Image.open(t.extractfile(members[int(k)]))) for k in ids]


# ---------------------------------------------------------------------------------------------------- training

def training_names(zip_path):
    with zipfile.ZipFile(zip_path) as z:
        return sorted(name for name in z.namelist() if name.endswith('.png'))


def training_labels(zip_path):
    """Class index of each training image, by id. dataset.json must list the images in sorted-name order, so that its
    positions and the ids are the same numbers."""
    with zipfile.ZipFile(zip_path) as z:
        rows = json.loads(z.read('dataset.json'))['labels']
    if [name for name, _ in rows] != training_names(zip_path):
        raise ValueError(f'{zip_path}: dataset.json does not list the images in sorted-name order.')
    return np.array([label for _, label in rows], dtype=np.int64)


def training_subset_ids(zip_path, per_class=100, seed=0):
    """per_class training images of every class, drawn at random (seeded); their ids, sorted."""
    labels = training_labels(zip_path)
    rng = np.random.default_rng(seed)
    return np.sort(np.concatenate([rng.choice(np.flatnonzero(labels == c), per_class, replace=False)
                                   for c in range(int(labels.max()) + 1)]))


def training_by_id(zip_path, ids, batch=128) -> Iterator[Batch]:
    """The training images with these ids, in the order given."""
    labels, names = training_labels(zip_path), training_names(zip_path)
    with zipfile.ZipFile(zip_path) as z:
        for start in range(0, len(ids), batch):
            part = np.asarray(ids[start:start + batch], dtype=np.int64)
            pixels = np.stack([np.asarray(Image.open(io.BytesIO(z.read(names[i]))).convert('RGB')) for i in part])
            yield Batch(part, pixels, labels[part], part + TRAINING_SEED_OFFSET)


def training_subset(zip_path, n=None, per_class=100, seed=0, batch=128) -> Iterator[Batch]:
    """The training subset (training_subset_ids), in id order; the first n if given."""
    return training_by_id(zip_path, training_subset_ids(zip_path, per_class, seed)[:n], batch)


class _TrainingImages(torch.utils.data.Dataset):
    def __init__(self, zip_path, names):
        self.zip_path, self.names, self.zip = zip_path, names, None

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        if self.zip is None:  # one handle per worker process
            self.zip = zipfile.ZipFile(self.zip_path)
        return i, torch.from_numpy(np.asarray(Image.open(io.BytesIO(self.zip.read(self.names[i]))).convert('RGB')).copy())


def training_images(zip_path, batch=256, workers=16) -> Iterator[Batch]:
    """Every training image, in id order, read by parallel workers."""
    labels = training_labels(zip_path)
    loader = torch.utils.data.DataLoader(_TrainingImages(zip_path, training_names(zip_path)), batch_size=batch,
                                         num_workers=workers)
    for ids, pixels in loader:
        ids = ids.numpy().copy()  # a view would hold the worker's shared-memory file open for as long as ids is kept
        yield Batch(ids, pixels.numpy(), labels[ids])


# ---------------------------------------------------------------------------------------------------- samples

@contextlib.contextmanager
def strict_precision():
    """evaluate_checkpoint.configure_precision() (strict FP32, deterministic cuDNN) for the duration, as the paper's
    samples were generated; the previous settings return afterwards, since the feature extractors run without it."""
    flags = [(torch.backends.cudnn, 'benchmark'), (torch.backends.cudnn, 'deterministic'), (torch.backends.cudnn, 'allow_tf32'),
             (torch.backends.cuda.matmul, 'allow_tf32'),
             (torch.backends.cuda.matmul, 'allow_fp16_reduced_precision_reduction'),
             (torch.backends.cuda.matmul, 'allow_bf16_reduced_precision_reduction'),
             (torch.backends.cuda.matmul, 'allow_fp16_accumulation')]
    saved = [(obj, name, getattr(obj, name)) for obj, name in flags if hasattr(obj, name)]
    try:
        evaluate_checkpoint.configure_precision()
        yield
    finally:
        for obj, name, value in saved:
            setattr(obj, name, value)


def generated_samples(checkpoint, n, seed, out_dir, device='cuda'):
    """n samples of a checkpoint, generated as the paper's evaluation does (every class equally often, the plain
    PyTorch model with CPU noise), saved to out_dir/samples.npy and labels.npy. A complete earlier run of the same
    checkpoint, n and seed is reused; one of another is refused."""
    device = torch.device(device)
    if device.type == 'cuda' and device.index is None:  # evaluate_checkpoint.seeded forks the RNG of one indexed GPU
        device = torch.device('cuda', torch.cuda.current_device())
    out = Path(out_dir)
    record = out / 'samples.json'
    info = dict(checkpoint=str(checkpoint), checkpoint_sha256=file_sha256(checkpoint), n=n, seed=seed, labels='balanced')
    earlier = json.loads(record.read_text()) if record.is_file() else {}
    if earlier.get('status') == 'complete':
        if any(earlier.get(key) != info[key] for key in ('checkpoint_sha256', 'n', 'seed', 'labels')):
            raise ValueError(f'{record}: these samples are of another checkpoint, n or seed. Delete {out} to generate '
                             'new ones.')
        return
    out.mkdir(parents=True, exist_ok=True)
    record.write_text(json.dumps(dict(info, status='running'), indent=1))
    args = SimpleNamespace(checkpoint=str(checkpoint), kernels=False, ema_std=None, network_key='auto', batch_gen=128,
                           labels='balanced', data=None)
    with strict_precision():
        generator = evaluate_checkpoint.Generator(args, device)
        pixels = np.lib.format.open_memmap(out / 'samples.npy', 'w+', np.uint8, (n, 256, 256, 3))
        for block in range((n + 127) // 128):
            pixels[block * 128:(block + 1) * 128] = np.stack([np.asarray(im) for im in generator.block(seed, block, n)])
        pixels.flush()
        del pixels
    # The labels Generator.block drew under labels='balanced' (evaluate_checkpoint.py), recomputed to store them.
    np.save(out / 'labels.npy', evaluate_checkpoint.stratified_labels(np.arange(1000), 1000, n, seed, 'fid-label-balanced'))
    record.write_text(json.dumps(dict(info, status='complete'), indent=1))


def samples(out_dir, batch=128) -> Iterator[Batch]:
    """The samples generated_samples saved, in id order."""
    pixels, labels = np.load(Path(out_dir) / 'samples.npy', mmap_mode='r'), np.load(Path(out_dir) / 'labels.npy')
    for start in range(0, len(pixels), batch):
        ids = np.arange(start, min(start + batch, len(pixels)))
        yield Batch(ids, np.array(pixels[start:start + batch]), labels[ids])  # a copy: no view keeps the file mapped
