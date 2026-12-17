#!/usr/bin/env python3
# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT AND LicenseRef-NVIDIA-StyleGAN3
# MIT, except the code marked below.
#
# The metric implementations copy code, as their comments say, from (full notices in THIRD_PARTY_NOTICES.md):
#   guided-diffusion  Copyright (c) 2021 OpenAI                  MIT    adm_*; re-implemented in PyTorch (the
#                                                                       method, not its code): squared_distances,
#                                                                       manifold_radii, manifold_coverage
#   clean-fid         Copyright (c) 2021 Gaurav Parmar           MIT    img_preprocess_clip, CLIP_fx, cleanfid_*
#   dgm-eval          Copyright (c) 2023 Layer 6 AI              MIT    dgm_*
#   prdc              Copyright (c) 2020-present NAVER Corp.     MIT    dgm_compute_* (through dgm-eval)
# The stylegan_* functions are adapted from NVIDIA's StyleGAN3 and remain under its NVIDIA Source Code
# License (LICENSE-NVIDIA-StyleGAN3.txt): non-commercial use only. Its notice:
#
# Copyright (c) 2021, NVIDIA CORPORATION & AFFILIATES.  All rights reserved.
#
# NVIDIA CORPORATION and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION is strictly prohibited.

"""Evaluate an image generator with twenty-two standard metrics, each ported from its reference code.

Metrics (select with --metrics; default: all)

  inception_fid            StyleGAN3 fid50k_full. Inception pool_3 (NVIDIA port of the 2015 TF
                           graph), 50k generated vs every image of --fid-real, float64 sums,
                           population covariance.
  inception_kid            StyleGAN3 kid50k_full on the same features: 100 subsets of 1000, vs a
                           seeded random min(N, 1M) of --fid-real (StyleGAN takes the first 1M).
  adm_fid                  ADM's evaluator FID (guided-diffusion @ 22e0df8): the same Inception
                           features vs the published full-training-set mu/sigma of an ADM batch
                           (--adm-fid-real, default --pr-real, e.g. VIRTUAL_imagenet256_labeled.npz),
                           the reference most ImageNet papers report against.
  sfid                    ADM spatial FID (guided-diffusion evaluator). TF mixed_6/conv:0,
                           first 7 channels (pytorch-fid port), vs the npz's full-dataset
                           mu_s/sigma_s when --sfid-real is an ADM batch, else every image.
  dino_fid, dino_kid       Stein et al. 2023, dgm-eval @ 74c79f7. DINOv2 ViT-L/14 CLS, full
                           image resized to 224; 50k reference images drawn with seed 13579, as
                           dgm-eval does (--dino-num-real 0: every image);
                           KD = mean over 100 subsets of 1000.
  dino_precision, _recall, dgm-eval's prdc (clovaai generative-evaluation-prdc, Naeem et al. 2020)
  dino_density, _coverage  on the same DINOv2 features: k=5, 10k real vs 10k generated drawn
                           from dgm-eval's RNG stream.
  clip_fid, clip_kid       clean-fid @ e88c4d6, mode="clean", clip_vit_b_32; every image of
                           --clip-real. clean-fid has no CLIP-KID: its kernel_distance on its
                           CLIP features (float32, subsets seeded).
  clip_precision, _recall, dgm-eval's prdc on the clean-fid CLIP features, as for DINOv2.
  clip_density, _coverage
  precision, recall        ADM (guided-diffusion @ 22e0df8). Inception pool_3, k=3; reference =
                           --pr-real (e.g. VIRTUAL_imagenet256_labeled.npz, 10k images).
  inception_density,       dgm-eval's prdc on the ADM precision/recall features and reference.
  inception_coverage
  vgg16_precision,         StyleGAN3 pr50k3_full (Kynkaanniemi et al. 2019). VGG16 fc2, k=3; a
  vgg16_recall             seeded random min(N, 200k) of --vgg16-real (StyleGAN takes the first
                           200k, which on a class-sorted ImageNet ZIP covers ~16% of classes).

Every --*-real defaults to --data. The upstream functions are copied verbatim in the
"Metric implementations" section so they can be diffed against their sources.

Reference sets in the R3GAN2 paper (--download DIR fetches the published ones; then --protocol NAME
--refs DIR sets the flags below)

  imagenet256              --data: the 1,281,167 training images;
                           --pr-real VIRTUAL_imagenet256_labeled.npz (ADM's 10k batch);
                           --dino-real imagenet256.zip/imagenet256/train (Stein et al.: 100/class).
  ffhq256                  --data: all 70k images; --dino-real ffhq256.zip; --pr-num-real 10000.
  cifar10                  --data: the 50k training images; --pr-num-real 10000.

  The paper's FID is adm_fid on ImageNet (against ADM's batch statistics, as most ImageNet papers
  report it) and inception_fid on FFHQ and CIFAR-10 (against every training image). Class labels
  are the default --labels balanced: 50 per class on ImageNet, 5,000 per class on CIFAR-10.

  The released models' EMA lengths were chosen on seeds counting up from 0, so evaluate them on
  fresh seeds, e.g. --seed 100.

Generated images (exactly one source)

  --checkpoint PKL         R3GAN2 checkpoint, sampled in-loop: --num-runs seeds x --num-gen
                           images, reported as mean +/- sample std. A class-conditional model gets
                           every class equally often, in random order (--labels balanced: 50 per
                           class for 50k ImageNet images); --labels picks another rule. A Hugging
                           Face URL works too (https://huggingface.co/<owner>/<repo>/resolve/main/<file>.pkl).
  --samples PATH           ZIP/folder/npz of generated images, one run. More than --num-gen
                           images: dgm-eval's sorted random draw (seed 13579) picks them.

Other modes

  --reference-cache DIR    Reuse reference features across invocations. Each entry records the code and
                           hardware that computed it, and results.json reports that record.
  --nearest-neighbors N    Grid of the first N generated images of run 1, each followed by its 3
                           nearest images of --data by DINOv2 cosine similarity (every image of
                           --data is encoded once, then cached).
  --gpus N                 Spread generation and feature extraction over N GPUs (one worker each);
                           results do not depend on N. Metrics are computed on GPU 0.
  --download DIR           Fetch the published reference sets and model weights, then exit.
  --summarize RESULTS      Rewrite summary.txt from a finished results.json, then exit.

Dependencies: torch, torchvision, scipy, scikit-learn (prdc), pytorch-fid (sfid), OpenAI CLIP
(pip install git+https://github.com/openai/CLIP.git) for clip_*. The ImageNet checkpoints also need
diffusers and access to the gated FLUX.2-dev VAE: accept its licence at
https://huggingface.co/black-forest-labs/FLUX.2-dev, then log in with `hf auth login` (or set HF_TOKEN).
"""

import argparse
import contextlib
from dataclasses import dataclass, field
import gc
import hashlib
import importlib
import importlib.metadata
import importlib.util
import io
import json
import math
import os
from pathlib import Path
import pickle
import queue
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
import zipfile

import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn.functional as F


# =====================================================================================================================
# Constants
# =====================================================================================================================

STYLEGAN3_METRICS = 'https://api.ngc.nvidia.com/v2/models/nvidia/research/stylegan3/versions/1/files/metrics/'
INCEPTION_URL = STYLEGAN3_METRICS + 'inception-2015-12-05.pkl'
VGG16_URL = STYLEGAN3_METRICS + 'vgg16.pkl'
DETECTOR_SHA256 = {INCEPTION_URL: 'a31bd1d4522101109044ec28621a5fcb591ed6115e0d58104fc013fa01ef94f7',
                   VGG16_URL: '8e3c480ba820d87bdb8554dccbfb3e27e97d7f785162f9e29e2e27202c9f3c80'}
# The DINOv2 code, pinned to the commit the paper's numbers were computed with (dgm-eval loads the moving main branch).
# torch.hub caches it as <TORCH_HOME>/hub/facebookresearch_dinov2_<commit>; its check that the ref is the head of a
# branch or tag would reject a pinned commit once main moves on, so every load passes skip_validation=True.
DINOV2_HUB = 'facebookresearch/dinov2:7764ea0f912e53c92e82eb78a2a1631e92725fc8'

DGM_NSAMPLE, DGM_SEED = 50000, 13579                      # dgm_eval/__main__.py: --nsample, --seed
DGM_KD_SUBSETS, DGM_KD_SUBSET_SIZE = 100, 1000           # dgm_eval/metrics/mmd.py
DGM_PRDC_K, DGM_PRDC_REDUCED_N = 5, 10000                # dgm_eval/__main__.py: --nearest_k, --reduced_n
NN_K = 3                                                 # --nearest-neighbors: neighbours shown per sample
ADM_NHOOD_SIZE, ADM_ROW_BATCH, ADM_COL_BATCH = 3, 10000, 10000             # guided-diffusion ManifoldEstimator
STYLEGAN_MAX_REAL, STYLEGAN_NHOOD, STYLEGAN_ROW_BATCH, STYLEGAN_COL_BATCH = 200000, 3, 10000, 10000  # pr50k3_full
STYLEGAN_KID_MAX_REAL, STYLEGAN_KID_SUBSETS, STYLEGAN_KID_SUBSET_SIZE = 1000000, 100, 1000                # kid50k_full

# Published reference sets for --download: (filename, transport, source, flag, folder used, its image count).
# dgm-eval's imagenet256.zip holds Stein et al.'s reference, 100 training images per class (imagenet256/train),
# and the test set of their memorization metrics, 50 validation images per class (imagenet256/val). Their FD and
# the other DINOv2 metrics use the training images only.
REFERENCE_DOWNLOADS = {
    'imagenet256': [('imagenet256.zip', 'gdrive', '1kbAvWrXw_GCE4ulMlx5zlfVOG_v6iMM7', 'dino-real', 'imagenet256/train',
                     100000),
                    ('VIRTUAL_imagenet256_labeled.npz', 'https',
                     'https://openaipublic.blob.core.windows.net/diffusion/jul-2021/ref_batches/imagenet/256/'
                     'VIRTUAL_imagenet256_labeled.npz', 'pr-real', '', 10000)],
    'ffhq256': [('ffhq256.zip', 'gdrive', '1_XuEhhR77_DUXXKPX_LG4X1IKSrsn7Hs', 'dino-real', '', 70000)],
    'cifar10': [],  # nothing published: every reference is the training set
}
# The files the paper's numbers were computed with; --download refuses any other.
REFERENCE_SHA256 = {'imagenet256.zip': '787443f92ea9fe890eed9be4833605d05223e5663714326497bb3ace28e9ec9a',
                    'VIRTUAL_imagenet256_labeled.npz': 'b32732719497e42660a9affb4a966068cba0855ac449b82015e34ec376d20758',
                    'ffhq256.zip': '0b3f9048664060c80fd5b889533ad9c42c95a27dda33734fb41b12477259fac0'}
# The rest of each paper protocol (--protocol): ADM published no FFHQ or CIFAR-10 reference batch, so ADM
# precision/recall uses a seeded random 10k of the training images.
PROTOCOL_SETTINGS = {'imagenet256': {}, 'ffhq256': dict(pr_num_real=10000), 'cifar10': dict(pr_num_real=10000)}


# =====================================================================================================================
# Utilities
# =====================================================================================================================

def log(message):
    print(message, flush=True)


def atomic_json(path, value):
    """Write JSON so that a crash never leaves a truncated file behind."""
    path = Path(path)
    with tempfile.NamedTemporaryFile('w', encoding='utf-8', dir=path.parent, prefix=path.name + '.',
                                     suffix='.tmp', delete=False) as stream:
        try:
            json.dump(value, stream, indent=2, allow_nan=False)
            stream.write('\n')
        except BaseException:
            stream.close()
            os.unlink(stream.name)
            raise
    os.replace(stream.name, path)


def atomic_save(path, array):
    """Write via a unique temp file, so concurrent jobs storing the same cache entry cannot interleave."""
    path = Path(path)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + '.', suffix='.tmp')
    try:
        with os.fdopen(fd, 'wb') as stream:
            np.save(stream, array)
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(tmp)
        raise


def file_hash(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def array_hash(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def lf_bytes(path):
    """A source file's bytes with LF line endings, so a commit hashes the same on every platform."""
    return Path(path).read_bytes().replace(b'\r\n', b'\n')


def code_identity(repo):
    """The code behind a result: this script's hash; a hash of every .py file of the model code (relative path and bytes,
    in sorted order); and, in a git checkout, the commit and any uncommitted changes to tracked files."""
    repo = Path(repo)
    digest = hashlib.sha256()
    for path in sorted(p for p in repo.rglob('*.py') if '__pycache__' not in p.parts):
        digest.update(path.relative_to(repo).as_posix().encode() + b'\0' + lf_bytes(path) + b'\0')
    try:
        def git(*command):
            return subprocess.run(['git', '-C', str(repo), *command], capture_output=True, text=True, check=True).stdout
        commit, changes = git('rev-parse', 'HEAD').strip(), git('status', '--porcelain', '--untracked-files=no').split('\n')
    except (OSError, subprocess.CalledProcessError):
        commit, changes = None, []
    return dict(script=str(Path(__file__).resolve()), script_sha256=hashlib.sha256(lf_bytes(__file__)).hexdigest(), repo=str(repo),
                repo_python_sha256=digest.hexdigest(), git_commit=commit, git_uncommitted=[c for c in changes if c])


def installed_versions(*packages):
    """Versions of these packages, omitting any that are not installed."""
    versions = {}
    for package in packages:
        with contextlib.suppress(importlib.metadata.PackageNotFoundError):
            versions[package] = importlib.metadata.version(package)
    return versions


def environment(args):
    """The software and hardware a result, or a cached reference feature, was computed with."""
    return dict(versions=installed_versions('torch', 'torchvision', 'numpy', 'scipy', 'scikit-learn', 'Pillow',
                                            'diffusers', 'huggingface_hub', 'safetensors',
                                            'xformers'),  # xformers changes DINOv2's attention kernels
                hardware=dict(gpus=[torch.cuda.get_device_name(i) for i in range(args.gpus)], cuda=torch.version.cuda,
                              cudnn=torch.backends.cudnn.version()))


def seed_for(seed, stream, block=0):
    """Deterministic 63-bit seed for one named random stream (kept identical to earlier evaluators)."""
    payload = f'deterministic-global-blocks-v1|{int(seed)}|{stream}|{int(block)}'
    return int.from_bytes(hashlib.blake2b(payload.encode(), digest_size=8).digest(), 'little') & ((1 << 63) - 1)


@contextlib.contextmanager
def seeded(seed, device):
    """Seed Python, NumPy and torch (CPU + this GPU) inside the block; restore all states afterwards."""
    py_state, np_state = random.getstate(), np.random.get_state()
    try:
        with torch.random.fork_rng(devices=[device.index]):
            random.seed(seed)
            np.random.seed(seed & 0xffffffff)
            torch.random.default_generator.manual_seed(seed)
            with torch.cuda.device(device):
                torch.cuda.manual_seed(seed)
            yield
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)


@contextlib.contextmanager
def numpy_seeded(seed):
    """Seed NumPy's global RNG inside the block (for upstream code that draws from it)."""
    state = np.random.get_state()
    np.random.seed(seed & 0xffffffff)
    try:
        yield
    finally:
        np.random.set_state(state)


def configure_precision():
    """Strict FP32: no TF32 or reduced-precision reductions anywhere (as StyleGAN's calc_metrics.py); deterministic
    cuDNN, so that repeated runs choose the same convolution algorithms."""
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    if hasattr(torch.backends.cuda.matmul, 'allow_fp16_accumulation'):
        torch.backends.cuda.matmul.allow_fp16_accumulation = False


class Progress:
    """Log a running count at most every 30 seconds."""

    def __init__(self, label, total):
        self.label, self.total, self.count = label, total, 0
        self.started = self.reported = time.monotonic()

    def update(self, count):
        self.count += count
        if time.monotonic() - self.reported >= 30:
            log(f'  {self.label}: {self.count}/{self.total}; {time.monotonic() - self.started:.0f}s')
            self.reported = time.monotonic()


# =====================================================================================================================
# Image datasets
# =====================================================================================================================

def zip_folder(path):
    """For a folder inside a ZIP, named as a path through it (imagenet256.zip/imagenet256/train): the ZIP and the
    folder's member-name prefix. (None, '') for any other path."""
    path = Path(path)
    archive = next((parent for parent in path.parents if parent.is_file()), None)
    return (archive, path.relative_to(archive).as_posix() + '/') if archive else (None, '')


class RGBDataset:
    """RGB images from a folder, a ZIP, a folder inside a ZIP (see zip_folder) or an ADM .npz batch (arr_0), in sorted
    order, with optional labels."""

    def __init__(self, path, c_dim=0):
        self.path = Path(path).resolve()
        self.archive = self.batch = self.labels = None
        if self.path.suffix.lower() == '.npz':
            self.batch = np.load(self.path)['arr_0']
            if self.batch.ndim != 4 or self.batch.shape[3] != 3 or self.batch.dtype != np.uint8:
                raise ValueError(f'{self.path}: arr_0 must be uint8 NHWC RGB images.')
            files = self.names = [f'{i:06d}' for i in range(len(self.batch))]
        else:
            archive, prefix = (self.path, '') if self.path.is_file() else zip_folder(self.path)
            self.archive = zipfile.ZipFile(archive) if archive else None
            Image.init()
            files = (self.archive.namelist() if self.archive else
                     [p.relative_to(self.path).as_posix() for p in self.path.rglob('*') if p.is_file()])
            self.names = sorted(n for n in files if n.startswith(prefix) and Path(n).suffix.lower() in Image.EXTENSION)
        if not self.names:
            raise ValueError(f'No RGB images found in {self.path}.')
        self.c_dim = int(c_dim)
        if self.c_dim:
            self.labels = self._load_labels(files)

    def _load_labels(self, files):
        if 'dataset.json' not in files:
            raise ValueError('A conditional generator needs dataset.json labels in --data.')
        with self.open('dataset.json') as stream:
            raw = json.load(stream).get('labels')
        if raw is None:
            raise ValueError('dataset.json contains no labels for this conditional generator.')
        mapping = {k.replace('\\', '/'): v for k, v in raw}
        try:
            labels = np.asarray([mapping[n] for n in self.names])
        except KeyError as exc:
            raise ValueError(f'Missing conditioning label for image {exc.args[0]}') from exc
        if labels.ndim == 1 and np.issubdtype(labels.dtype, np.integer):
            if labels.min() < 0 or labels.max() >= self.c_dim:
                raise ValueError('Dataset class indices are outside the generator conditioning dimensions.')
            return labels.astype(np.int64)
        if labels.shape == (len(self), self.c_dim) and np.isfinite(labels).all():
            return labels.astype(np.float32)
        raise ValueError(f'Labels must be class indices or vectors with dimension {self.c_dim}.')

    def open(self, name):
        return self.archive.open(name) if self.archive else open(self.path / name, 'rb')

    def image(self, index):
        if self.batch is not None:
            return Image.fromarray(self.batch[index], 'RGB')
        with self.open(self.names[index]) as stream, Image.open(stream) as image:
            return image.convert('RGB').copy()

    def conditioning(self, indices):
        """One-hot (class indices) or raw label vectors for the given rows."""
        if not self.c_dim:
            return np.zeros((len(indices), 0), np.float32)
        values = self.labels[indices]
        if values.ndim == 1:
            onehot = np.zeros((len(indices), self.c_dim), np.float32)
            onehot[np.arange(len(indices)), values] = 1
            return onehot
        return values.copy()

    def identity(self):
        """Content fingerprint: file names with their sizes and CRCs (ZIP), mtimes (folder) or the npz hash."""
        if self.batch is not None:
            manifest = file_hash(self.path)
        else:
            digest = hashlib.sha256()
            for name in self.names:
                if self.archive:
                    info = self.archive.getinfo(name)
                    stamp = (info.file_size, info.CRC)
                else:
                    stat = (self.path / name).stat()
                    stamp = (stat.st_size, stat.st_mtime_ns)
                digest.update(json.dumps((name, stamp), separators=(',', ':')).encode())
            manifest = digest.hexdigest()
        labels = None if self.labels is None else hashlib.sha256(self.labels.tobytes()).hexdigest()
        return dict(path=str(self.path), count=len(self), image_manifest_sha256=manifest, conditioning_labels_sha256=labels)

    def __len__(self):
        return len(self.names)

    def close(self):
        if self.archive:
            self.archive.close()


# =====================================================================================================================
# R3GAN2 generator
# =====================================================================================================================

class CPUUnpickler(pickle.Unpickler):
    """Load network pickles onto the CPU."""

    def find_class(self, module, name):
        if module == 'torch.storage' and name == '_load_from_bytes':
            return lambda data: torch.load(io.BytesIO(data), map_location='cpu', weights_only=False)
        return super().find_class(module, name)


def select_generator(data, ema_std=None, network_key='auto'):
    """Pick the generator from a checkpoint; never silently choose raw G or an arbitrary EMA."""
    if not isinstance(data, dict):
        raise ValueError('Expected a PyTorch network pickle dictionary.')
    if network_key != 'auto':
        if ema_std is not None:
            raise ValueError('Use either --network-key or --ema-std, not both.')
        model, selection = data.get(network_key), dict(network_key=network_key, ema_std=None)
    elif 'emas' in data:
        stds = [float(s) for s in data.get('stds', [])]
        if not stds or len(stds) != len(data['emas']):
            raise ValueError('Checkpoint has inconsistent stds/emas.')
        if ema_std is None:
            if len(stds) != 1:
                raise ValueError('Select --ema-std from: ' + ', '.join(f'{s:.5f}' for s in stds))
            index = 0
        else:
            matches = [i for i, s in enumerate(stds) if math.isclose(s, ema_std, rel_tol=0, abs_tol=1e-8)]
            if len(matches) != 1:
                raise ValueError(f'EMA {ema_std} is missing/ambiguous; available: {stds}')
            index = matches[0]
        model = data.get('G')
        if not isinstance(model, torch.nn.Module):
            raise ValueError('Packed EMA checkpoint requires a G module as its architecture template.')
        state = data['emas'][index]
        model.load_state_dict(state.state_dict() if isinstance(state, torch.nn.Module) else state, strict=True)
        selection = dict(network_key='emas', ema_std=stds[index])
    else:
        if ema_std is not None:
            raise ValueError('--ema-std selects packed stds/emas; omit it for standalone ema/G_ema pickles.')
        key = next((k for k in ('ema', 'G_ema') if isinstance(data.get(k), torch.nn.Module)), None)
        if key is None:
            raise ValueError('No EMA module found. To evaluate unaveraged G, use --network-key G.')
        model, selection = data[key], dict(network_key=key, ema_std=None)
    if not isinstance(model, torch.nn.Module):
        raise ValueError(f'Checkpoint entry {selection["network_key"]} is not a torch.nn.Module.')
    if not all(hasattr(model, attr) for attr in ('z_dim', 'c_dim')):
        raise ValueError('Generator must expose z_dim and c_dim and accept G(z, c).')
    return model.eval().requires_grad_(False), selection


class RGBDecoder:
    """Pixel-space generators: [-1, 1] float -> uint8."""

    def decode(self, tensor):
        return (tensor.float() * 127.5 + 128).clamp(0, 255).to(torch.uint8)


def make_decoder(kwargs):
    """Instantiate the latent decoder named in the checkpoint's encoder_kwargs (RGB if none). It decodes in its own
    small batches (8 for the VAEs), so a whole --batch-gen block fits a 24 GB GPU and every GPU draws the same images."""
    kwargs = dict(kwargs or dict(class_name='builtin.StandardRGBEncoder'))
    name = kwargs.pop('class_name')
    if name == 'builtin.StandardRGBEncoder':
        return RGBDecoder()
    if 'Flux2VAEEncoder' in name and 'raw_mean' not in kwargs:  # older checkpoints (ImageNet M, L) name a stats file
        path = Path(kwargs.pop('latent_stats_path', 'imagenet_stats.npz'))
        with np.load(path if path.is_absolute() else Path(__file__).resolve().parent / path) as stats:
            kwargs['raw_mean'], kwargs['raw_std'] = stats['mean'], stats['std']
    module, attr = name.rsplit('.', 1)
    return getattr(importlib.import_module(module), attr)(**kwargs)


def stratified_labels(class_labels, c_dim, total, seed, stream='fid-label-stratified'):
    """`total` class labels whose per-class counts match the class proportions of `class_labels` (the training set) as
    closely as integers allow (largest remainder, ties to the lower class index), in a seeded random order. On ImageNet
    with 50,000 images: 50 or 51 for each of the 895 classes with 1,300 training images, 28 or 29 for the smallest
    (732). Uniform labels instead vary by about 7 images per class. With class_labels = arange(c_dim), every class gets
    the same count (--labels balanced: exactly 50 per class for ImageNet, as iMF, FACM, RAE, VAR and RAR sample)."""
    sizes = np.bincount(class_labels, minlength=c_dim)
    quota = total * sizes / sizes.sum()
    counts = np.floor(quota).astype(np.int64)
    counts[np.argsort(counts - quota, kind='stable')[:total - counts.sum()]] += 1
    order = np.random.RandomState(seed_for(seed, stream) & 0xffffffff)
    return order.permutation(np.repeat(np.arange(c_dim), counts))


def install_generator_kernels(G):
    """Install the CUDA kernels on G alone (as evaluate_run.py does); not with --reference."""
    from R3GAN2.kernels import api, install
    try:  # preflight builds the kernels for this GPU
        ffn, resamplers, heads = install._requirements(G, None)
        plan = install._plan((G,), dict(ffn))
        for obj, name, value in install._precision_settings():
            setattr(obj, name, value)
        api.preflight(install._device_of([install._unwrap(G)]), tuple(dict.fromkeys([spec for _, spec in ffn] + resamplers + heads)))
    except RuntimeError as error:  # an unsupported GPU or model, no CUTLASS or nvcc, a failed build
        raise RuntimeError(f'The CUDA kernels cannot run here ({error}). Add --reference to run the plain PyTorch '
                           'model instead (slower; the paper\'s protocol).') from error
    install._commit(plan)


# ---------------------------------------------------------------------------------------------------------------------
# MONKEY PATCHES for --reference. R3GAN2-didactic/ is kept exactly as its authors wrote it, as a readable reference.
# Evaluation needs three things it does not do, so this file changes its behaviour at run time, in this process only:
#   1. the generator's noise is drawn on the CPU, so every GPU model generates the same images (cpu_noise);
#   2. large batches are sampled in chunks, so FFHQ fits a 24 GB GPU (REFERENCE_SPLIT_BYTES, REFERENCE_CHUNK_BYTES);
#   3. the VAE loads with this repository's training/encoders.py, at its pinned revision (use_root_encoders).
# patch_reference_model replaces BiasedPointwiseConvolutionWithNoiseInjection.forward and FeedForwardNetwork.forward
# with copies of the didactic methods that differ only in 1 and 2. If those methods change in R3GAN2-didactic/, update
# the copies here. The CUDA-kernel path (the default) is not patched. evaluate_run.py --reference applies 2 and 3 but
# not 1: the training-time evaluator draws its noise on the GPU, as it always has.
# ---------------------------------------------------------------------------------------------------------------------

def use_model_code(kernels):
    """Load models with the chosen code (model_code): put it first on the import path, before any checkpoint is
    unpickled, since a checkpoint's classes load from whichever R3GAN2 and training packages come first. With
    --reference, also adapt R3GAN2-didactic for evaluation from here (patch_reference_model), leaving its files as
    their authors wrote them, and load the VAE with this repository's training/encoders.py (use_root_encoders)."""
    sys.path.insert(0, model_code(kernels))
    if not kernels:
        patch_reference_model()
        use_root_encoders()


def use_root_encoders():
    """Make `training.encoders` this repository's training/encoders.py, whichever training package is imported, so
    that both code trees decode with the FLUX.2 VAE at its pinned revision (VAE_REVISIONS)."""
    training = importlib.import_module('training')
    spec = importlib.util.spec_from_file_location('training.encoders', Path(__file__).resolve().parent / 'training' / 'encoders.py')
    module = importlib.util.module_from_spec(spec)
    sys.modules['training.encoders'] = training.encoders = module
    spec.loader.exec_module(module)


# With --reference, a batch whose hidden activations would exceed REFERENCE_SPLIT_BYTES is sampled (without autograd)
# in chunks of at most REFERENCE_CHUNK_BYTES. Only FFHQ 256x256 is split (12 GiB per hidden activation for a 128-image
# batch; ImageNet's largest is 1.5 GiB), in chunks small enough for a 24 GB GPU.
REFERENCE_SPLIT_BYTES = 2 ** 31
REFERENCE_CHUNK_BYTES = 2 ** 29


def cpu_noise(x):
    """The generator's per-pixel noise for x, drawn on the CPU. On the GPU its values would depend on the GPU model:
    PyTorch's CUDA generator gives each GPU thread its own random stream and launches as many threads as the GPU runs at
    once (calc_execution_policy in ATen/native/cuda/DistributionTemplates.h), so a tensor with more elements than that
    wraps around onto streams that differ between GPU models. For a block of 128 images the 256x256 noise (8.4M values)
    differs between an L40 (218,112 threads) and an A100 (221,184), and even the 32x32 noise (131,072 values) differs on
    an RTX A6000 (129,024). The CPU generator has no such dependence, and costs little next to the network itself."""
    return torch.randn([x.shape[0], 1, x.shape[2], x.shape[3]], device='cpu').to(x.device)


def device_noise(x):
    """The generator's per-pixel noise for x, drawn on x's device, as the didactic code draws it."""
    return torch.randn([x.shape[0], 1, x.shape[2], x.shape[3]], device=x.device)


def patch_reference_model(noise_on_cpu=True):
    """Adapt R3GAN2-didactic's model for evaluation without editing its files. The noise layer draws its noise with
    cpu_noise (device_noise if not noise_on_cpu), or takes it as an argument, and FeedForwardNetwork samples a large
    batch in chunks. A batch's noise is drawn in one call before it is split, so the images do not depend on the split.
    The two methods below are the didactic code's own, with only those changes."""
    NoiseLayer = importlib.import_module('R3GAN2.MagnitudePreservingLayers').BiasedPointwiseConvolutionWithNoiseInjection
    FFN = importlib.import_module('R3GAN2.Networks').FeedForwardNetwork
    draw_noise = cpu_noise if noise_on_cpu else device_noise

    def noise_forward(self, x, Gain=1, Noise=None):
        w = self.Weight()
        w = w / math.sqrt(w[0].numel())
        b = w[:, -1, :, :].view(-1)
        s = w[:, -2, :, :].view(-1)
        w = w[:, :-2, :, :] * Gain
        n = draw_noise(x) if Noise is None else Noise
        return F.conv2d(x, w, b) + n * s.view(1, -1, 1, 1)

    def ffn_evaluate(self, x, InputGain, ResidualGain, Noise):
        Gain = InputGain.view(1, -1, 1, 1)
        y = self.LinearLayer1(x, Gain=Gain) if Noise is None else self.LinearLayer1(x, Gain=Gain, Noise=Noise)
        y = self.LinearLayer2(self.NonLinearity(y))
        y = self.LinearLayer3(self.NonLinearity(y), Gain=ResidualGain.view(-1, 1, 1, 1))
        return x + y

    def ffn_forward(self, x, InputGain, ResidualGain):
        Noise = draw_noise(x) if isinstance(self.LinearLayer1, NoiseLayer) else None
        HiddenBytes = self.LinearLayer2.Weight.Weight.shape[0] * x[0, 0].numel() * x.element_size()
        if torch.is_grad_enabled() or x.shape[0] * HiddenBytes <= REFERENCE_SPLIT_BYTES:
            return ffn_evaluate(self, x, InputGain, ResidualGain, Noise)
        y = torch.empty_like(x)
        ChunkSize = max(1, REFERENCE_CHUNK_BYTES // HiddenBytes)
        for Start in range(0, x.shape[0], ChunkSize):
            Chunk = slice(Start, Start + ChunkSize)
            y[Chunk] = ffn_evaluate(self, x[Chunk], InputGain, ResidualGain, None if Noise is None else Noise[Chunk])
        return y

    NoiseLayer.forward, FFN.forward = noise_forward, ffn_forward


def run_generator(G, z, c):
    """G(z, c) for any batch size.

    Used with the kernels only (not --reference). Note: the kernels' 8x8 grouped convolution packs two images per tile, so it needs an even batch (see
    R3GAN2/kernels/contract.py, ffn_capability). An odd batch is run with a copy of its last row appended, and that
    extra output is dropped. Even batches run unchanged. Remove this once the kernels handle an odd tail."""
    if len(z) % 2 == 0:
        return G(z, c)
    return G(torch.cat([z, z[-1:]]), torch.cat([c, c[-1:]]))[:-1]


class Generator:
    """R3GAN2 checkpoint on one GPU, sampled in --batch-gen blocks with per-block seeded z, label and noise streams.

    By default the model runs as this repository's CUDA kernels: fast, but they draw the noise on the GPU and their
    numerics differ by GPU generation, so the images depend on the GPU model. With --reference it runs the PyTorch code
    in R3GAN2-didactic in strict FP32 (configure_precision), with its noise drawn on the CPU, so every GPU model
    generates the same images: the paper's protocol (reproduce.py always uses it). Results record which code ran
    (generator_code). z matches the training-time evaluator
    (evaluate_run.py) seed for seed; the labels do not (it draws them at training-set class frequencies), nor does the
    noise (it draws that on the GPU)."""

    def __init__(self, args, device):
        kernels = args.kernels
        use_model_code(kernels)
        with open(args.checkpoint, 'rb') as stream:
            data = CPUUnpickler(stream).load()
        model, selection = select_generator(data, args.ema_std, args.network_key)
        self.model, self.device, self.batch_gen, self.kernels = model.to(device), device, args.batch_gen, kernels
        if kernels:
            install_generator_kernels(self.model)
        self.decoder = make_decoder(data.get('encoder_kwargs'))
        # Load the decoder's VAE now rather than at the first generated block, so that a missing, gated or offline
        # download fails at startup, not after hours of reference extraction.
        if hasattr(self.decoder, 'init'):
            self.decoder.init(device)
        # --labels dataset: StyleGAN's rule, the label of a random training image (so at the training set's frequencies).
        # --labels stratified: each class exactly its share of the training set (stratified_labels).
        dataset_labels = args.labels in ('dataset', 'stratified') and self.model.c_dim
        self.labels = RGBDataset(args.data, self.model.c_dim) if dataset_labels else None
        if self.labels is not None and args.labels == 'stratified' and self.labels.labels.ndim != 1:
            raise ValueError('--labels stratified needs class-index labels in --data.')
        self.label_rule, self.stratified = args.labels, {}
        self.info = dict(kind='checkpoint', checkpoint=args.checkpoint, checkpoint_sha256=file_hash(args.checkpoint),
                         selection=selection, decoder=data.get('encoder_kwargs'),
                         z_dim=int(self.model.z_dim), c_dim=int(self.model.c_dim),
                         labels=(args.labels if self.model.c_dim else None),
                         generator_code='cuda-kernels' if kernels else 'pytorch-cpu-noise')

    @torch.no_grad()
    def block(self, seed, block, total):
        count = min(self.batch_gen, total - block * self.batch_gen)
        generator = torch.Generator(device='cpu').manual_seed(seed_for(seed, 'fid-z', block))
        z = torch.randn((count, self.model.z_dim), generator=generator).to(self.device)
        # Class labels: by default every class equally often (--labels balanced, the paper's protocol); --labels uniform
        # draws them independently at random (ADM, DiT, EDM2), and --labels dataset draws a random training image's label
        # (StyleGAN), which follows the training set's class frequencies.
        c_dim, rng = self.model.c_dim, np.random.RandomState(seed_for(seed, 'fid-label', block) & 0xffffffff)
        if c_dim and self.label_rule == 'balanced':
            if (seed, total) not in self.stratified:
                self.stratified[seed, total] = stratified_labels(np.arange(c_dim), c_dim, total, seed, 'fid-label-balanced')
            start = block * self.batch_gen
            c = torch.eye(c_dim)[torch.from_numpy(self.stratified[seed, total][start:start + count])]
        elif self.labels is not None and self.label_rule == 'stratified':
            if (seed, total) not in self.stratified:
                self.stratified[seed, total] = stratified_labels(self.labels.labels, c_dim, total, seed)
            start = block * self.batch_gen
            c = torch.eye(c_dim)[torch.from_numpy(self.stratified[seed, total][start:start + count])]
        elif self.labels is not None:
            c = torch.from_numpy(self.labels.conditioning(rng.randint(len(self.labels), size=count)))
        else:
            c = torch.eye(c_dim)[torch.from_numpy(rng.randint(max(c_dim, 1), size=count))] if c_dim else torch.zeros(count, 0)
        c = c.to(self.device)
        with seeded(seed_for(seed, 'fid-generator-noise', block), self.device):  # seeds the CPU generator the noise uses
            latent = run_generator(self.model, z, c) if self.kernels else self.model(z, c)
        with seeded(seed_for(seed, 'fid-decoder-noise', block), self.device):
            pixels = self.decoder.decode(latent)
        if pixels.ndim != 4 or pixels.dtype != torch.uint8 or len(pixels) != count:
            raise RuntimeError('Decoder must return an NCHW uint8 image batch with exactly the requested count.')
        if pixels.shape[1] == 1:
            pixels = pixels.repeat(1, 3, 1, 1)
        if pixels.shape[1] != 3:
            raise RuntimeError('Decoder must return RGB or grayscale pixels, not latent tensors.')
        return [Image.fromarray(x) for x in pixels.permute(0, 2, 3, 1).cpu().numpy()]


def select_samples(args):
    """Rows of --samples to score: all, or dgm-eval's sorted random draw when there are more than --num-gen."""
    dataset = RGBDataset(args.samples)
    pool = len(dataset)
    rows = dgm_subset(pool, args.num_gen, DGM_SEED)
    rule = 'all' if len(rows) == pool else f'dgm-eval sorted random {len(rows)} (np.random.seed({DGM_SEED}))'
    info = dict(kind='samples', **dataset.identity(), used=len(rows), selection=rule)
    dataset.close()
    return rows, info


# =====================================================================================================================
# Feature encoders
# =====================================================================================================================

ENCODERS = {  # name -> feature dimension, stored dtype, description
    'inception': (2048, 'float32', 'StyleGAN3 inception-2015-12-05.pkl (port of the TF graph), pool_3; uint8 in, '
                                   'resized inside the detector'),
    'inception_spatial': (7 * 17 * 17, 'float32', 'pytorch-fid InceptionV3 Mixed_6d.branch1x1 = TF mixed_6/conv:0, '
                                                  'channels [:7], NHWC flatten; 299 bilinear, 2x-1'),
    'dino': (1024, 'float32', f'torch.hub {DINOV2_HUB} dinov2_vitl14 x_norm_clstoken; dgm-eval transform: '
                              'Resize((224,224), bicubic), ImageNet mean/std'),
    'clip': (512, 'float16', 'OpenAI clip ViT-B/32 encode_image (fp16 on CUDA); clean-fid img_preprocess_clip: '
                             'Resize(224, bicubic), CenterCrop(224)'),
    'vgg16': (4096, 'float32', 'StyleGAN3 vgg16.pkl fc2; uint8 in, resized inside the detector'),
}


def detector_path(url, local_files_only=False):
    """StyleGAN3 detector pickle in the torch hub cache, downloaded on first use."""
    path = Path(torch.hub.get_dir()) / 'checkpoints' / url.rsplit('/', 1)[1]
    if not path.is_file():
        if local_files_only:
            raise FileNotFoundError(f'Detector weights not cached: {path} (run --download)')
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = Path(str(path) + '.download')
        torch.hub.download_url_to_file(url, str(tmp), hash_prefix=DETECTOR_SHA256.get(url))  # refuses another file
        os.replace(tmp, path)
    return path


def dgm_transform(image):
    """Verbatim dgm_eval/models/dinov2.py DINOv2Encoder.transform (clean_resize=False), PIL -> tensor."""
    import torchvision.transforms as transforms
    image = transforms.Compose([transforms.Resize((224, 224), transforms.InterpolationMode.BICUBIC),
                                transforms.ToTensor()])(image)
    return transforms.Normalize(np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225]))(image)


def img_preprocess_clip(img_np):
    """Verbatim cleanfid/clip_features.py."""
    import torchvision.transforms as transforms
    x = Image.fromarray(img_np.astype(np.uint8)).convert("RGB")
    T = transforms.Compose([
            transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.CenterCrop(224),
    ])
    return np.asarray(T(x)).clip(0, 255).astype(np.uint8)


class CLIP_fx():
    """Verbatim cleanfid/clip_features.py (OpenAI clip package; clip.load keeps the model fp16 on CUDA)."""
    def __init__(self, name="ViT-B/32", device="cuda"):
        import clip
        self.model, _ = clip.load(name, device=device)
        self.model.eval()
        self.name = "clip_"+name.lower().replace("-","_").replace("/","_")

    def __call__(self, img_t):
        import torchvision.transforms as transforms
        img_x = img_t/255.0
        T_norm = transforms.Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711))
        img_x = T_norm(img_x)
        assert torch.is_tensor(img_x)
        if len(img_x.shape)==3:
            img_x = img_x.unsqueeze(0)
        B,C,H,W = img_x.shape
        with torch.no_grad():
            z = self.model.encode_image(img_x)
        return z


class Encoders:
    """The feature networks, each fed exactly as its reference implementation feeds it."""

    def __init__(self, names, device, local_files_only=False):
        self.device, self.models = device, {}
        if 'inception' in names:
            self.models['inception'] = self._stylegan_detector(INCEPTION_URL, local_files_only)
        if 'vgg16' in names:
            self.models['vgg16'] = self._stylegan_detector(VGG16_URL, local_files_only)
        if 'inception_spatial' in names:
            self.models['inception_spatial'] = self._spatial_inception()
        if 'dino' in names:  # dgm_eval/models/dinov2.py DINOv2Encoder.setup
            model = torch.hub.load(DINOV2_HUB, 'dinov2_vitl14', trust_repo=True, skip_validation=True, verbose=False)
            self.models['dino'] = model.eval().requires_grad_(False).to(device)
        if 'clip' in names:
            self.models['clip'] = CLIP_fx("ViT-B/32", device=device)

    def _stylegan_detector(self, url, local_files_only):
        with open(detector_path(url, local_files_only), 'rb') as stream:
            return CPUUnpickler(stream).load().eval().requires_grad_(False).to(self.device)

    def _spatial_inception(self):
        """pytorch-fid InceptionV3 with a hook on Mixed_6d.branch1x1, the TF graph's mixed_6/conv."""
        from pytorch_fid.inception import InceptionV3
        model = InceptionV3([2], resize_input=True, normalize_input=True).eval().requires_grad_(False).to(self.device)
        mixed_6d, mixed_6e = model.blocks[2][6], model.blocks[2][7]  # block 2 = Mixed_5b..Mixed_6e
        if (type(mixed_6d).__name__ != 'FIDInceptionC' or mixed_6d.branch7x7_1.conv.out_channels != 160
                or mixed_6e.branch7x7_1.conv.out_channels != 192):
            raise RuntimeError('pytorch-fid layout changed; cannot locate Mixed_6d (TF mixed_6/conv).')
        self.spatial = []
        mixed_6d.branch1x1.register_forward_hook(lambda module, inputs, output: self.spatial.append(output))
        return model

    @torch.no_grad()
    def __call__(self, images, names):
        """PIL RGB images -> {encoder: features [N, dim]}."""
        result = {}
        # The Inception/VGG detectors take uint8 at native size; batch only equally sized images.
        same_size = len({image.size for image in images}) == 1
        groups = [images] if same_size else [[image] for image in images]
        uint8 = [torch.from_numpy(np.stack([np.array(im) for im in g])).permute(0, 3, 1, 2).to(self.device) for g in groups]
        for name in ('inception', 'vgg16'):
            if name in names:
                result[name] = np.concatenate([self.models[name](x, return_features=True).float().cpu().numpy() for x in uint8])
        if 'inception_spatial' in names:  # guided-diffusion: mixed_6/conv:0[..., :7], reshape(N, -1)
            features = []
            for x in uint8:
                self.models['inception_spatial'](x.float() / 255)
                spatial = self.spatial.pop()[:, :7]
                features.append(spatial.permute(0, 2, 3, 1).reshape(len(x), -1).float().cpu().numpy())
            result['inception_spatial'] = np.concatenate(features)
        if 'dino' in names:  # dgm_eval/representations.py: pred.cpu().numpy()
            batch = torch.stack([dgm_transform(image) for image in images]).to(self.device)
            result['dino'] = self.models['dino'](batch).cpu().numpy()
        if 'clip' in names:  # cleanfid ResizeDataset.__getitem__(fn_resize=img_preprocess_clip) + get_batch_features
            import torchvision.transforms as transforms
            to_tensor = transforms.ToTensor()
            batch = torch.stack([to_tensor(img_preprocess_clip(np.array(image))) * 255 for image in images])
            result['clip'] = self.models['clip'](batch.to(self.device)).detach().cpu().numpy()
        for name, features in result.items():
            if features.shape != (len(images), ENCODERS[name][0]) or not np.isfinite(features.astype(np.float32)).all():
                raise RuntimeError(f'Invalid or non-finite {name} features; evaluation aborted.')
        return result


# =====================================================================================================================
# GPU workers
# =====================================================================================================================

class Worker:
    """Encoders (and the generator) on one GPU. Models load once; the worker then serves extraction tasks.

    A task names an image source and output arrays. The source is split into units (generator blocks, or
    --batch-size slices of dataset rows); rank r of W takes units r, r+W, ... and writes its rows of the
    shared .npy files. Per-block seeding makes the generated images independent of the number of GPUs.
    """

    def __init__(self, args, rank, encoder_names):
        self.args, self.rank = args, rank
        self.device = torch.device('cuda', rank)
        torch.cuda.set_device(self.device)
        configure_precision()
        torch.set_num_threads(args.cpu_threads)
        self.generator = Generator(args, self.device) if args.checkpoint else None
        self.encoders = Encoders(encoder_names, self.device, args.local_files_only)
        self.info = self.generator.info if self.generator else {}

    def units(self, task):
        """(first output row, images) for this rank's share of the task."""
        world, batch = self.args.gpus, self.args.batch_size
        if task['kind'] == 'generate':
            for block in range(self.rank, math.ceil(task['total'] / self.args.batch_gen), world):
                yield block * self.args.batch_gen, self.generator.block(task['seed'], block, task['total'])
        else:
            dataset, rows = RGBDataset(task['path']), task['rows']
            for start in range(self.rank * batch, len(rows), world * batch):
                yield start, [dataset.image(int(i)) for i in rows[start:start + batch]]
            dataset.close()

    def run(self, task):
        names, folder = task['encoders'], Path(task['folder'])
        arrays = {name: np.load(folder / f'{task["prefix"]}-{name}.npy', mmap_mode='r+') for name in names}
        label = task['prefix'] if self.args.gpus == 1 else f'{task["prefix"]} [rank {self.rank}]'
        progress = Progress(label, task['total'] // self.args.gpus)
        for start, images in self.units(task):
            for row, image in enumerate(images[:max(0, task.get('keep', 0) - start)], start):
                image.save(folder / f'{task["prefix"]}-images' / f'{row:06d}.png')
            for offset in range(0, len(images), self.args.batch_size):
                chunk = images[offset:offset + self.args.batch_size]
                features = self.encoders(chunk, names)
                rows = slice(start + offset, start + offset + len(chunk))
                for name in names:
                    arrays[name][rows] = features[name]
                progress.update(len(chunk))
        for array in arrays.values():
            array.flush()
        return progress.count


def worker_main(args, rank, encoder_names, tasks, results):
    """Process entry point for ranks of a multi-GPU pool."""
    try:
        worker = Worker(args, rank, encoder_names)
        results.put(('ready', rank, worker.info))
        for task in iter(tasks.get, None):
            results.put(('done', rank, worker.run(task)))
    except BaseException:
        results.put(('error', rank, traceback.format_exc()))


class WorkerPool:
    """One Worker per GPU: in this process for --gpus 1, else one spawned process per GPU."""

    def __init__(self, args, encoder_names):
        self.args, self.processes = args, []
        if args.gpus == 1:
            self.local = Worker(args, 0, encoder_names)
            self.info = self.local.info
            return
        self.local = None
        context = torch.multiprocessing.get_context('spawn')
        self.results = context.Queue()
        self.tasks = [context.Queue() for _ in range(args.gpus)]
        for rank in range(args.gpus):
            process = context.Process(target=worker_main, args=(args, rank, encoder_names, self.tasks[rank], self.results),
                                      daemon=True)
            process.start()
            self.processes.append(process)
        self.info = self._gather()[0]

    def extract(self, folder, prefix, encoders, source):
        """Fill <folder>/<prefix>-<encoder>.npy for every image of `source`; returns the arrays (memory-mapped).

        source['keep'] = n also saves the first n images as <folder>/<prefix>-images/<row>.png.
        """
        total = source['total']
        for name in encoders:
            np.lib.format.open_memmap(Path(folder) / f'{prefix}-{name}.npy', mode='w+',
                                      dtype=ENCODERS[name][1], shape=(total, ENCODERS[name][0])).flush()
        task = dict(source, folder=str(folder), prefix=prefix, encoders=list(encoders))
        if task.get('keep'):
            (Path(folder) / f'{prefix}-images').mkdir(exist_ok=True)
        if self.local:
            count = self.local.run(task)
        else:
            for queue_ in self.tasks:
                queue_.put(task)
            count = sum(self._gather())
        if count != total:
            raise RuntimeError(f'{prefix}: extracted {count} images, expected {total}.')
        return {name: np.load(Path(folder) / f'{prefix}-{name}.npy', mmap_mode='r') for name in encoders}

    def _gather(self):
        """One reply per rank, in rank order; fail fast if a worker errors or dies."""
        replies = {}
        while len(replies) < len(self.processes):
            try:
                status, rank, payload = self.results.get(timeout=10)
            except queue.Empty:
                dead = [rank for rank, process in enumerate(self.processes) if not process.is_alive()]
                if dead:
                    raise RuntimeError(f'GPU worker(s) {dead} exited without reporting an error (killed? out of memory?).')
                continue
            if status == 'error':
                raise RuntimeError(f'GPU worker {rank} failed:\n{payload}')
            replies[rank] = payload
        return [replies[rank] for rank in range(len(self.processes))]

    def close(self):
        for queue_ in getattr(self, 'tasks', []):
            queue_.put(None)
        for process in self.processes:
            process.join(timeout=30)
            if process.is_alive():
                process.terminate()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


# =====================================================================================================================
# Metric implementations, verbatim from their reference code
# =====================================================================================================================

# ---- Stein et al. 2023, dgm-eval @ 74c79f7 -------------------------------------------------------------------------

def dgm_subset(size, nsample, seed):
    """dgm_eval/dataloaders.py DataLoader.subsample_dataset: np.random.seed(seed); sorted choice w/o replacement."""
    if nsample <= 0 or size <= nsample:
        return np.arange(size, dtype=np.int64)
    return np.sort(np.random.RandomState(seed).choice(size, nsample, replace=False)).astype(np.int64)


def dgm_rng(draws, seed):
    """Replay the global numpy RNG state that dgm-eval's kd draws start from.

    draws: (set size, nsample) for the real then the generated set. subsample_dataset() seeds
    np.random with --seed and draws once for each set it subsamples; nothing else touches
    np.random before compute_scores(). If neither set is subsampled dgm-eval leaves the RNG
    unseeded; here the seed is used so results stay reproducible.
    """
    rng = np.random.RandomState(seed)
    for size, nsample in draws:
        if nsample > 0 and size > nsample:
            rng.seed(seed)
            rng.choice(size, nsample, replace=False)
    return rng


def dgm_statistics(reps):
    return np.mean(reps, axis=0), np.cov(reps, rowvar=False)


def dgm_frechet(stats1, stats2, eps=1e-6):
    """dgm_eval/metrics/fd.py compute_FD_with_stats (scipy sqrtm, pytorch-fid style)."""
    from scipy import linalg
    (mu1, sigma1), (mu2, sigma2) = stats1, stats2
    diff = mu1 - mu2
    covmean, _ = linalg.sqrtm(sigma1.dot(sigma2), disp=False)
    if not np.isfinite(covmean).all():
        log(f'  fd calculation produces singular product; adding {eps} to diagonal of cov estimates')
        offset = np.eye(sigma1.shape[0]) * eps
        covmean = linalg.sqrtm((sigma1 + offset).dot(sigma2 + offset))
    if np.iscomplexobj(covmean):
        if not np.allclose(np.diagonal(covmean).imag, 0, atol=1e-3):
            raise ValueError(f'Imaginary component {np.max(np.abs(covmean.imag))}')
        covmean = covmean.real
    mean_term = diff.dot(diff)
    cov_term = np.trace(sigma1) + np.trace(sigma2) - 2 * np.trace(covmean)
    return float(mean_term + cov_term)


def dgm_polynomial_kernel(x, y, degree=3, gamma=None, coef0=1):
    """sklearn.metrics.pairwise.polynomial_kernel on dense float64 input."""
    if gamma is None:
        gamma = 1.0 / x.shape[1]
    k = x @ y.T
    k *= gamma
    k += coef0
    k **= degree
    return k


def dgm_kd(feat_real, feat_gen, rng, n_subsets=DGM_KD_SUBSETS, subset_size=DGM_KD_SUBSET_SIZE):
    """dgm_eval/metrics/mmd.py compute_mmd -> compute_polynomial_mmd -> _mmd2_and_variance."""
    subset_size = min(subset_size, min(feat_real.shape[0], feat_gen.shape[0]))
    mmds = np.zeros(n_subsets)
    for i in range(n_subsets):
        x = feat_real[rng.choice(len(feat_real), subset_size, replace=False)]
        y = feat_gen[rng.choice(len(feat_gen), subset_size, replace=False)]
        k_xx, k_yy, k_xy = dgm_polynomial_kernel(x, x), dgm_polynomial_kernel(y, y), dgm_polynomial_kernel(x, y)
        m = k_xx.shape[0]
        kt_xx_sum = (k_xx.sum(axis=1) - np.diagonal(k_xx)).sum()
        kt_yy_sum = (k_yy.sum(axis=1) - np.diagonal(k_yy)).sum()
        k_xy_sum = k_xy.sum(axis=0).sum()
        mmd2 = (kt_xx_sum + kt_yy_sum) / (m * (m - 1))
        mmd2 -= 2 * k_xy_sum / (m * m)
        mmds[i] = mmd2
    return mmds


# dgm_eval/metrics/prdc.py (clovaai generative-evaluation-prdc), verbatim without the unused realism score.

def dgm_compute_pairwise_distance(data_x, data_y=None):
    import sklearn.metrics
    if data_y is None:
        data_y = data_x
    dists = sklearn.metrics.pairwise_distances(
        data_x, data_y, metric='euclidean', n_jobs=8)
    return dists


def dgm_get_kth_value(unsorted, k, axis=-1):
    indices = np.argpartition(unsorted, k, axis=axis)[..., :k]
    k_smallests = np.take_along_axis(unsorted, indices, axis=axis)
    kth_values = k_smallests.max(axis=axis)
    return kth_values


def dgm_compute_nearest_neighbour_distances(input_features, nearest_k):
    distances = dgm_compute_pairwise_distance(input_features)
    radii = dgm_get_kth_value(distances, k=nearest_k + 1, axis=-1)
    return radii


def dgm_compute_prdc(real_features, fake_features, nearest_k):
    real_nearest_neighbour_distances = dgm_compute_nearest_neighbour_distances(
        real_features, nearest_k)
    fake_nearest_neighbour_distances = dgm_compute_nearest_neighbour_distances(
        fake_features, nearest_k)
    distance_real_fake = dgm_compute_pairwise_distance(
        real_features, fake_features)

    precision = (
            distance_real_fake <
            np.expand_dims(real_nearest_neighbour_distances, axis=1)
    ).any(axis=0).mean()

    recall = (
            distance_real_fake <
            np.expand_dims(fake_nearest_neighbour_distances, axis=0)
    ).any(axis=1).mean()

    density = (1. / float(nearest_k)) * (
            distance_real_fake <
            np.expand_dims(real_nearest_neighbour_distances, axis=1)
    ).sum(axis=0).mean()

    coverage = (
            distance_real_fake.min(axis=1) <
            real_nearest_neighbour_distances
    ).mean()

    d = dict(precision=precision, recall=recall,
                density=density, coverage=coverage)
    return d


def dgm_prdc_subsets(real_size, gen_size, rng, reduced_n=DGM_PRDC_REDUCED_N):
    """dgm_eval/__main__.py compute_scores 'prdc' branch: the two draws from np.random (no 'realism')."""
    reduced_n = min(reduced_n, real_size, gen_size)
    inds0 = rng.choice(real_size, reduced_n, replace=False)
    inds1 = np.arange(gen_size)
    inds1 = rng.choice(inds1, min(inds1.shape[0], reduced_n), replace=False)
    return inds0, inds1


# ---- clean-fid @ e88c4d6 (clip_vit_b_32, mode=clean) ----------------------------------------------------------------

def cleanfid_frechet_distance(mu1, sigma1, mu2, sigma2, eps=1e-6):
    """Verbatim cleanfid/fid.py frechet_distance (mu is float16 when the features are)."""
    from scipy import linalg
    mu1 = np.atleast_1d(mu1)
    mu2 = np.atleast_1d(mu2)
    sigma1 = np.atleast_2d(sigma1)
    sigma2 = np.atleast_2d(sigma2)
    assert mu1.shape == mu2.shape, "Training and test mean vectors have different lengths"
    assert sigma1.shape == sigma2.shape, "Training and test covariances have different dimensions"
    diff = mu1 - mu2
    # Product might be almost singular
    covmean, _ = linalg.sqrtm(sigma1.dot(sigma2), disp=False)
    if not np.isfinite(covmean).all():
        log(f"fid calculation produces singular product; adding {eps} to diagonal of cov estimates")
        offset = np.eye(sigma1.shape[0]) * eps
        covmean = linalg.sqrtm((sigma1 + offset).dot(sigma2 + offset))
    # Numerical error might give slight imaginary component
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    tr_covmean = np.trace(covmean)
    return diff.dot(diff) + np.trace(sigma1) + np.trace(sigma2) - 2 * tr_covmean


def cleanfid_statistics(feats):
    """cleanfid/fid.py fid_from_feats: np.mean (float16 result for float16 features), np.cov (float64)."""
    return np.mean(feats, axis=0), np.cov(feats, rowvar=False)


def cleanfid_kernel_distance(feats1, feats2, num_subsets=100, max_subset_size=1000):
    """Verbatim cleanfid/fid.py kernel_distance; draws from the global numpy RNG (seeded by the caller here)."""
    n = feats1.shape[1]
    m = min(min(feats1.shape[0], feats2.shape[0]), max_subset_size)
    t = 0
    for _subset_idx in range(num_subsets):
        x = feats2[np.random.choice(feats2.shape[0], m, replace=False)]
        y = feats1[np.random.choice(feats1.shape[0], m, replace=False)]
        a = (x @ x.T / n + 1) ** 3 + (y @ y.T / n + 1) ** 3
        b = (x @ y.T / n + 1) ** 3
        t += (a.sum() - np.diag(a).sum()) / (m - 1) - b.sum() * 2 / m
    kid = t / num_subsets / m
    return float(kid)


# ---- ADM, guided-diffusion @ 22e0df8 evaluations/evaluator.py -------------------------------------------------------

def squared_distances(x, y):
    """DistanceBlock: pairwise squared distances formed in fp16 and used as fp32; fp32 recompute if not finite."""
    u, v = x.half(), y.half()
    d = (u.square().sum(1)[:, None] - 2 * (u @ v.T) + v.square().sum(1)[None, :]).clamp_min(0).float()
    if torch.isfinite(d).all():
        return d
    return (x.square().sum(1)[:, None] - 2 * x @ y.T + y.square().sum(1)[None, :]).clamp_min(0)


def manifold_radii(features, k=ADM_NHOOD_SIZE, row_batch=ADM_ROW_BATCH, col_batch=ADM_COL_BATCH):
    """ManifoldEstimator.manifold_radii: distance to the k-th neighbour, the sample itself excluded."""
    if not 0 < k < len(features):
        raise ValueError('Precision/recall needs more samples than its neighbour count k.')
    radii = torch.empty(len(features), device=features.device, dtype=torch.float32)
    for start in range(0, len(features), row_batch):
        x = features[start:start + row_batch]
        nearest = torch.full((len(x), k), float('inf'), device=x.device, dtype=torch.float32)
        for offset in range(0, len(features), col_batch):
            y = features[offset:offset + col_batch]
            distances = squared_distances(x, y)
            lo, hi = max(start, offset), min(start + len(x), offset + len(y))
            if lo < hi:
                indices = torch.arange(lo, hi, device=x.device)
                distances[indices - start, indices - offset] = float('inf')
            nearest = torch.cat((nearest, distances), dim=1).topk(k, dim=1, largest=False).values
        radii[start:start + len(x)] = nearest.max(1).values
    return radii


def manifold_coverage(manifold, radii, probes, row_batch=ADM_ROW_BATCH, col_batch=ADM_COL_BATCH):
    """ManifoldEstimator.evaluate_pr / DistanceBlock.less_thans: fraction of probes with dist <= some radius."""
    hits = 0
    for start in range(0, len(probes), row_batch):
        x = probes[start:start + row_batch]
        inside = torch.zeros(len(x), dtype=torch.bool, device=x.device)
        for offset in range(0, len(manifold), col_batch):
            distances = squared_distances(x, manifold[offset:offset + col_batch])
            inside |= (distances <= radii[offset:offset + col_batch][None, :]).any(1)
        hits += int(inside.sum())
    return hits / len(probes)


def adm_precision_recall(real, generated, device):
    """Evaluator.compute_prec_recall(ref_acts, sample_acts): precision = samples inside the reference manifold,
    recall = reference images inside the sample manifold."""
    real = torch.tensor(np.asarray(real), dtype=torch.float32, device=device)
    generated = torch.tensor(np.asarray(generated), dtype=torch.float32, device=device)
    real_radii, gen_radii = manifold_radii(real), manifold_radii(generated)
    return dict(precision=manifold_coverage(real, real_radii, generated),
                recall=manifold_coverage(generated, gen_radii, real))


def adm_statistics(activations):
    """Evaluator.compute_statistics: float32 activations -> float32 mean, float64 (n-1) covariance."""
    return np.mean(activations, axis=0), np.cov(activations, rowvar=False)


def adm_frechet_distance(sample_stats, ref_stats, eps=1e-6):
    """Verbatim FIDStatistics.frechet_distance, called as sample_stats.frechet_distance(ref_stats)."""
    from scipy import linalg
    mu1, sigma1 = sample_stats
    mu2, sigma2 = ref_stats
    mu1 = np.atleast_1d(mu1)
    mu2 = np.atleast_1d(mu2)
    sigma1 = np.atleast_2d(sigma1)
    sigma2 = np.atleast_2d(sigma2)
    assert mu1.shape == mu2.shape, f"Training and test mean vectors have different lengths: {mu1.shape}, {mu2.shape}"
    assert sigma1.shape == sigma2.shape, f"Training and test covariances have different dimensions: {sigma1.shape}, {sigma2.shape}"
    diff = mu1 - mu2
    # product might be almost singular
    covmean, _ = linalg.sqrtm(sigma1.dot(sigma2), disp=False)
    if not np.isfinite(covmean).all():
        log("fid calculation produces singular product; adding %s to diagonal of cov estimates" % eps)
        offset = np.eye(sigma1.shape[0]) * eps
        covmean = linalg.sqrtm((sigma1 + offset).dot(sigma2 + offset))
    # numerical error might give slight imaginary component
    if np.iscomplexobj(covmean):
        if not np.allclose(np.diagonal(covmean).imag, 0, atol=1e-3):
            m = np.max(np.abs(covmean.imag))
            raise ValueError("Imaginary component {}".format(m))
        covmean = covmean.real
    tr_covmean = np.trace(covmean)
    return diff.dot(diff) + np.trace(sigma1) + np.trace(sigma2) - 2 * tr_covmean


def adm_spatial_statistics(path):
    """Evaluator.read_statistics: an ADM reference npz carries mu_s/sigma_s over the whole dataset."""
    if Path(path).suffix.lower() != '.npz':
        return None
    with np.load(path) as obj:
        return (obj['mu_s'], obj['sigma_s']) if 'mu' in list(obj.keys()) else None


# ---- StyleGAN2-ADA / StyleGAN3 fid50k_full (frechet_inception_distance.py, metric_utils.FeatureStats) --------------

def stylegan_mean_cov(features, batch_size=65536):
    """FeatureStats(capture_mean_cov=True).append/get_mean_cov: float64 raw sums, population covariance (1/N)."""
    raw_mean = np.zeros(features.shape[1], dtype=np.float64)
    raw_cov = np.zeros((features.shape[1], features.shape[1]), dtype=np.float64)
    for start in range(0, len(features), batch_size):
        x64 = np.asarray(features[start:start + batch_size], dtype=np.float32).astype(np.float64)
        raw_mean += x64.sum(axis=0)
        raw_cov += x64.T @ x64
    mean = raw_mean / len(features)
    cov = raw_cov / len(features)
    cov = cov - np.outer(mean, mean)
    return mean, cov


def stylegan_fid(real_stats, gen_stats):
    """Verbatim compute_fid tail."""
    import scipy.linalg
    (mu_real, sigma_real), (mu_gen, sigma_gen) = real_stats, gen_stats
    m = np.square(mu_gen - mu_real).sum()
    s, _ = scipy.linalg.sqrtm(np.dot(sigma_gen, sigma_real), disp=False)
    fid = np.real(m + np.trace(sigma_gen + sigma_real - s * 2))
    return float(fid)


# ---- StyleGAN2-ADA / StyleGAN3 pr50k3_full (metrics/precision_recall.py, num_gpus=1, rank=0) -----------------------

def stylegan_compute_distances(row_features, col_features, col_batch_size):
    """Verbatim compute_distances with num_gpus=1, rank=0: fp16 torch.cdist, results gathered on the CPU."""
    num_cols = col_features.shape[0]
    num_batches = ((num_cols - 1) // col_batch_size // 1 + 1) * 1
    col_batches = torch.nn.functional.pad(col_features, [0, 0, 0, -num_cols % num_batches]).chunk(num_batches)
    dist_batches = []
    for col_batch in col_batches:
        dist_batch = torch.cdist(row_features.unsqueeze(0), col_batch.unsqueeze(0))[0]
        dist_batches.append(dist_batch.clone().cpu())
    return torch.cat(dist_batches, dim=1)[:, :num_cols]


def stylegan_precision_recall(real, generated, device, nhood_size=STYLEGAN_NHOOD, row_batch_size=STYLEGAN_ROW_BATCH,
                              col_batch_size=STYLEGAN_COL_BATCH):
    """Verbatim compute_pr: features cast to fp16, kth-value in fp32 stored as fp16, comparisons in fp16."""
    real_features = torch.from_numpy(np.asarray(real)).to(torch.float16).to(device)
    gen_features = torch.from_numpy(np.asarray(generated)).to(torch.float16).to(device)
    results = dict()
    for name, manifold, probes in [('precision', real_features, gen_features), ('recall', gen_features, real_features)]:
        kth = []
        for manifold_batch in manifold.split(row_batch_size):
            dist = stylegan_compute_distances(row_features=manifold_batch, col_features=manifold, col_batch_size=col_batch_size)
            kth.append(dist.to(torch.float32).kthvalue(nhood_size + 1).values.to(torch.float16))
        kth = torch.cat(kth)
        pred = []
        for probes_batch in probes.split(row_batch_size):
            dist = stylegan_compute_distances(row_features=probes_batch, col_features=manifold, col_batch_size=col_batch_size)
            pred.append((dist <= kth).any(dim=1))
        results[name] = float(torch.cat(pred).to(torch.float32).mean())
    return results


def stylegan_kid(real_features, gen_features, num_subsets=STYLEGAN_KID_SUBSETS, max_subset_size=STYLEGAN_KID_SUBSET_SIZE):
    """metrics/kernel_inception_distance.py compute_kid after feature extraction (float32 features, np.random)."""
    n = real_features.shape[1]
    m = min(min(real_features.shape[0], gen_features.shape[0]), max_subset_size)
    t = 0
    for _subset_idx in range(num_subsets):
        x = gen_features[np.random.choice(gen_features.shape[0], m, replace=False)]
        y = real_features[np.random.choice(real_features.shape[0], m, replace=False)]
        a = (x @ x.T / n + 1) ** 3 + (y @ y.T / n + 1) ** 3
        b = (x @ y.T / n + 1) ** 3
        t += (a.sum() - np.diag(a).sum()) / (m - 1) - b.sum() * 2 / m
    kid = t / num_subsets / m
    return float(kid)


# =====================================================================================================================
# Metric families: which encoder, which reference images, how to score
# =====================================================================================================================

@dataclass
class Reference:
    """The reference side of one metric family: its images, their features and cached statistics."""
    family: str
    path: str
    identity: dict
    rows: np.ndarray            # indices into the reference dataset
    rule: str                   # human-readable selection rule
    encoder: str
    features: np.ndarray = None
    stats: tuple = None         # lazily computed (or npz-supplied) mean/covariance
    derived: dict = field(default_factory=dict)  # other per-reference arrays a scorer reuses across runs
    cache_hit: str = None
    cache_provenance: object = None  # on a cache hit: the code and hardware that computed the cached features

    @property
    def pool(self):
        return self.identity['count']

    def describe(self):
        return dict(self.identity, used=int(len(self.rows)), rows_sha256=array_hash(self.rows.astype(np.int64)),
                    selection=self.rule, cache_hit=self.cache_hit, cache_provenance=self.cache_provenance,
                    precomputed_statistics=self.features is None and self.stats is not None)


@dataclass
class Context:
    """Per-run inputs a scorer may need besides the features."""
    metrics: tuple
    seed: int
    gen_pool: int               # images the generated set was drawn from (dgm-eval RNG replay)
    device: torch.device


STYLEGAN_SUBSET_SEED = seed_for(0, 'stylegan-max-real')  # seeded stand-in for StyleGAN's first-N max_real
PR_SUBSET_SEED = seed_for(0, 'pr-real-subset')  # --pr-num-real: one subset, whichever --seed a job starts at
DINO_PRDC = ('dino_precision', 'dino_recall', 'dino_density', 'dino_coverage')
CLIP_PRDC = ('clip_precision', 'clip_recall', 'clip_density', 'clip_coverage')
INCEPTION_DC = ('inception_density', 'inception_coverage')
PRDC_METRICS = DINO_PRDC + CLIP_PRDC + INCEPTION_DC


def add_prdc(prefix, reps_real, reps_gen, rng, ctx, results, details):
    """dgm-eval's 'prdc' branch on any encoder (k=5, reduced_n=10000 drawn from `rng`) into results/details.

    Rows are drawn first and then cast to float64; the values equal dgm-eval's (which casts everything first).
    """
    wanted = [k for k in ('precision', 'recall', 'density', 'coverage') if f'{prefix}_{k}' in ctx.metrics]
    if not wanted:
        return
    inds0, inds1 = dgm_prdc_subsets(len(reps_real), len(reps_gen), rng)
    prdc = dgm_compute_prdc(np.asarray(reps_real[inds0], dtype=np.float64), np.asarray(reps_gen[inds1], dtype=np.float64),
                            nearest_k=DGM_PRDC_K)
    results.update({f'{prefix}_{k}': float(prdc[k]) for k in wanted})
    details[f'{prefix}_prdc'] = dict(k=DGM_PRDC_K, real=len(inds0), generated=len(inds1))


def prdc_rng(ref, ctx):
    """np.random as dgm-eval leaves it after subsample_dataset() for this reference and generated pool."""
    return dgm_rng([(ref.pool, len(ref.rows)), (ctx.gen_pool, DGM_NSAMPLE)], DGM_SEED)


def kid_reference(ref):
    """kid50k_full's max_real=1M, as a seeded random subset of the FID reference (float32, kept across runs)."""
    if 'kid_real' not in ref.derived:
        rows = sample_indices(len(ref.features), STYLEGAN_KID_MAX_REAL, STYLEGAN_SUBSET_SEED)
        real = ref.features if len(rows) == len(ref.features) else ref.features[rows]
        ref.derived['kid_real'] = np.asarray(real, dtype=np.float32)
    return ref.derived['kid_real']


def score_inception_fid(ref, gen, ctx):
    results, details = {}, {}
    if 'inception_fid' in ctx.metrics:
        if ref.stats is None:
            ref.stats = stylegan_mean_cov(ref.features)
        results['inception_fid'] = stylegan_fid(ref.stats, stylegan_mean_cov(gen))
    if 'inception_kid' in ctx.metrics:
        real = kid_reference(ref)
        with numpy_seeded(seed_for(ctx.seed, 'stylegan-kid')):
            results['inception_kid'] = stylegan_kid(real, np.asarray(gen, dtype=np.float32))
        details['inception_kid'] = dict(real=len(real), subsets=STYLEGAN_KID_SUBSETS,
                                        subset_size=min(STYLEGAN_KID_SUBSET_SIZE, len(real), len(gen)))
    return results, details


def score_adm_fid(ref, gen, ctx):
    """ADM's evaluator: generated statistics (evaluator.compute_statistics) vs the batch's stored mu/sigma."""
    return dict(adm_fid=float(adm_frechet_distance(adm_statistics(np.asarray(gen)), ref.stats))), {}


def score_sfid(ref, gen, ctx):
    if ref.stats is None:
        ref.stats = adm_statistics(np.asarray(ref.features))
    return dict(sfid=float(adm_frechet_distance(adm_statistics(np.asarray(gen)), ref.stats))), {}


def score_dino(ref, gen, ctx):
    # The DINOv2 metrics are always computed together, as dgm-eval's default run computes them, and only the requested
    # ones are reported. dgm-eval (dgm_eval/__main__.py compute_scores) runs fd, kd, then prdc, and kd and prdc both
    # draw from the one global np.random stream: kd's 100 subsets first (metrics/mmd.py), then prdc's 10k real and 10k
    # generated rows (__main__.py lines 175 and 181). Skipping kd would leave the stream elsewhere, so precision, recall,
    # density and coverage would be scored on different rows and change with what else was requested.
    reps_real, reps_gen = np.asarray(ref.features, dtype=np.float64), np.asarray(gen, dtype=np.float64)  # as dgm-eval
    rng = prdc_rng(ref, ctx)
    if ref.stats is None:
        ref.stats = dgm_statistics(reps_real)
    mmds = dgm_kd(reps_real, reps_gen, rng)
    results = dict(dino_fid=dgm_frechet(ref.stats, dgm_statistics(reps_gen)), dino_kid=float(mmds.mean()))
    details = dict(dino_kid=dict(kd_variance=float(mmds.std()), subsets=len(mmds),
                                 subset_size=min(DGM_KD_SUBSET_SIZE, len(reps_real), len(reps_gen))))
    add_prdc('dino', reps_real, reps_gen, rng, ctx, results, details)  # last: nothing draws from rng after it
    return {metric: value for metric, value in results.items() if metric in ctx.metrics}, details


def score_clip(ref, gen, ctx):
    feats_real, feats_gen = np.asarray(ref.features), np.asarray(gen)  # stored float16, as clean-fid keeps them
    results, details = {}, {}
    if 'clip_fid' in ctx.metrics:
        if ref.stats is None:
            ref.stats = cleanfid_statistics(feats_real)
        mu_gen, sigma_gen = cleanfid_statistics(feats_gen)
        results['clip_fid'] = float(cleanfid_frechet_distance(*ref.stats, mu_gen, sigma_gen))
    if 'clip_kid' in ctx.metrics:
        # kernel_distance normally sees float32 Inception features; float16 CLIP features overflow its sums.
        with numpy_seeded(seed_for(ctx.seed, 'cleanfid-kid')):
            results['clip_kid'] = cleanfid_kernel_distance(feats_real.astype(np.float32), feats_gen.astype(np.float32))
        details['clip_kid'] = dict(subsets=100, subset_size=min(1000, len(feats_real), len(feats_gen)), arithmetic='float32')
    add_prdc('clip', feats_real, feats_gen, prdc_rng(ref, ctx), ctx, results, details)
    return results, details


def score_adm_pr(ref, gen, ctx):
    results, details = {}, {}
    if {'precision', 'recall'} & set(ctx.metrics):
        pr = adm_precision_recall(ref.features, gen, ctx.device)
        results.update({k: pr[k] for k in ('precision', 'recall') if k in ctx.metrics})
        details['adm_pr'] = dict(k=ADM_NHOOD_SIZE, real=len(ref.features), generated=len(gen))
    add_prdc('inception', ref.features, gen, prdc_rng(ref, ctx), ctx, results, details)  # density, coverage
    return results, details


def score_vgg16_pr(ref, gen, ctx):
    pr = stylegan_precision_recall(ref.features, gen, ctx.device)
    return ({f'vgg16_{k}': pr[k] for k in ('precision', 'recall') if f'vgg16_{k}' in ctx.metrics},
            dict(vgg16_pr=dict(k=STYLEGAN_NHOOD, real=len(ref.features), generated=len(gen))))


@dataclass(frozen=True)
class Family:
    metrics: tuple
    encoder: str
    reference_arg: str          # CLI attribute naming the reference set
    score: object
    protocol: str


FAMILIES = {
    'inception_fid': Family(('inception_fid', 'inception_kid'), 'inception', 'fid_real', score_inception_fid,
                            'StyleGAN3 fid50k_full: pool_3, float64 sums, 1/N covariance, sqrtm(sigma_gen.sigma_real); '
                            'kid50k_full: float32, 100x1000 subsets (seeded), real = seeded random min(N, 1M)'),
    'adm_fid': Family(('adm_fid',), 'inception', 'adm_fid_real', score_adm_fid,
                      'ADM guided-diffusion@22e0df8 FID: pool_3 mean and (n-1) covariance of the generated images vs '
                      'the reference batch\'s stored mu/sigma (full training set), frechet_distance as ADM'),
    'sfid': Family(('sfid',), 'inception_spatial', 'sfid_real', score_sfid,
                   'ADM guided-diffusion@22e0df8 sFID via the pytorch-fid port (input 2x-1 vs TF (x-128)/128); '
                   'float32 mean, float64 (n-1) covariance'),
    'dino': Family(('dino_fid', 'dino_kid') + DINO_PRDC, 'dino', 'dino_real', score_dino,
                   'Stein et al. 2023 dgm-eval@74c79f7: DINOv2 fd/kd/prdc (k=5, reduced_n=10000), '
                   'np.random stream replayed per run'),
    'clip': Family(('clip_fid', 'clip_kid') + CLIP_PRDC, 'clip', 'clip_real', score_clip,
                   'clean-fid@e88c4d6 clip_vit_b_32 mode=clean: fp16 features, float16 mean, float64 cov; '
                   'kid = kernel_distance in float32, subsets seeded (unseeded upstream); '
                   'prdc = dgm-eval prdc (k=5, reduced_n=10000) on the same features'),
    'adm_pr': Family(('precision', 'recall') + INCEPTION_DC, 'inception', 'pr_real', score_adm_pr,
                     'ADM guided-diffusion@22e0df8: pool_3, k=3, fp16 distances (fp32 fallback), fp32 radii; '
                     'density/coverage = dgm-eval prdc (k=5, reduced_n=10000) on the same features and reference'),
    'vgg16_pr': Family(('vgg16_precision', 'vgg16_recall'), 'vgg16', 'vgg16_real', score_vgg16_pr,
                       'StyleGAN3 pr50k3_full: VGG16 fc2, k=3, fp16 features and cdist, kthvalue in fp32; '
                       'real = seeded random min(N, 200k)'),
}
METRICS = tuple(metric for family in FAMILIES.values() for metric in family.metrics)


def sample_indices(size, limit, seed):
    """Sorted seeded random subset of `limit` rows (all rows when limit is 0 or too large)."""
    if not limit or limit >= size:
        return np.arange(size, dtype=np.int64)
    return np.sort(np.random.RandomState(seed & 0xffffffff).choice(size, limit, replace=False))


def reference_rows(family, size, args):
    """Each protocol's own rule for which reference images it uses."""
    if family == 'dino' and 0 < args.dino_num_real < size:
        return (dgm_subset(size, args.dino_num_real, DGM_SEED),
                f'dgm-eval sorted random {args.dino_num_real} (np.random.seed({DGM_SEED}))')
    if family == 'adm_pr' and args.pr_num_real:
        rows = sample_indices(size, args.pr_num_real, PR_SUBSET_SEED)
        return rows, f'seeded random {args.pr_num_real}'
    if family == 'vgg16_pr' and size > STYLEGAN_MAX_REAL:  # StyleGAN takes the first max_real; class-sorted data skews that
        return sample_indices(size, STYLEGAN_MAX_REAL, STYLEGAN_SUBSET_SEED), f'seeded random {STYLEGAN_MAX_REAL} (max_real)'
    return np.arange(size, dtype=np.int64), 'every image'


# =====================================================================================================================
# Reference preparation and caching
# =====================================================================================================================

def cache_file(args, ref):
    """--reference-cache entry for one reference's features, keyed by what defines them: the metric family, the
    encoder (its description, so change that when you change an encoder's preprocessing), the images and the rows.
    Code version, GPU model and package versions change features only by rounding, so they are not part of the key;
    instead each entry has a .json beside it recording them, and every results.json that uses it reports that record."""
    key = dict(family=ref.family, encoder=ENCODERS[ref.encoder], images=ref.identity['image_manifest_sha256'],
               rows=array_hash(ref.rows))
    digest = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:16]
    return Path(args.reference_cache) / f'{ref.family}-{digest}.npy'


def prepare_references(args, families, data_identity):
    """Reference set per family; features are filled in by extract_references."""
    identities = {args.data: data_identity}
    references = {}
    for name in families:
        path = getattr(args, FAMILIES[name].reference_arg)
        if path not in identities:
            dataset = RGBDataset(path)
            identities[path] = dataset.identity()
            dataset.close()
        rows, rule = reference_rows(name, identities[path]['count'], args)
        references[name] = Reference(name, path, identities[path], rows, rule, FAMILIES[name].encoder)
    if args.nearest_neighbors:  # search index: every image of --data
        references['nearest_neighbors'] = Reference('nearest_neighbors', args.data, data_identity,
                                                    np.arange(data_identity['count'], dtype=np.int64),
                                                    'every image', 'dino')
    if 'sfid' in references:  # ADM batches ship full-dataset spatial statistics
        references['sfid'].stats = adm_spatial_statistics(references['sfid'].path)
        if references['sfid'].stats is not None:
            references['sfid'].rule = 'npz mu_s/sigma_s (ADM full-dataset statistics)'
    fid = references.get('inception_fid')
    if fid and fid.path.endswith('.npz'):  # an ADM batch as --fid-real: its published full-training-set statistics
        with np.load(fid.path) as batch:
            fid.stats = batch['mu'].astype(np.float64), batch['sigma'].astype(np.float64)
        fid.rule = 'npz mu/sigma (ADM full-dataset statistics)'
    if 'adm_fid' in references:  # as ADM's evaluator reads them (FIDStatistics(obj['mu'], obj['sigma']))
        with np.load(references['adm_fid'].path) as batch:
            references['adm_fid'].stats = batch['mu'], batch['sigma']
        references['adm_fid'].rule = 'npz mu/sigma (ADM full-dataset statistics)'
    return references


def extract_references(references, pool, folder, args):
    """Load cached reference features or extract them; families reading the same images share one pass."""
    pending = []
    for ref in references.values():
        if ref.stats is not None:
            continue
        cached = cache_file(args, ref) if args.reference_cache else None
        if cached and cached.is_file():
            ref.features, ref.cache_hit = np.load(cached, mmap_mode='r'), str(cached)
            record = cached.with_suffix('.json')
            ref.cache_provenance = (json.loads(record.read_text()) if record.is_file()
                                    else 'not recorded: the entry predates provenance records')
            log(f'Reference cache hit: {ref.family} <- {cached}')
        else:
            pending.append(ref)
    groups = {}
    for ref in pending:
        groups.setdefault((ref.path, array_hash(ref.rows)), []).append(ref)
    for index, group in enumerate(groups.values()):
        families = '/'.join(ref.family for ref in group)
        encoders = sorted({ref.encoder for ref in group})
        log(f'Extracting reference features: {families} ({len(group[0].rows)} images)')
        source = dict(kind='rows', path=group[0].path, rows=group[0].rows, total=len(group[0].rows))
        features = pool.extract(folder, f'real{index}', encoders, source)
        for ref in group:
            ref.features = features[ref.encoder]
            if args.reference_cache:
                target = cache_file(args, ref)
                atomic_save(target, ref.features)
                atomic_json(target.with_suffix('.json'), dict(created=time.strftime('%Y-%m-%d %H:%M:%S'),
                            code=code_identity(args.repo), python=sys.version.split()[0], batch_size=args.batch_size,
                            **environment(args)))
                log(f'Reference cache stored: {ref.family} -> {target}')


# =====================================================================================================================
# Evaluation
# =====================================================================================================================

def check_dependencies(families, metrics):
    needed = [('torchvision', 'torchvision'), ('scipy', 'scipy')]
    needed += [('sklearn', 'scikit-learn')] if set(PRDC_METRICS) & set(metrics) else []
    needed += [('pytorch_fid', 'pytorch-fid')] if 'sfid' in families else []
    needed += [('clip', 'git+https://github.com/openai/CLIP.git')] if 'clip' in families else []
    missing = [package for module, package in needed if importlib.util.find_spec(module) is None]
    if missing:
        raise RuntimeError('Missing dependencies: pip install ' + ' '.join(missing))


@contextlib.contextmanager
def feature_folder(parent):
    """Scratch folder for the memory-mapped feature arrays, deleted on exit.

    On NFS a file that is still open cannot be removed (it becomes .nfsXXXX), so callers release their
    memmaps first; anything still held is left behind rather than failing a finished evaluation.
    """
    folder = tempfile.mkdtemp(prefix='features-', dir=parent)
    try:
        yield folder
    finally:
        gc.collect()
        shutil.rmtree(folder, ignore_errors=True)


def nearest_neighbors(index, queries, device, k=NN_K, chunk=65536):
    """Top-k rows of `index` by cosine similarity to each query (float64, exact; the index streams by chunk)."""
    query = F.normalize(torch.from_numpy(np.asarray(queries, dtype=np.float64)).to(device), dim=1)
    best_sim = torch.empty((len(query), 0), dtype=torch.float64, device=device)
    best_row = torch.empty((len(query), 0), dtype=torch.int64, device=device)
    for start in range(0, len(index), chunk):
        block = torch.from_numpy(np.asarray(index[start:start + chunk], dtype=np.float64)).to(device)
        rows = torch.arange(start, start + len(block), device=device).expand(len(query), -1)
        best_sim = torch.cat([best_sim, query @ F.normalize(block, dim=1).T], dim=1)
        best_sim, order = best_sim.topk(min(k, best_sim.shape[1]), dim=1)
        best_row = torch.cat([best_row, rows], dim=1).gather(1, order)
    return best_sim.cpu().numpy(), best_row.cpu().numpy()


def neighbor_grid(samples, neighbors, path):
    """Cells of [sample | its neighbours], about as many cells per row as fit a square canvas; samples framed red."""
    width, height = samples[0].size
    tiles, gap = len(neighbors[0]) + 1, max(2, width // 16)
    cell = tiles * width + gap // 2 + gap  # a thin rule after the sample, a wider gap between cells
    columns = max(1, round(math.sqrt(len(samples) / tiles)))
    canvas = Image.new('RGB', (columns * cell - gap, math.ceil(len(samples) / columns) * (height + gap) - gap), 'white')
    draw, border = ImageDraw.Draw(canvas), max(2, width // 64)
    for i, (sample, found) in enumerate(zip(samples, neighbors)):
        x, y = (i % columns) * cell, (i // columns) * (height + gap)
        for j, tile in enumerate([sample] + found):
            tile = tile if tile.size == (width, height) else tile.resize((width, height), Image.BICUBIC)
            canvas.paste(tile, (x + j * width + (gap // 2 if j else 0), y))
        draw.rectangle([x, y, x + width - 1, y + height - 1], outline=(220, 30, 30), width=border)  # generated
    canvas.save(path)


def write_neighbors(outdir, folder, ref, generated, count, device):
    """nearest_neighbors.png and its table: first `count` generated images of run 1 vs every image of --data."""
    cosine, found = nearest_neighbors(ref.features, generated[:count], device)
    found = ref.rows[found]
    dataset = RGBDataset(ref.path)
    samples = [Image.open(Path(folder) / 'generated-images' / f'{i:06d}.png').convert('RGB') for i in range(count)]
    neighbor_grid(samples, [[dataset.image(int(j)) for j in row] for row in found], outdir / 'nearest_neighbors.png')
    table = [dict(sample=i, neighbors=[dict(index=int(j), file=dataset.names[j], cosine=float(c))
                                       for j, c in zip(found[i], cosine[i])]) for i in range(count)]
    dataset.close()
    return dict(grid=str(outdir / 'nearest_neighbors.png'), samples=count, k=found.shape[1],
                reference=ref.describe(), mean_top1_cosine=float(cosine[:, 0].mean()),
                protocol=f'{ENCODERS["dino"][2]}; cosine similarity; top-{found.shape[1]} over every image of --data; '
                         'samples are the first generated images of run 1', neighbors=table)


def summarize(runs):
    summary = {}
    for metric in runs[0]['results'] if runs else []:
        values = [run['results'][metric] for run in runs]
        summary[metric] = dict(n=len(values), mean=float(np.mean(values)),
                               sample_std=float(np.std(values, ddof=1)) if len(values) > 1 else None, values=values)
    return summary


# summary.txt layout: one block per feature extractor, (metric, label) rows in display order;
# None marks a metric with no published definition for that extractor (shown as '-').
SUMMARY_GROUPS = [
    ('DINOv2 ViT-L/14', 'dgm-eval (Stein et al. 2023); precision..coverage: prdc',
     [('dino_fid', 'FID'), ('dino_kid', 'KID'), (None, 'sFID'), ('dino_precision', 'Precision'),
      ('dino_recall', 'Recall'), ('dino_density', 'Density'), ('dino_coverage', 'Coverage')]),
    ('Inception-v3', 'FID/KID: StyleGAN; FID (ADM), sFID, precision/recall: ADM; density/coverage: prdc',
     [('inception_fid', 'FID'), ('adm_fid', 'FID (ADM)'), ('inception_kid', 'KID'), ('sfid', 'sFID'),
      ('precision', 'Precision'),
      ('recall', 'Recall'), ('inception_density', 'Density'), ('inception_coverage', 'Coverage')]),
    ('CLIP ViT-B/32', 'FID/KID: clean-fid; precision..coverage: prdc',
     [('clip_fid', 'FID'), ('clip_kid', 'KID'), (None, 'sFID'), ('clip_precision', 'Precision'),
      ('clip_recall', 'Recall'), ('clip_density', 'Density'), ('clip_coverage', 'Coverage')]),
    ('VGG16', 'StyleGAN pr50k3_full (Kynkaanniemi et al. 2019)',
     [('vgg16_precision', 'Precision'), ('vgg16_recall', 'Recall')]),
]


def decimals_for(stats):
    """Decimal places that show the run-to-run deviation to two significant digits."""
    std = stats['sample_std']
    if not std:
        return None
    return max(0, 1 - math.floor(math.log10(std)))


def format_value(value, decimals):
    return f'{value:.5g}' if decimals is None else f'{value:.{decimals}f}'


def reference_note(report, metric, family, shown):
    """Reference set, printed on the first row of each family; a row scored on a subset of it says so."""
    ref = report.get('references', {}).get(family)
    subset = report['runs'][0].get('details', {}).get(metric, {}).get('real') if report['runs'] else None
    if ref and subset and subset < ref['used']:
        return f'seeded random {subset:,} of {Path(ref["path"]).name}'
    if not ref or family in shown:
        return ''
    shown.add(family)
    if ref.get('precomputed_statistics'):
        return f'ref {Path(ref["path"]).name} (precomputed statistics)'
    return f'ref {Path(ref["path"]).name} ({ref["used"]:,} images)'


def per_run_table(runs, rows):
    """One line per (label, metric, decimals) row, one column per run."""
    headers = [f'seed {run["seed"]}' for run in runs]
    cells = {metric: [format_value(run['results'][metric], decimals) for run in runs] for _, metric, decimals in rows}
    width = max(len(label) for label, _, _ in rows)
    column = max(map(len, headers + [cell for values in cells.values() for cell in values]))
    lines = ['Per run'.ljust(width) + ''.join(f'  {header:>{column}}' for header in headers)]
    lines += [label.ljust(width) + ''.join(f'  {cell:>{column}}' for cell in cells[metric]) for label, metric, _ in rows]
    return lines


def format_summary(report):
    """summary.txt: one block per feature extractor (mean +/- sample std), then a per-run table."""
    summary, runs, settings, generated = report['summary'], report['runs'], report['settings'], report['generated']
    family_of = {metric: name for name, family in FAMILIES.items() for metric in family.metrics}
    source = Path(generated.get('checkpoint') or generated.get('path')).name
    status = report['status'] if report['status'] != 'running' else f'running ({len(runs)}/{settings["num_runs"]} runs)'
    images = generated.get('used') or settings['num_gen']
    lines = [f'Evaluation: {status}',
             f'Generated:  {source}; {len(runs)} run(s) x {images:,} images; mean +/- sample std (n-1)']
    if 'code' in report:  # absent from results written before the code identity was recorded
        code = report['code']
        changes = f' + {len(code["git_uncommitted"])} uncommitted change(s)' if code['git_uncommitted'] else ''
        lines.append(f'Code:       git {code["git_commit"] or "(not a checkout)"}{changes}; '
                     f'model code sha256 {code["repo_python_sha256"][:16]}')
    if 'hardware' in report:
        hardware = report['hardware']
        lines.append(f'Hardware:   {", ".join(hardware["gpus"])}; CUDA {hardware["cuda"]}, cuDNN {hardware["cudnn"]}; '
                     f'torch {report["versions"].get("torch")}')
    lines.append('')
    table = []
    for group, protocol, metrics in SUMMARY_GROUPS:
        if not any(metric in summary for metric, _ in metrics):
            continue
        lines.append(f'{group}  -  {protocol}')
        shown = set()
        for metric, label in metrics:
            if metric is None:
                lines.append(f'  {label:<10} {"-":>10}')
            elif metric in summary:
                stats, decimals = summary[metric], decimals_for(summary[metric])
                spread = '' if decimals is None else '+/- ' + format_value(stats['sample_std'], decimals)
                note = reference_note(report, metric, family_of[metric], shown)
                lines.append(f'  {label:<10} {format_value(stats["mean"], decimals):>10} {spread:<14} {note}'.rstrip())
                table.append((f'{group.split()[0]} {label}', metric, decimals))
        lines.append('')
    if len(runs) > 1:
        lines += per_run_table(runs, table) + ['']
    if 'nearest_neighbors' in report:
        nn = report['nearest_neighbors']
        lines.append(f'Nearest neighbours: {Path(nn["grid"]).name}; first {nn["samples"]} generated images (red border) '
                     f'with their top-{nn["k"]} DINOv2 matches in {Path(nn["reference"]["path"]).name}; '
                     f'mean top-1 cosine {nn["mean_top1_cosine"]:.4f}')
    lines.append('KID values are raw MMD^2 (not scaled by 100 or 1000). Full protocol and details: results.json')
    return '\n'.join(lines) + '\n'


def write_report(outdir, report):
    report['summary'] = summarize(report['runs'])
    atomic_json(outdir / 'results.json', report)
    (outdir / 'summary.txt').write_text(format_summary(report), encoding='utf-8')


def run(args):
    if not torch.cuda.is_available() or args.gpus > torch.cuda.device_count():
        raise RuntimeError(f'--gpus {args.gpus} requested; {torch.cuda.device_count()} CUDA device(s) visible.')
    device = torch.device('cuda', 0)  # metrics run here
    configure_precision()
    torch.set_num_threads(args.cpu_threads)
    families = [name for name, family in FAMILIES.items() if set(family.metrics) & set(args.metrics)]
    encoders = sorted({FAMILIES[name].encoder for name in families} | ({'dino'} if args.nearest_neighbors else set()))
    check_dependencies(families, args.metrics)
    outdir = Path(args.outdir or f'metrics-{time.strftime("%Y%m%d-%H%M%S")}-{os.getpid()}').resolve()
    if outdir.exists():
        raise FileExistsError(f'Choose a new --outdir to preserve existing results: {outdir}')
    if args.reference_cache:
        Path(args.reference_cache).mkdir(parents=True, exist_ok=True)
    outdir.mkdir(parents=True)
    started = time.monotonic()

    with WorkerPool(args, encoders) as pool, feature_folder(outdir) as folder:
        if args.checkpoint:
            generated_info, gen_pool = pool.info, args.num_gen
            generated_source = dict(kind='generate', total=args.num_gen)
        else:
            rows, generated_info = select_samples(args)
            gen_pool = generated_info['count']
            generated_source = dict(kind='rows', path=args.samples, rows=rows, total=len(rows))
        data = RGBDataset(args.data)
        references = prepare_references(args, families, data.identity())
        data.close()

        report = dict(
            status='running', metrics=list(args.metrics), generated=generated_info,
            protocols={name: FAMILIES[name].protocol for name in families},
            references={name: ref.describe() for name, ref in references.items()},
            encoders={name: ENCODERS[name][2] for name in encoders}, settings=vars(args), runs=[],
            code=code_identity(args.repo), python=sys.version.split()[0],
            # The noise is drawn on the CPU (Generator), so every GPU model generates the same images up to rounding;
            # GPU models can still round convolutions differently, as cuDNN picks per-architecture kernels.
            **environment(args))
        write_report(outdir, report)
        log(f'Output: {outdir}\nGenerated: {generated_info["kind"]}, {generated_source["total"]} images/run, '
            f'{args.num_runs} run(s) on {args.gpus} GPU(s)\nMetrics: {", ".join(args.metrics)}\nReferences: '
            + '; '.join(f'{n}={len(r.rows)} of {r.pool} ({r.rule})' for n, r in references.items()))

        extract_references(references, pool, folder, args)
        report['references'] = {name: ref.describe() for name, ref in references.items()}
        for run_index in range(args.num_runs):
            seed = args.seed + run_index
            log(f'Run {run_index + 1}/{args.num_runs}; seed={seed}')
            run_started = time.monotonic()
            keep = args.nearest_neighbors if run_index == 0 else 0
            generated = pool.extract(folder, 'generated', encoders, dict(generated_source, seed=seed, keep=keep))
            ctx = Context(args.metrics, seed, gen_pool, device)
            results, details = {}, {}
            for name in families:
                scored, info = FAMILIES[name].score(references[name], generated[FAMILIES[name].encoder], ctx)
                results.update(scored)
                details.update(info)
                log(f'  {name}: ' + '; '.join(f'{k}={v:.8g}' for k, v in scored.items()))
            if keep:
                report['nearest_neighbors'] = write_neighbors(outdir, folder, references['nearest_neighbors'],
                                                              generated['dino'], keep, device)
                log(f'  nearest_neighbors: grid -> {outdir / "nearest_neighbors.png"}')
            report['runs'].append(dict(seed=seed, results=results, details=details,
                                       elapsed_seconds=time.monotonic() - run_started))
            write_report(outdir, report)
            del generated
            gc.collect()
        for ref in references.values():
            ref.features, ref.derived = None, {}  # close memmaps into the scratch folder before it is deleted

    report.update(status='complete', elapsed_seconds=time.monotonic() - started)
    write_report(outdir, report)
    log((outdir / 'summary.txt').read_text())
    log(f'Full results and protocol: {outdir / "results.json"}')
    return report


# =====================================================================================================================
# Downloads
# =====================================================================================================================

def verify_reference(path, sha256, folder, expected):
    """A downloaded reference set must be the file the paper used, holding the images it should."""
    found = file_hash(path)
    if found != sha256:
        raise RuntimeError(f'{path}: sha256 {found}, not the published {sha256}. Delete it and download it again '
                           '(a partial download or a quota page), or fetch it by hand.')
    reference = RGBDataset(Path(path) / folder)
    count = len(reference)
    reference.close()
    if count != expected:
        raise RuntimeError(f'{reference.path}: {count} images, not {expected}.')
    log(f'  {reference.path}: {count} images, sha256 checked')


def download(args):
    """Fetch the published reference sets for --datasets into --download and warm every model cache."""
    dest = Path(args.download).expanduser().resolve()
    dest.mkdir(parents=True, exist_ok=True)
    if 'imagenet256' in args.datasets:  # first, so that a missing login fails before the large downloads
        log('Caching the FLUX.2 VAE that the ImageNet checkpoints decode with. It is gated: accept the licence at '
            'https://huggingface.co/black-forest-labs/FLUX.2-dev, then log in with `hf auth login` (or set HF_TOKEN).')
        sys.path.insert(0, args.repo)
        importlib.import_module('training.encoders').load_flux2_vae()
    for dataset in args.datasets:
        for filename, transport, source, flag, folder, expected in REFERENCE_DOWNLOADS[dataset]:
            path = dest / filename
            if path.is_file() and path.stat().st_size > 0:
                log(f'Present: {path}')
            elif transport == 'gdrive':
                import gdown
                log(f'Downloading {filename} from the dgm-eval Drive folder...')
                if not gdown.download(id=source, output=str(path), resume=True):
                    raise RuntimeError(f'gdown could not fetch {filename}; download it by hand from the dgm-eval Drive folder.')
            else:
                log(f'Downloading {filename}...')
                torch.hub.download_url_to_file(source, str(path))
            verify_reference(path, REFERENCE_SHA256[filename], folder, expected)
    log('Caching model weights (DINOv2, CLIP ViT-B/32, Inception, VGG16, pytorch-fid Inception)...')
    torch.hub.load(DINOV2_HUB, 'dinov2_vitl14', trust_repo=True, skip_validation=True, verbose=False)
    detector_path(INCEPTION_URL)
    detector_path(VGG16_URL)
    from pytorch_fid.inception import InceptionV3
    InceptionV3([2])
    import clip
    clip.load('ViT-B/32', device='cpu')
    for dataset in args.datasets:
        log(f'{dataset}: evaluate with --protocol {dataset} --refs {dest}')


# =====================================================================================================================
# Command line
# =====================================================================================================================

def hub_file(url, local_files_only=False):
    """Local copy of a file on the Hugging Face Hub, given by its URL (https://huggingface.co/<owner>/<repo>/resolve/
    <revision>/<path>, or the /blob/ form a browser shows). It is downloaded into the Hub cache once; a private
    repository needs a login (hf auth login, or HF_TOKEN)."""
    match = re.fullmatch(r'https://huggingface\.co/([^/]+/[^/]+)/(?:resolve|blob)/([^/]+)/(.+)', url)
    if not match:
        raise ValueError(f'Not a Hugging Face file URL (https://huggingface.co/<owner>/<repo>/resolve/<revision>/<path>): {url}')
    from huggingface_hub import hf_hub_download
    repo, revision, path = match.groups()
    return hf_hub_download(repo, path, revision=revision, local_files_only=local_files_only)


def model_code(kernels):
    """The model code to load checkpoints with: this repository's root (CUDA kernels, the default) or, with
    --reference, R3GAN2-didactic (plain PyTorch: the paper's protocol). generate.py and evaluate_run.py choose the same way."""
    here = Path(__file__).resolve().parent
    return str(here if kernels else here / 'R3GAN2-didactic')


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_argument_group('generated images (exactly one)')
    source.add_argument('--checkpoint', help='R3GAN2 network pickle, or its Hugging Face URL; packed or single EMA.')
    source.add_argument('--samples', help='ZIP/folder/npz of generated images (one run).')

    reference = parser.add_argument_group('reference images')
    reference.add_argument('--data', help='Training images (ZIP/folder; dataset.json for a conditional G). '
                           'Default for every --*-real.')
    reference.add_argument('--fid-real', help='inception_fid reference (every image).')
    reference.add_argument('--adm-fid-real', help='adm_fid reference: an ADM batch npz (its stored mu/sigma); '
                           'default --pr-real.')
    reference.add_argument('--sfid-real', help='sfid reference: ADM npz (its mu_s/sigma_s) or images; default --pr-real.')
    reference.add_argument('--dino-real', help='dino_* reference, e.g. dgm-eval imagenet256.zip/imagenet256/train '
                           '(a folder inside the ZIP) or ffhq256.zip.')
    reference.add_argument('--clip-real', help='clip_* reference (every image).')
    reference.add_argument('--pr-real', help='precision/recall reference, e.g. VIRTUAL_imagenet256_labeled.npz.')
    reference.add_argument('--dino-num-real', type=int, default=DGM_NSAMPLE,
                           help='dgm-eval --nsample: images drawn from --dino-real, as Stein et al. (0 = every image).')
    reference.add_argument('--pr-num-real', type=int, default=0,
                           help='Random subset of --pr-real, the same for every --seed (0 = all); 10000 where no '
                                'ADM batch exists.')
    reference.add_argument('--vgg16-real', help='vgg16_* reference (first min(N, 200000) images).')
    reference.add_argument('--protocol', choices=list(REFERENCE_DOWNLOADS),
                           help="The paper's reference sets for this dataset (see above); fills the unset --*-real flags.")
    reference.add_argument('--refs', metavar='DIR', help='The folder --download fetched the reference sets into.')
    reference.add_argument('--reference-cache', metavar='DIR', help='Reuse reference features across invocations.')

    generator = parser.add_argument_group('generation (--checkpoint)')
    generator.add_argument('--reference', action='store_true', help='Run the plain PyTorch model with CPU noise: the '
                           'same images on every GPU (the paper\'s protocol). Default: the CUDA kernels, faster but '
                           'GPU-dependent.')
    generator.add_argument('--ema-std', type=float, help='EMA to evaluate when the checkpoint packs several.')
    generator.add_argument('--network-key', choices=['auto', 'ema', 'G_ema', 'G'], default='auto')
    generator.add_argument('--batch-gen', type=int, default=128, help='Generator block size; part of the sampling seed.')
    generator.add_argument('--num-runs', type=int, default=1, help='Independent seeds; mean +/- sample std.')
    generator.add_argument('--seed', type=int, default=0)
    generator.add_argument('--labels', choices=['balanced', 'uniform', 'dataset', 'stratified'], default='balanced',
                           help='Class labels: balanced (default, the paper\'s protocol): every class the same count, as '
                                'iMF, FACM, RAE, VAR and RAR sample; uniform: independently at random (ADM, DiT, EDM2); '
                                'dataset: a random training image\'s (StyleGAN); stratified: each class exactly its share '
                                'of the training set. Balanced and stratified are in random order.')

    common = parser.add_argument_group('evaluation')
    common.add_argument('--metrics', nargs='+', choices=METRICS,
                        help='Default: all (adm_fid only when there is an ADM batch to score against).')
    common.add_argument('--num-gen', type=int, default=50000, help='Generated images per run (cap for --samples).')
    common.add_argument('--gpus', type=int, default=1, help='GPUs to spread generation and feature extraction over.')
    common.add_argument('--batch-size', type=int, default=32, help='Feature extractor batch size.')
    common.add_argument('--cpu-threads', type=int, default=2)
    common.add_argument('--outdir', help='New output directory; default metrics-<time>-<pid>.')
    common.add_argument('--local-files-only', action='store_true',
                        help='Use cached model weights only (detectors, DINOv2, the FLUX.2 VAE); never download.')
    common.add_argument('--nearest-neighbors', type=int, default=0, metavar='N',
                        help=f'Grid of the first N generated images with their top-{NN_K} DINOv2 neighbours in --data.')

    setup = parser.add_argument_group('setup')
    setup.add_argument('--download', metavar='DIR', help='Download reference sets and weights into DIR, then exit.')
    setup.add_argument('--datasets', nargs='+', choices=list(REFERENCE_DOWNLOADS), default=list(REFERENCE_DOWNLOADS))
    setup.add_argument('--summarize', metavar='RESULTS_JSON',
                       help='Rewrite summary.txt from an existing results.json and print it, then exit.')

    args = parser.parse_args(argv)
    if args.local_files_only:  # huggingface_hub's own switch, read when it is first imported (by hub_file below)
        os.environ['HF_HUB_OFFLINE'] = '1'
    args.kernels = not args.reference
    args.repo = model_code(args.kernels)
    if args.download or args.summarize:
        return args
    if not args.data or bool(args.checkpoint) == bool(args.samples):
        parser.error('--data and exactly one of --checkpoint/--samples are required.')
    if args.samples and args.num_runs != 1:
        parser.error('--samples is a fixed image set: --num-runs must be 1.')
    if min(args.gpus, args.batch_gen, args.batch_size, args.cpu_threads, args.num_runs) < 1 or args.num_gen < 2:
        parser.error('--gpus, batch sizes, --cpu-threads and --num-runs must be positive; --num-gen at least 2.')
    if min(args.pr_num_real, args.dino_num_real, args.seed) < 0 or not 0 <= args.nearest_neighbors <= args.num_gen:
        parser.error('--pr-num-real, --dino-num-real and --seed must be non-negative; --nearest-neighbors between 0 and --num-gen.')
    if args.ema_std is not None and not (math.isfinite(args.ema_std) and args.ema_std > 0):
        parser.error('--ema-std must be finite and positive.')
    requested, args.metrics = args.metrics, tuple(m for m in METRICS if m in (args.metrics or METRICS))
    if args.protocol:
        if REFERENCE_DOWNLOADS[args.protocol] and not args.refs:
            parser.error(f'--protocol {args.protocol} needs --refs, the folder --download fetched its reference sets into.')
        for filename, _, _, flag, folder, _ in REFERENCE_DOWNLOADS[args.protocol]:
            name = flag.replace('-', '_')
            setattr(args, name, getattr(args, name) or str(Path(args.refs, filename, folder)))
        for name, value in PROTOCOL_SETTINGS[args.protocol].items():
            setattr(args, name, getattr(args, name) or value)
    args.checkpoint_url = None  # recorded in results.json when --checkpoint names a Hugging Face file
    if args.checkpoint and args.checkpoint.startswith('https://'):
        try:
            args.checkpoint_url, args.checkpoint = args.checkpoint, hub_file(args.checkpoint, args.local_files_only)
        except ValueError as error:
            parser.error(str(error))
    for name in ('checkpoint', 'samples', 'data', 'fid_real', 'adm_fid_real', 'sfid_real', 'dino_real', 'clip_real',
                 'pr_real', 'vgg16_real', 'repo'):
        value = getattr(args, name)
        if value:
            value = str(Path(value).expanduser().resolve())
            if not Path(value).exists() and not zip_folder(value)[0]:
                parser.error(f'--{name.replace("_", "-")} does not exist: {value}')
            setattr(args, name, value)
    for name in ('fid_real', 'dino_real', 'clip_real', 'pr_real', 'vgg16_real'):
        setattr(args, name, getattr(args, name) or args.data)
    args.sfid_real = args.sfid_real or args.pr_real
    args.adm_fid_real = args.adm_fid_real or args.pr_real
    if not args.adm_fid_real.endswith('.npz'):
        if requested and 'adm_fid' in requested:
            parser.error('adm_fid needs an ADM batch (.npz with mu/sigma) as --adm-fid-real or --pr-real.')
        args.metrics = tuple(m for m in args.metrics if m != 'adm_fid')
    if args.fid_real.endswith('.npz') and 'inception_kid' in args.metrics:
        parser.error("inception_kid needs reference images; an ADM .npz as --fid-real gives FID statistics only.")
    if args.reference_cache:
        args.reference_cache = str(Path(args.reference_cache).expanduser().resolve())
    return args


if __name__ == '__main__':
    arguments = parse_args()
    if arguments.summarize:
        results = Path(arguments.summarize)
        text = format_summary(json.loads(results.read_text(encoding='utf-8')))
        (results.parent / 'summary.txt').write_text(text, encoding='utf-8')
        print(text, end='')
    elif arguments.download:
        download(arguments)
    else:
        run(arguments)
