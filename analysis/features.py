# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

"""Features of images: what the discriminators, the FLUX.2 latents and four reference networks make of them.

An `Extractor` turns one batch into named arrays. It reads either the pixels or the batch's FLUX.2 latents; the
latents are what the ImageNet discriminators see. `extract` runs a list of extractors over a source's batches once
and saves one file per extractor, so each analysis afterwards reads saved features instead of recomputing them.
"""

import math
import os
from pathlib import Path
from typing import Callable, NamedTuple

import numpy as np
import torch
import torch.nn.functional as F

import evaluate_checkpoint

evaluate_checkpoint.use_model_code(False)  # the discriminators run as the plain PyTorch model code (R3GAN2-didactic)
import R3GAN2.Networks  # noqa: E402

REPO = Path(evaluate_checkpoint.__file__).resolve().parent
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
SSCD_URL = 'https://dl.fbaipublicfiles.com/sscd-copy-detection/sscd_disc_mixup.torchscript.pt'
SSCD_SHA256 = '9f26bd4c848cc19b73d2ae92eea6e04886f61a7b764ceb7a13aeee62e6a6db56'
DINOV3 = 'vit_large_patch16_dinov3.lvd1689m'  # timm's copy of the DINOv3 ViT-L/16 weights


class Extractor(NamedTuple):
    name: str
    input: str                                   # 'pixels' (uint8 NHWC) or 'latents' (final FLUX.2 latents)
    run: Callable                                # (images or latents on the device, Batch) -> {name: tensor}
    extra: dict = {}                             # arrays stored once per file, e.g. a discriminator's class embeddings


# ---------------------------------------------------------------------------------------------------- discriminators

def _frozen(module):
    return module.eval().requires_grad_(False).float()


def load_discriminator(path, device='cpu'):
    """The discriminator network in a checkpoint ('D' of a released D file or a training state)."""
    with open(path, 'rb') as f:
        return _frozen(evaluate_checkpoint.CPUUnpickler(f).load()['D'].Model).to(device)


def _build_discriminator(WidthPerStage, BlocksPerStage, ClassEmbeddingDimension, NumberOfClasses=1000, InputChannels=32,
                         FFNWidthRatio=2, ChannelsPerConvolutionGroup=32):
    return _frozen(R3GAN2.Networks.Discriminator(InputChannels, WidthPerStage, BlocksPerStage, FFNWidthRatio,
                                                 ChannelsPerConvolutionGroup, NumberOfClasses, ClassEmbeddingDimension))


def _random_discriminator():
    """An untrained discriminator of the ImageNet-S architecture. Its class embeddings are drawn at random: the
    model's own initialization gives every class the same embedding, so every label would score the same."""
    torch.manual_seed(0)
    D = _build_discriminator([512] * 3, [['FFN'] * 4] * 3, 512)
    weight = D.EmbeddingLayer.Weight.Weight
    weight.data.copy_(torch.randn(weight.shape, generator=torch.Generator().manual_seed(1)))
    return D


def class_embeddings(D):
    """[classes, dim]: the normalized embedding of each class, onto which D projects its head vector."""
    weight = D.EmbeddingLayer.Weight.Weight
    return D.EmbeddingLayer(torch.eye(weight.shape[0], device=weight.device, dtype=weight.dtype))


def class_scores(head, embeddings):
    """[N, classes]: D's score of each image for every label, as Discriminator.forward computes it for one label."""
    return head @ embeddings.T / math.sqrt(embeddings.shape[1])


def d_features(D, x):
    """Discriminator.forward step by step, keeping each stage's output averaged over positions, and the head vector."""
    out = {}
    x = D.ExtractionLayer(x)
    for i, (layer, transition) in enumerate(zip(D.MainLayers[:-1], D.TransitionLayers)):
        x, variance = layer(x)
        out[f'stage{i + 1}'] = x.mean(dim=(2, 3))
        x = transition(x, Gain=torch.rsqrt(variance))
    x, variance = D.MainLayers[-1](x)
    out[f'stage{len(D.MainLayers)}'] = x.mean(dim=(2, 3))
    out['head'] = D.Head(x, Gain=torch.rsqrt(variance))
    return out


def _discriminator_extractor(name, D):
    embeddings = class_embeddings(D)

    def run(latents, batch):
        with torch.no_grad():
            out = d_features(D, latents)
            labels = torch.as_tensor(batch.labels, device=latents.device)
            out['score'] = class_scores(out['head'], embeddings)[torch.arange(len(labels)), labels]  # own-label score
        return out
    return Extractor(name, 'latents', run, {'embeddings': embeddings.detach().cpu().numpy()})


def discriminator(name, path, device):
    return _discriminator_extractor(name, load_discriminator(path, device))


def random_discriminator(device):
    return _discriminator_extractor('d-rand', _random_discriminator().to(device))


# ---------------------------------------------------------------------------------------------------- FLUX.2 latents

def make_encoder(stats_path=REPO / 'imagenet_stats.npz', device='cuda'):
    """The FLUX.2 encoder the ImageNet models were trained with, its VAE loaded now so a missing login fails early."""
    from training.encoders import Flux2VAEEncoder
    stats = np.load(stats_path)
    encoder = Flux2VAEEncoder(raw_mean=stats['mean'].astype(np.float32).ravel().tolist(),
                              raw_std=stats['std'].astype(np.float32).ravel().tolist())
    try:
        encoder.init(device)
    except OSError as error:
        raise RuntimeError('Could not load the black-forest-labs/FLUX.2-dev VAE. It is gated: accept its licence at '
                           'https://huggingface.co/black-forest-labs/FLUX.2-dev, then log in with `hf auth login` '
                           'or set HF_TOKEN.') from error
    return encoder


def encode(encoder, pixels):
    """uint8 [N, H, W, 3] on the device -> raw latents [N, 64, h, w] (posterior mean and std), float32."""
    with torch.no_grad():
        return encoder.encode_pixels(pixels.permute(0, 3, 1, 2)).float()


def posterior_sample(raw, seeds, encoder):
    """Final latents, as Flux2VAEEncoder.encode_latents makes them, with each image's posterior noise drawn from its
    own seed on the CPU, so an image's latents do not depend on the batch it is in."""
    mean, std = raw.float().chunk(2, dim=1)
    noise = torch.stack([torch.randn(mean.shape[1:], generator=torch.Generator().manual_seed(int(s))) for s in seeds])
    return final_latents(encoder, mean + noise.to(mean.device) * std)


def final_latents(encoder, x):
    """A latent of the VAE (a posterior sample or mean) -> the normalized latent the models see: x * scale + bias."""
    scale = torch.as_tensor(np.asarray(encoder.scale, np.float32), device=x.device).reshape(1, -1, 1, 1)
    bias = torch.as_tensor(np.asarray(encoder.bias, np.float32), device=x.device).reshape(1, -1, 1, 1)
    return x * scale + bias


def flux_latents():
    """The latents themselves, averaged over 8x8 blocks to a 4x4 grid: 512 numbers per image."""
    return Extractor('latents', 'latents', lambda latents, batch: {'feat': F.adaptive_avg_pool2d(latents.float(), 4).flatten(1)})


# ---------------------------------------------------------------------------------------------------- reference networks

def _imagenet_input(pixels, size, mode):
    x = pixels.permute(0, 3, 1, 2).float() / 255
    x = F.interpolate(x, size=(size, size), mode=mode, antialias=True, align_corners=False)
    mean = torch.tensor(IMAGENET_MEAN, device=x.device).reshape(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=x.device).reshape(1, 3, 1, 1)
    return x, mean, std


def _backbone_extractor(name, model):
    def run(pixels, batch):
        x, mean, std = _imagenet_input(pixels, 224, 'bicubic')
        with torch.no_grad():
            return {'feat': model((x - mean) / std).float()}
    return Extractor(name, 'pixels', run)


def dinov2_small(device):
    """DINOv2 ViT-S/14 (self-supervised), its CLS feature."""
    model = torch.hub.load(evaluate_checkpoint.DINOV2_HUB, 'dinov2_vits14', trust_repo=True, skip_validation=True)
    return _backbone_extractor('dinov2_s', _frozen(model).to(device))


def resnet50(device):
    """ResNet-50 trained on ImageNet labels (torchvision's IMAGENET1K_V1), its pooled feature."""
    import torchvision
    model = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V1)
    model.fc = torch.nn.Identity()
    return _backbone_extractor('resnet50', _frozen(model).to(device))


def sscd(device):
    """SSCD (copy detection), its 512-number descriptor, L2-normalized."""
    path = Path(torch.hub.get_dir()) / 'sscd' / SSCD_URL.rsplit('/', 1)[1]
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(SSCD_URL, str(path), hash_prefix=SSCD_SHA256)  # refuses another file
    model = torch.jit.load(str(path)).to(device).eval()

    def run(pixels, batch):
        x, mean, std = _imagenet_input(pixels, 288, 'bilinear')
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16, enabled=x.is_cuda):
            out = model((x - mean) / std)
        return {'feat': F.normalize(out.float(), dim=1)}
    return Extractor('sscd', 'pixels', run)


def dinov3(device):
    """DINOv3 ViT-L/16 (self-supervised), its CLS token, L2-normalized."""
    import timm
    model = timm.create_model(DINOV3, pretrained=True, num_classes=0).to(device).eval()

    def run(pixels, batch):
        x, mean, std = _imagenet_input(pixels, 256, 'bicubic')
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16, enabled=x.is_cuda):
            out = model.forward_features((x.clamp(0, 1) - mean) / std)[:, 0]
        return {'feat': F.normalize(out.float(), dim=1)}
    return Extractor('dinov3', 'pixels', run)


# ---------------------------------------------------------------------------------------------------- extraction

def extract(batches, extractors, out_dir, encoder=None, device='cuda'):
    """Run the extractors over a source's batches and save out_dir/<name>.npz for each: ids, labels, its outputs
    (scores float32, features float16) and its per-model arrays. Extractors whose file exists (made by the same model)
    are skipped; a file is written only once complete, so an interrupted run leaves nothing to mistake for a result."""
    out_dir = Path(out_dir)
    todo = [e for e in extractors if not _cached(out_dir / f'{e.name}.npz', e)]
    if not todo:
        return
    parts, ids, labels = {e.name: {} for e in todo}, [], []
    for batch in batches:
        pixels = torch.from_numpy(np.asarray(batch.images)).to(device)
        latents = None
        if any(e.input == 'latents' for e in todo):
            latents = posterior_sample(encode(encoder, pixels), batch.seeds, encoder)
        for e in todo:
            for key, value in e.run(latents if e.input == 'latents' else pixels, batch).items():
                stored = np.float32 if key == 'score' else np.float16
                parts[e.name].setdefault(key, []).append(value.float().cpu().numpy().astype(stored))
        ids.append(batch.ids)
        labels.append(batch.labels if batch.labels is not None else np.full(len(batch.ids), -1))
    out_dir.mkdir(parents=True, exist_ok=True)
    for e in todo:
        arrays = {k: np.concatenate(v) for k, v in parts[e.name].items()}
        temporary = out_dir / f'{e.name}.incomplete.npz'
        np.savez(temporary, ids=np.concatenate(ids), labels=np.concatenate(labels), **arrays, **e.extra)
        os.replace(temporary, out_dir / f'{e.name}.npz')


def _cached(path, extractor):
    """Whether the extractor's features are saved at path. A file made by another model is refused: what an extractor
    stores once per file (a discriminator's class embeddings) identifies its model."""
    if not path.is_file():
        return False
    with np.load(path) as stored:
        for key, value in extractor.extra.items():
            same = key in stored and stored[key].shape == np.shape(value) and np.allclose(stored[key], value, atol=1e-4)
            if not same:
                raise ValueError(f'{path} was made by another model ({key} differs). Delete it to extract again.')
    return True


def load_features(out_dir, name):
    with np.load(Path(out_dir) / f'{name}.npz') as f:
        return {k: f[k] for k in f.files}
