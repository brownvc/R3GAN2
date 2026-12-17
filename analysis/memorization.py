# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

"""Does R3GAN2 memorize its training set?

Two questions, three steps:
  check-encoding  do our re-encoded training images match the latents the models were trained on? If not, a gap
                  between training and validation images could come from preprocessing rather than memorization.
  discriminator   does D score its training images above unseen validation images? AUROC of its own-label score,
                  100 training images per class against the 50,000 validation images (features from classifier.py).
  generator       does the generator copy training images? Each of 50,000 samples is compared with its most similar
                  training image (cosine of SSCD copy-detection features; DINOv3 for similarity of content); the
                  50,000 validation images, never trained on, are the baseline.

  python -m analysis.memorization check-encoding --train img256.zip --latents img256-flux2-mmap --out results
  python -m analysis.memorization discriminator --features features --check results/encoding_check.json --out results
  python -m analysis.memorization generator --checkpoint G.pkl --name S --train img256.zip \
      --val-tar ILSVRC2012_img_val.tar --devkit ILSVRC2012_devkit_t12.tar.gz --work work --out results
"""

import argparse
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import evaluate_checkpoint
from analysis import features, images, metrics

ENCODING_TOLERANCE = 0.005  # mean |difference| of the posterior means, as a fraction of the typical posterior std


# ---------------------------------------------------------------------------------------------------- check-encoding

def stored_latents(path, rows):
    """Rows of the training latents prepare_data.py made: an mmap folder (metadata.json) or the latent zip."""
    path = Path(path)
    if path.is_dir():
        meta = json.loads((path / 'metadata.json').read_text())
        array = np.memmap(path / meta['images'], dtype=meta['dtype'], mode='r', shape=tuple(meta['shape']))
        return np.stack([array[r] for r in rows])
    with zipfile.ZipFile(path) as z:
        names = sorted(n for n in z.namelist() if n.endswith('.npy'))
        return np.stack([np.load(io.BytesIO(z.read(names[r]))) for r in rows])


def check_encoding(train_zip, latents_path, device):
    """Re-encode one training image per class and compare with its stored latents (row 2 * id: each image is stored
    followed by its mirror image). Strict FP32, so the ratio measures preprocessing, not the GPU: TF32 alone gave 0.0055
    on an RTX 3090 against 0.0018 without it."""
    ids = images.training_subset_ids(train_zip)[::100]  # the subset is 100 per class, sorted: one image of each class
    encoder = features.make_encoder(device=device)
    with images.strict_precision():
        ours = np.concatenate([features.encode(encoder, torch.from_numpy(b.images).to(device)).cpu().numpy()
                               for b in images.training_by_id(train_zip, ids, batch=50)])
    stored = stored_latents(latents_path, 2 * ids)
    # Channels 0-31 are the posterior mean, 32-63 its std.
    ratio = float(np.abs(ours[:, :32] - stored[:, :32]).mean() / np.median(stored[:, 32:]))
    return dict(images=len(ids), ratio=ratio, passed=ratio < ENCODING_TOLERANCE)


# ---------------------------------------------------------------------------------------------------- discriminator

def discriminator_auroc(features_dir, check_file):
    """AUROC of each released discriminator's score, training subset against validation images."""
    check_file = Path(check_file)
    if not check_file.is_file() or not json.loads(check_file.read_text()).get('passed'):
        sys.exit(f'{check_file}: the encoding check has not passed, so a training/validation gap could come from '
                 'preprocessing. Run `memorization check-encoding` first.')
    load = lambda source, name: features.load_features(Path(features_dir) / source, name)['score']
    return {name: metrics.auroc(load('train-sub', name), load('val', name)) for name in ('d-s', 'd-m', 'd-l')}


# ---------------------------------------------------------------------------------------------------- generator

def nearest_summary(sims):
    """What the paper reports of each image's similarity to its nearest training image."""
    top = sims[:, 0]
    return dict(max=float(top.max()), median=float(np.median(top)), above_0_5=float((top > 0.5).mean()),
                above_0_9=float((top > 0.9).mean()))


def closest_grid(queries, rows, train_zip, path):
    """Each query image (uint8 arrays) next to its three nearest training images (rows of the nearest search)."""
    names = images.training_names(train_zip)
    with zipfile.ZipFile(train_zip) as z:
        neighbours = [[Image.open(io.BytesIO(z.read(names[r]))).convert('RGB') for r in found[:3]] for found in rows]
    evaluate_checkpoint.neighbor_grid([Image.fromarray(np.asarray(q)) for q in queries], neighbours, path)


def nearest_training_images(args, device):
    work = args.work
    samples_dir = work / f'samples-{args.name}'
    images.generated_samples(args.checkpoint, 50000, images.SAMPLE_SEED, samples_dir, device)
    extractors = [features.sscd(device), features.dinov3(device)]
    features.extract(images.samples(samples_dir, batch=256), extractors, samples_dir, device=device)
    features.extract(images.imagenet_val(args.val_tar, args.devkit, batch=256), extractors, work / 'val', device=device)
    features.extract(images.training_images(args.train), extractors, work / 'train', device=device)
    results = {}
    for name in ('sscd', 'dinov3'):
        index = torch.from_numpy(features.load_features(work / 'train', name)['feat']).to(device)
        for query, folder in (('samples', samples_dir), ('val', work / 'val')):
            sims, rows = metrics.nearest(index, torch.from_numpy(features.load_features(folder, name)['feat']).to(device))
            results[f'{name}/{query}'] = nearest_summary(sims)
            if name == 'sscd':  # the 24 closest pairs, to look at
                closest = np.argsort(-sims[:, 0])[:24]
                queries = (np.load(samples_dir / 'samples.npy', mmap_mode='r')[closest]
                           if query == 'samples' else images.imagenet_val_images(args.val_tar, closest))
                closest_grid(queries, rows[closest], args.train, args.out / f'closest-{query}-{args.name}.png')
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    steps = parser.add_subparsers(dest='step', required=True)
    check = steps.add_parser('check-encoding')
    check.add_argument('--train', required=True, help='img256.zip')
    check.add_argument('--latents', required=True, help='img256-flux2-mmap/ or img256-flux2-mirror.zip')
    d = steps.add_parser('discriminator')
    d.add_argument('--features', required=True, type=Path, help='the --features folder of classifier.py')
    d.add_argument('--check', required=True, type=Path)
    g = steps.add_parser('generator')
    for flag in ('--checkpoint', '--name', '--train', '--val-tar', '--devkit'):
        g.add_argument(flag, required=True)
    g.add_argument('--work', required=True, type=Path)
    for step in (check, d, g):
        step.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda')

    if args.step == 'check-encoding':
        result, filename = check_encoding(args.train, args.latents, device), 'encoding_check.json'
    elif args.step == 'discriminator':
        result, filename = discriminator_auroc(args.features, args.check), 'discriminator_auroc.json'
    else:
        result, filename = nearest_training_images(args, device), f'nearest_{args.name}.json'
    (args.out / filename).write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1))


if __name__ == '__main__':
    main()
