# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

"""Is the discriminator a good classifier?

Two measurements on 50,000 ImageNet validation images, for the released S, M and L discriminators:
  highest-score label   the label D scores highest, used as a class prediction (no training)
  linear probe          logistic regression on D's middle-stage features (16x16), trained on 100 training images
                        per class; for comparison, the same probe on an untrained discriminator, the FLUX.2 latents,
                        a supervised ResNet-50 and self-supervised DINOv2

  python -m analysis.classifier --val-tar ILSVRC2012_img_val.tar --devkit ILSVRC2012_devkit_t12.tar.gz \
      --train img256.zip --discriminators S=S-D.pkl M=M-D.pkl L=L-D.pkl --features features --out results
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from analysis import features, images, metrics

# (features file, array) of each linear probe the paper reports: D's middle stage; the untrained D's head, which is
# its best layer; one feature vector for the other networks.
PROBES = [('d-s', 'stage2'), ('d-m', 'stage2'), ('d-l', 'stage2'), ('d-rand', 'head'), ('latents', 'feat'),
          ('resnet50', 'feat'), ('dinov2_s', 'feat')]


def compute_features(args, device):
    """D's scores and features, and the comparison networks' features, of the validation images and the training
    subset, saved in --features/val and --features/train-sub."""
    extractors = [features.discriminator(f'd-{size.lower()}', path, device) for size, path in args.discriminators]
    extractors += [features.random_discriminator(device), features.flux_latents(), features.dinov2_small(device),
                   features.resnet50(device)]
    encoder = features.make_encoder(device=device)
    features.extract(images.imagenet_val(args.val_tar, args.devkit), extractors, args.features / 'val', encoder, device)
    features.extract(images.training_subset(args.train), extractors, args.features / 'train-sub', encoder, device)


def highest_score_accuracy(val):
    """Top-1 accuracy of the label D scores highest."""
    scores = features.class_scores(torch.from_numpy(val['head'].astype(np.float32)), torch.from_numpy(val['embeddings']))
    return metrics.top1_accuracy(scores.numpy(), val['labels'])


def probe_accuracy(train, val, key):
    return metrics.linear_probe(train[key].astype(np.float32), train['labels'], val[key].astype(np.float32), val['labels'])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--val-tar', required=True)
    parser.add_argument('--devkit', required=True)
    parser.add_argument('--train', required=True, help='img256.zip')
    parser.add_argument('--discriminators', nargs=3, required=True, type=lambda s: tuple(s.split('=', 1)),
                        metavar='SIZE=D.pkl', help='exactly S=..., M=..., L=... (the files are named d-s, d-m, d-l)')
    parser.add_argument('--features', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()

    compute_features(args, torch.device('cuda'))
    load = lambda source, name: features.load_features(args.features / source, name)
    results = dict(highest_score_top1={f'd-{size.lower()}': highest_score_accuracy(load('val', f'd-{size.lower()}'))
                                       for size, _ in args.discriminators},
                   probe_top1={f'{name}/{key}': probe_accuracy(load('train-sub', name), load('val', name), key)
                               for name, key in PROBES})
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'classifier.json').write_text(json.dumps(results, indent=1))
    for kind, values in results.items():
        for name, value in values.items():
            print(f'{kind:20s} {name:16s} {100 * value:.1f}%')


if __name__ == '__main__':
    main()
