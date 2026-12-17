# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

"""Do magnitude-preserving layers make the discriminator robust to adversarial attacks?

Each released discriminator separates 256 ImageNet validation images (real) from 256 of its own model's samples
(generated) by its own-label score, at the threshold halfway between the two groups' median scores. We then perturb
the images by at most eps per pixel (on the 0-255 scale) and measure how often it still tells them apart:
  attack   projected gradient descent through the FLUX.2 encoder, pushing real images' scores down and generated
           images' scores up (20 steps of eps/4 from a random start)
  random   a random +-eps on every pixel, the same size of change without the attack
Accuracy = 100 - the mean of the two error rates; 50 is chance. The random starts and signs come from one seeded
random number generator on the CPU, so the results are the same on every GPU model.

  python -m analysis.robustness --val-tar ILSVRC2012_img_val.tar --devkit ILSVRC2012_devkit_t12.tar.gz \
      --models S=S-G.pkl,S-D.pkl M=M-G.pkl,M-D.pkl L=L-G.pkl,L-D.pkl --work work --out results
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from analysis import features, images

# Every eps is attacked, though the paper prints three: each draws from the one random number generator in turn, so
# the printed results depend on all of them being run, in this order, for the models in the order S, M, L.
EPS = [0.5, 1, 2, 4, 8]
SIZES = ['S', 'M', 'L']
STEPS = 20
BATCH = 8
IMAGES = 256


def score_function(D, embeddings, encoder):
    """Pixels (float NCHW, 0-255) and labels -> D's own-label score, through the FLUX.2 encoder's posterior mean (no
    posterior noise, so the score is a deterministic function of the pixels)."""
    def score(pixels, labels):
        mean = encoder.encode_pixels(pixels).chunk(2, dim=1)[0]
        head = features.d_features(D, features.final_latents(encoder, mean))['head']
        return features.class_scores(head, embeddings)[torch.arange(len(labels), device=labels.device), labels]
    return score


def batched_scores(score, pixels, labels):
    with torch.no_grad():
        return torch.cat([score(pixels[i:i + BATCH], labels[i:i + BATCH]) for i in range(0, len(pixels), BATCH)])


def pgd(score, pixels, labels, eps, direction, rng):
    """The images after the attack: per batch, a uniform random start in [-eps, eps] (from `rng`, on the CPU), then
    STEPS steps of eps/4 along the sign of the score's gradient (direction -1 lowers the score, +1 raises it), kept
    within eps and 0-255."""
    attacked = []
    for i in range(0, len(pixels), BATCH):
        x, y = pixels[i:i + BATCH], labels[i:i + BATCH]
        delta = (torch.rand(x.shape, generator=rng) * 2 - 1).to(x.device) * eps
        for _ in range(STEPS):
            delta.requires_grad_(True)
            gradient, = torch.autograd.grad(score((x + delta).clamp(0, 255), y).sum(), delta)
            delta = (delta.detach() + direction * eps / 4 * gradient.sign()).clamp(-eps, eps)
        attacked.append((x + delta).clamp(0, 255))
    return torch.cat(attacked)


def random_sign(pixels, eps, rng):
    signs = torch.sign(torch.randn(pixels.shape, generator=rng)).to(pixels.device)
    return (pixels + eps * signs).clamp(0, 255)


def accuracy(real_scores, generated_scores, threshold):
    """Real-fake accuracy in percent: 100 - mean of the two error rates (an image is wrong once its score is on the
    other side of the threshold)."""
    errors = ((real_scores < threshold).float().mean() + (generated_scores > threshold).float().mean()) / 2
    return float(100 * (1 - errors))


def evaluate(D, encoder, real, real_labels, generated, generated_labels, rng):
    score = score_function(D, features.class_embeddings(D), encoder)
    real_scores = batched_scores(score, real, real_labels)
    generated_scores = batched_scores(score, generated, generated_labels)
    threshold = float((real_scores.median() + generated_scores.median()) / 2)  # torch.median: the lower middle value
    result = dict(clean=accuracy(real_scores, generated_scores, threshold), attack={}, random={})
    for eps in EPS:
        attacked_real = batched_scores(score, pgd(score, real, real_labels, eps, -1, rng), real_labels)
        attacked_generated = batched_scores(score, pgd(score, generated, generated_labels, eps, +1, rng),
                                            generated_labels)
        noisy_real = batched_scores(score, random_sign(real, eps, rng), real_labels)
        noisy_generated = batched_scores(score, random_sign(generated, eps, rng), generated_labels)
        result['attack'][eps] = accuracy(attacked_real, attacked_generated, threshold)
        result['random'][eps] = accuracy(noisy_real, noisy_generated, threshold)
    return result


def parse_models(specs):
    """['S=G.pkl,D.pkl', ...] -> {size: [G file, D file]} in the order S, M, L, whatever the order given."""
    models = {size: paths.split(',') for size, paths in (spec.split('=', 1) for spec in specs)}
    if not set(models) <= set(SIZES):
        raise ValueError(f'--models takes the sizes S, M, L; got {", ".join(models)}')
    return {size: models[size] for size in SIZES if size in models}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--val-tar', required=True)
    parser.add_argument('--devkit', required=True)
    parser.add_argument('--models', nargs='+', required=True, metavar='SIZE=G.pkl,D.pkl',
                        help='S, M and L (the paper\'s numbers need all three: one random number generator serves '
                             'them in turn)')
    parser.add_argument('--work', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    try:
        models = parse_models(args.models)
    except ValueError as error:
        parser.error(str(error))
    device = torch.device('cuda')

    for size, (generator_file, _) in models.items():  # each model's own samples
        images.generated_samples(generator_file, IMAGES, images.SAMPLE_SEED, args.work / f'attack-samples-{size}',
                                 device)
    rng = torch.Generator().manual_seed(0)  # every random start and sign, for all models in turn
    encoder = features.make_encoder(device=device)
    as_tensor = lambda batch: torch.from_numpy(np.asarray(batch.images)).permute(0, 3, 1, 2).float().to(device)
    val = next(images.imagenet_val(args.val_tar, args.devkit, n=IMAGES, batch=IMAGES))
    real, real_labels = as_tensor(val), torch.as_tensor(val.labels, device=device)
    results = {}
    for size, (_, discriminator) in models.items():
        samples = next(images.samples(args.work / f'attack-samples-{size}', batch=IMAGES))
        results[size] = evaluate(features.load_discriminator(discriminator, device), encoder, real, real_labels,
                                 as_tensor(samples), torch.as_tensor(samples.labels, device=device), rng)
        print(size, json.dumps(results[size]), flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'robustness.json').write_text(json.dumps(results, indent=1))


if __name__ == '__main__':
    main()
