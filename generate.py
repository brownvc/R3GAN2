#!/usr/bin/env python3
# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

"""Generate images, or the generator's raw outputs, from an R3GAN2 checkpoint.

  python generate.py --checkpoint r3gan2-imagenet256-s-3111325-G-ema0.085.pkl --seeds 0-15 --outdir out
  python generate.py --checkpoint r3gan2-imagenet256-s-3111325-G-ema0.085.pkl --seeds 0-7 --class 207 --outdir out
  python generate.py --checkpoint r3gan2-imagenet256-s-3111325-G-ema0.085.pkl --seeds 0-99 --latents --outdir latents

Each seed is generated on its own, so its output depends only on the seed (and --class), not on the other seeds
requested. A conditional model without --class takes each seed's class from the seed. Loading, EMA selection and
decoding come from evaluate_checkpoint.py, so any checkpoint it evaluates can be sampled here. By default the model
runs as CUDA kernels (fast; the images depend on the GPU model); --reference runs the plain PyTorch model with CPU
noise, so a seed gives the same image on every GPU.
"""

import argparse
from pathlib import Path
import random

import numpy as np
from PIL import Image
import torch

import evaluate_checkpoint as ev


def parse_seeds(text):
    """'0-3,7' -> [0, 1, 2, 3, 7]"""
    seeds = []
    for part in text.split(','):
        first, _, last = part.partition('-')
        seeds += range(int(first), int(last or first) + 1)
    return seeds


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--checkpoint', required=True, help='R3GAN2 network pickle.')
    parser.add_argument('--seeds', type=parse_seeds, default='0-15', help='Seeds, e.g. 0-15 or 1,5,9 (default: 0-15).')
    parser.add_argument('--class', dest='class_idx', type=int, help='Class of a conditional model (default: from each seed).')
    parser.add_argument('--outdir', required=True, help='Output directory.')
    parser.add_argument('--latents', action='store_true',
                        help="Save the generator's raw output (float32 CxHxW .npy) instead of a decoded PNG; for ImageNet "
                             'these are normalized FLUX.2 latents, and the VAE is not loaded.')
    parser.add_argument('--ema-std', type=float, help='EMA to use when the checkpoint packs several.')
    parser.add_argument('--network-key', choices=['auto', 'ema', 'G_ema', 'G'], default='auto')
    parser.add_argument('--reference', action='store_true', help='Plain PyTorch with CPU noise: the same images on every GPU (slower).')
    parser.add_argument('--gpu', type=int, default=0)
    args = parser.parse_args()

    device = torch.device('cuda', args.gpu)
    ev.configure_precision()
    args.kernels = not args.reference
    ev.use_model_code(args.kernels)
    with open(args.checkpoint, 'rb') as stream:
        data = ev.CPUUnpickler(stream).load()
    G, selection = ev.select_generator(data, args.ema_std, args.network_key)
    G = G.to(device)
    if args.kernels:
        ev.install_generator_kernels(G)
    decoder = None if args.latents else ev.make_decoder(data.get('encoder_kwargs'))
    if args.class_idx is not None and not 0 <= args.class_idx < G.c_dim:
        parser.error(f'--class must be in 0-{G.c_dim - 1}.' if G.c_dim else 'This model is unconditional; omit --class.')
    print(f'Loaded {args.checkpoint} ({selection["network_key"]}, EMA std {selection["ema_std"]}).')

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        # Independent streams per seed (named as in evaluate_checkpoint.py): z, class and the generator's noise.
        z = torch.randn([1, G.z_dim], generator=torch.Generator().manual_seed(ev.seed_for(seed, 'gen-z'))).to(device)
        c = torch.zeros([1, G.c_dim], device=device)
        name = f'seed{seed:04d}'
        if G.c_dim:
            label = args.class_idx if args.class_idx is not None else random.Random(ev.seed_for(seed, 'gen-class')).randrange(G.c_dim)
            c[0, label] = 1
            name += f'-class{label}'
        with torch.no_grad(), ev.seeded(ev.seed_for(seed, 'gen-noise'), device):
            out = ev.run_generator(G, z, c) if args.kernels else G(z, c)  # kernels: even batch, see run_generator
            if args.latents:
                np.save(outdir / f'{name}.npy', out[0].float().cpu().numpy())
            else:
                Image.fromarray(decoder.decode(out)[0].permute(1, 2, 0).cpu().numpy()).save(outdir / f'{name}.png')
        print(f'{name}{".npy" if args.latents else ".png"}')


if __name__ == '__main__':
    main()
