# R3GAN2-didactic

The plain PyTorch implementation of R3GAN2: the same model and training recipe as the repository root, written to
follow the paper, with autograd gradient penalties and no custom CUDA kernels. It runs on any CUDA GPU that PyTorch
supports, and is the place to read, modify or ablate the method. The root implementation trains the same models 14×
to 60× faster on the GPUs its kernels support (see the [main README](../README.md)).

| File | |
|---|---|
| [`R3GAN2/MagnitudePreservingLayers.py`](R3GAN2/MagnitudePreservingLayers.py) | magnitude-preserving layers: forced weight normalization, weight centering, MP-LReLU, bounded residual gains |
| [`R3GAN2/Networks.py`](R3GAN2/Networks.py) | the generator and discriminator |
| [`R3GAN2/Resamplers.py`](R3GAN2/Resamplers.py) | up- and downsampling |
| [`R3GAN2/Trainer.py`](R3GAN2/Trainer.py) | the relativistic GAN loss and its gradient penalty |
| [`train.py`](train.py), [`training/`](training/) | training, with the paper's settings built into `--preset` |

## Training

From this folder, with the same command-line options and presets as the root's `train.py`:

```bash
cd R3GAN2-didactic
python train.py --outdir=runs --data=../datasets/img256-flux2-mirror.zip \
    --latent-stats=imagenet_stats.npz --preset=ImageNet-S \
    --gpus=4 --batch=4096 --cond=1 --mirror=0 --kimg=3000000
```

The two implementations share the parameter layout, optimizer state and snapshot format, so a run can be resumed with
either one (their arithmetic differs, FP32 here and BF16 at the root, so the exact trajectory changes).
[`DATA.md`](../DATA.md) describes the datasets and how `prepare_data.py` builds them.

## Sampling and evaluation

The sampling and evaluation scripts live at the repository root. With `--reference` they load the models with this
folder's code and draw the generator's noise on the CPU, as the paper's numbers were measured:

```bash
cd ..
python generate.py --checkpoint r3gan2-imagenet256-s-3111325-G-ema0.085.pkl --seeds 0-15 --reference --outdir out
```

## Licence

As described in the repository's [`LICENSE`](../LICENSE): each file's header names its licence.
