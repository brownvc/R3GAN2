# Data

How the datasets behind R3GAN2's models and evaluation were made, and how to rebuild them and check that yours
match ours. `prepare_data.py` builds each one; its docstring gives every recipe in full. Each output gets a record
beside it (`<output>.json`) of how, when and with which library versions it was made, and whether it is ours.

```
python prepare_data.py imagenet256              # img256.zip: evaluation set and reference images
python prepare_data.py imagenet256 --latents    # + img256-flux2-mirror.zip and imagenet_stats.npz, for training
python prepare_data.py ffhq256
python prepare_data.py cifar10
python prepare_data.py --verify datasets/img256.zip
```

Evaluating the released models needs only the pixel datasets. Training needs the ImageNet latents too.

**Disk.** Kaggle's ImageNet archive is about 167 GB and is read without extracting. The latent zip is about 670 GB
(2,562,334 float32 arrays of 64×32×32). `--mmap` writes the same again as one array, and while converting briefly
needs a third copy, so allow about 2 TB for `--latents --mmap`. The encoding check in [`analysis/`](analysis/README.md)
reads either form, so `--latents` alone is enough for it.

## How ours were made

### ImageNet 256×256

1. **Raw images.** Kaggle's ILSVRC2012 archive (competition `imagenet-object-localization-challenge`), as
   [EDM2's README](https://github.com/NVlabs/edm2#preparing-datasets) directs.
2. **`img256.zip`**, converted on 19 October 2025 with Pillow 11.3.0.
   - The tool was EDM2's `dataset_tool.py convert --resolution=256x256 --transform=center-crop-dhariwal`, unchanged
     since EDM2's first commit (`d8299d3`).
   - That crop is ADM's `center_crop_arr`: halve with a box filter while the short side is at least 512, resize the
     short side to 256 (bicubic), then crop the centre.
   - The labels are the class folders, in sorted order. `prepare_data.py` copies this crop verbatim.
3. **`img256-flux2-mirror.zip`**, encoded early in 2026.
   - **Contents:** for every image and its horizontal flip, the FLUX.2 VAE's posterior mean and standard deviation, as
     one `64×32×32` float32 array.
   - **Order:** image *i* is stored at index 2*i* and its flip at 2*i*+1, with the same label, giving 2,562,334 latents.
     Training samples `mean + std · noise` from each, and runs with `--mirror=0` because the flips are already in the
     data.
   - **The VAE:** `black-forest-labs/FLUX.2-dev`. Its weights (sha256 `d64f3a68…c4b5`) are identical in every revision
     of that repository; the code pins revision `26afe3a`.
   - **Statistics:** `imagenet_stats.npz` holds the latents' per-channel statistics, which normalise them for training.
4. **The memory map.** From 9 May 2026 training read the same latents as a memory-mapped array, which
   `prepare_data.py --mmap` also builds.
5. **Training.** The ImageNet models S, M and L were trained on these latents with `--mirror=0 --cond=1` (the flips
   are already in the data). With this repository's `train.py`, the [README](README.md#training) gives the commands,
   with the presets `ImageNet-S`, `ImageNet-M` and `ImageNet-L`.

### FFHQ 256×256

`ffhq-256x256.zip`, built on 26 October 2022 for R3GAN, holds 70,000 images, unlabelled. StyleGAN's `dataset_tool.py
--resolution=256x256` (a Lanczos resize) made it from NVIDIA's [FFHQ](https://github.com/NVlabs/ffhq-dataset)
`images1024x1024`.

### CIFAR-10

`cifar10.zip`, built on 19 August 2023 for R3GAN, holds the 50,000 training images with their labels. StyleGAN's
`dataset_tool.py` made it from `cifar-10-python.tar.gz`. **A rebuild with `prepare_data.py cifar10` reproduces it
exactly** (checked on 3 November 2026, with Pillow 12.2.0).

## Is your copy ours?

`prepare_data.py` compares each pixel dataset with ours, by the fingerprint `evaluate_checkpoint.py` records in
every `results.json`: a hash of each image's name, size and CRC.

| Dataset | Images | Fingerprint (`image_manifest_sha256`) |
|---|---|---|
| `img256.zip` | 1,281,167 | `aaa86f373d390ab0a74add0c71adf184a51c7cda0e3f3e2fe79397db276248b8` |
| `ffhq-256x256.zip` | 70,000 | `14985e3da154fdce37c0752f7c730de68321c7a1795c5c335f7f2052021e5b4a` |
| `cifar10.zip` | 50,000 | `ff598e6ba6c4083d6f8d82d89a9087c08fc306349b7e1d5878fc9d6ee8e10bb7` |

**ImageNet rebuilds may differ slightly.** JPEG decoders and Pillow's resampling change between versions, so the
same recipe can give slightly different pixels. Our `img256.zip` against ADM's 2021 reference batch
(`VIRTUAL_imagenet256_labeled.npz`) shows how much:
- **Geometry:** both have the same crop and framing.
- **Most images:** 71% agree to within 4/255 per pixel.
- **The rest:** 29% differ by 4–16/255, consistent with one-pixel resampling offsets.
- **Inception statistics:** the Fréchet distance between ADM's published statistics and ours is 0.104.

The paper's ImageNet FID is computed against ADM's published statistics, not against `img256.zip`, so a rebuilt
`img256.zip` does not change it.

## Evaluation references

`python evaluate_checkpoint.py --download refs/` fetches every published file below. Each paper result then needs
only `--protocol <dataset> --refs refs/`. Class-conditional models are sampled with every class equally often: 50 per
class on ImageNet (`--labels balanced`, the default) and 5,000 per class on CIFAR-10 (the paper's runs used
`--labels stratified`, which follows the training labels and also gives 5,000 per class). `reproduce.py` passes each
model's rule.

| Metrics | ImageNet | FFHQ | CIFAR-10 |
|---|---|---|---|
| FID in the paper | `adm_fid`: ADM's statistics in `VIRTUAL_imagenet256_labeled.npz` | `inception_fid`: every image of `ffhq-256x256.zip` | `inception_fid`: every image of `cifar10.zip` |
| `inception_fid` | every image of `img256.zip` | as above | as above |
| Inception KID | 1M random images of `img256.zip` | every image | every image |
| VGG16 precision/recall | 200k random images of `img256.zip` | every image | every image |
| ADM precision/recall, Inception density/coverage | ADM's `VIRTUAL_imagenet256_labeled.npz` (10k; sha256 `b3273271…0758`) | a fixed random 10k of the training images | a fixed random 10k |
| DINOv2 metrics (Stein et al.) | dgm-eval's `imagenet256.zip/imagenet256/train`, 50k random | dgm-eval's `ffhq256.zip`, 50k random | every image |

| Model | Source | Pin |
|---|---|---|
| Inception-v3 | NVIDIA's `inception-2015-12-05.pkl` (StyleGAN3) | sha256 `a31bd1d4…94f7` |
| VGG16 | NVIDIA's `vgg16.pkl` (StyleGAN3) | sha256 `8e3c480b…3c80` |
| DINOv2 ViT-L/14 | `facebookresearch/dinov2` via torch.hub | code commit `7764ea0`; weights sha256 `d5383ea8…f428` |
| FLUX.2 VAE (ImageNet decoding) | `black-forest-labs/FLUX.2-dev`, gated: accept its licence, then `hf auth login` | revision `26afe3a` |

## The paper's software versions

The paper's evaluations ran with torch 2.10.0+cu128 (cuDNN 9.10), diffusers 0.37.0 and Pillow 11.3.0; each
`results.json` records the versions and the GPU it ran on. `requirements.txt` pins the newer versions the release was
tested with (torch 2.11, cuDNN 9.19, diffusers 0.38). With `--reference` the generator's output was identical under
both on the same GPU, but the FLUX.2 decoder rounds a few pixels per ImageNet image differently (by 1/255), and so
does a different GPU model. A rerun can therefore differ from the paper in the last digits. In the appendix's attack
table, where accuracy is over 512 images, one image is 0.2 points.
