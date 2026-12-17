#!/usr/bin/env python3
# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT AND CC-BY-NC-SA-4.0
# MIT, except center_crop_imagenet, which is EDM2's dataset_tool.py version of ADM's center_crop_arr
# (Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES, CC BY-NC-SA 4.0; see THIRD_PARTY_NOTICES.md).

"""Build the datasets of the R3GAN2 paper, recording where every file came from.

  python prepare_data.py imagenet256 [--latents [--mmap]]   ImageNet 256x256: 1,281,167 images, 1,000 classes
  python prepare_data.py ffhq256                              FFHQ 256x256: 70,000 images
  python prepare_data.py cifar10                              CIFAR-10 32x32: 50,000 images, 10 classes
  python prepare_data.py --verify datasets/img256.zip         Does this zip hold exactly the paper's images?

Recipes (how the paper's datasets were built; DATA.md says when)

  imagenet256  Source: Kaggle's ILSVRC2012 archive (competition imagenet-object-localization-challenge), as EDM2's
               README directs; its ILSVRC/Data/CLS-LOC/train folder, extracted or inside the archive. If absent and
               Kaggle's API is set up (accept the competition's rules; ~/.kaggle/kaggle.json), the archive (about
               167 GB) is downloaded into downloads/imagenet and read without extracting.
               Pixels: EDM2's --transform=center-crop-dhariwal, which is ADM's center_crop_arr: halve with a box
               filter while the short side is at least 512, resize the short side to 256 (bicubic), crop the
               centre. Labels: the class folders, in sorted order. -> img256.zip, the evaluation set and the
               reference images of inception_fid, KID and VGG16 precision/recall (the paper's ImageNet FID,
               adm_fid, uses ADM's published statistics instead).
               --latents: the FLUX.2 VAE's posterior mean and std (one 64x32x32 float32 array) of every image and of
               its horizontal flip: image i at index 2i, its flip at 2i+1, both with its label. So train with
               --mirror=0. -> img256-flux2-mirror.zip, and the latents' per-channel statistics -> imagenet_stats.npz
               (train.py --latent-stats).
               --mmap: the same latents as one memory-mapped array, which train.py reads faster -> img256-flux2-mmap/
  ffhq256      Source: NVIDIA's FFHQ images1024x1024 (https://github.com/NVlabs/ffhq-dataset, its download script).
               Pixels: Lanczos resize to 256x256 (StyleGAN's dataset_tool). No labels. -> ffhq-256x256.zip
  cifar10      Source: cifar-10-python.tar.gz, downloaded and MD5-checked if absent. Pixels: as stored, 32x32; the
               50,000 training images in batch order, with their labels (StyleGAN's dataset_tool). -> cifar10.zip

All zips use the StyleGAN/EDM layout: uncompressed PNGs (or .npy latents) named 00000/img00000000.png and so on,
with the labels in dataset.json.

Provenance. Every output gets a record beside it (<output>.json): the command, this code's identity, the library
versions that decide the pixels (Pillow and its JPEG library, numpy) or the latents (torch, diffusers, the VAE's
revision), the source's fingerprint (names and sizes), the output's fingerprint, and whether it is the paper's.
A finished output is skipped; an unfinished one is never touched (delete it to start again).

Verification. A pixel zip's fingerprint is the one evaluate_checkpoint.py records in results.json: each image's
name, size and CRC. A match means exactly the paper's images. JPEG decoders and Pillow's resampling change between
versions, so a rebuild from the same source can differ slightly: ours differs from ADM's 2021 ImageNet reference
batch by 4-16/255 per pixel in 29% of images (Frechet distance 0.104 between the two sets of Inception statistics).
To compare FIDs computed against a different reference, evaluate a model against both with evaluate_checkpoint.py.
"""

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import pickle
import shutil
import subprocess
import sys
import tarfile
import time
import zipfile

import numpy as np
import PIL.features
import PIL.Image

import evaluate_checkpoint as ec  # the fingerprints and provenance helpers results.json uses

HERE = Path(__file__).resolve().parent

# The paper's datasets: where the source is by default, how it becomes pixels, and the fingerprint of the result.
PAPER = {
    'imagenet256': dict(source='downloads/imagenet/ILSVRC/Data/CLS-LOC/train', pixels='img256.zip', resolution=256,
                        transform='center-crop-dhariwal', labels='folders', images=1281167,
                        manifest='aaa86f373d390ab0a74add0c71adf184a51c7cda0e3f3e2fe79397db276248b8',
                        latents='img256-flux2-mirror.zip', stats='imagenet_stats.npz', mmap='img256-flux2-mmap'),
    'ffhq256': dict(source='downloads/ffhq/images1024x1024', pixels='ffhq-256x256.zip', resolution=256,
                    transform='lanczos', labels=None, images=70000,
                    manifest='14985e3da154fdce37c0752f7c730de68321c7a1795c5c335f7f2052021e5b4a'),
    'cifar10': dict(source='downloads/cifar-10-python.tar.gz', pixels='cifar10.zip', resolution=32, transform=None,
                    labels='cifar', images=50000,
                    manifest='ff598e6ba6c4083d6f8d82d89a9087c08fc306349b7e1d5878fc9d6ee8e10bb7'),
}
KAGGLE_COMPETITION = 'imagenet-object-localization-challenge'
CIFAR_URL, CIFAR_MD5 = 'https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz', 'c58f30108f718f92721af3b95e74349a'


def log(message):
    print(message, flush=True)


# =====================================================================================================================
# Sources
# =====================================================================================================================

def fetch_source(name, source):
    """The source path, fetched first where that needs no account; otherwise how to get it."""
    archive = Path('downloads/imagenet') / f'{KAGGLE_COMPETITION}.zip'
    if name == 'imagenet256' and not Path(source).exists() and archive.is_file():
        return f'{archive}/ILSVRC/Data/CLS-LOC/train'  # read straight from Kaggle's archive
    if Path(source).exists() or ec.zip_folder(source)[0]:
        return source
    if name == 'cifar10':
        log(f'Downloading {CIFAR_URL}...')
        Path(source).parent.mkdir(parents=True, exist_ok=True)
        import torch
        torch.hub.download_url_to_file(CIFAR_URL, source)
        if hashlib.md5(Path(source).read_bytes()).hexdigest() != CIFAR_MD5:
            sys.exit(f'{source} does not have the published MD5 {CIFAR_MD5}; delete it and try again.')
        return source
    if name == 'imagenet256' and shutil.which('kaggle'):
        log(f'Downloading Kaggle\'s {KAGGLE_COMPETITION} archive (about 167 GB) into {archive.parent}...')
        subprocess.run(['kaggle', 'competitions', 'download', '-c', KAGGLE_COMPETITION, '-p', str(archive.parent)],
                       check=True)
        return f'{archive}/ILSVRC/Data/CLS-LOC/train'
    how = {'imagenet256': f'download Kaggle\'s ILSVRC2012 archive (https://www.kaggle.com/competitions/{KAGGLE_COMPETITION}/data: '
                          'accept the rules, then install the kaggle package and put your API key in ~/.kaggle/kaggle.json, '
                          'and this tool downloads it)',
           'ffhq256': 'download images1024x1024 with the script in https://github.com/NVlabs/ffhq-dataset'}[name]
    sys.exit(f'{source} not found: {how}, or give its location with --source.')


def source_images(recipe, source):
    """[(relative name, label, load)] of every source image in the order the paper's tools read them."""
    if recipe['labels'] == 'cifar':  # the five training batches in order, as StyleGAN's dataset_tool reads them
        with tarfile.open(source, 'r:gz') as tar:
            batches = [pickle.load(tar.extractfile(f'cifar-10-batches-py/data_batch_{b}'), encoding='latin1')
                       for b in range(1, 6)]
        images = np.concatenate([b['data'] for b in batches]).reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
        labels = [int(label) for b in batches for label in b['labels']]
        return [(f'{i}', labels[i], lambda image=image: image) for i, image in enumerate(images)]
    PIL.Image.init()
    archive, prefix = ec.zip_folder(source)
    if archive:
        handle = zipfile.ZipFile(archive)
        names = sorted(n[len(prefix):] for n in handle.namelist() if n.startswith(prefix) and is_image(n))
        opener = lambda name: handle.open(prefix + name)
    else:
        names = sorted(p.relative_to(source).as_posix() for p in Path(source).rglob('*') if p.is_file() and is_image(p))
        opener = lambda name: open(Path(source) / name, 'rb')
    folders = sorted({n.split('/')[0] for n in names if '/' in n})  # EDM2: labels are the top-level folders
    index = {folder: i for i, folder in enumerate(folders)} if recipe['labels'] == 'folders' and len(folders) > 1 else {}

    def load(name):
        with opener(name) as stream:
            return np.array(PIL.Image.open(stream).convert('RGB'))
    return [(n, index.get(n.split('/')[0]) if index else None, lambda n=n: load(n)) for n in names]


def is_image(path):
    return Path(path).suffix.lower() in PIL.Image.EXTENSION


def source_fingerprint(source):
    """Names and sizes of the source's files: cheap, and the same wherever the same files are."""
    archive, prefix = ec.zip_folder(source)
    if archive:
        with zipfile.ZipFile(archive) as handle:
            entries = sorted((i.filename[len(prefix):], i.file_size) for i in handle.infolist()
                             if i.filename.startswith(prefix) and not i.is_dir())
    elif Path(source).is_dir():
        entries = sorted((p.relative_to(source).as_posix(), p.stat().st_size) for p in Path(source).rglob('*') if p.is_file())
    else:
        entries = [(Path(source).name, Path(source).stat().st_size)]
    return dict(path=str(source), files=len(entries),
                listing_sha256=hashlib.sha256(json.dumps(entries, separators=(',', ':')).encode()).hexdigest())


# =====================================================================================================================
# Steps (the crop and the zip format are EDM2's dataset_tool.py, d8299d3, under CC BY-NC-SA 4.0)
# =====================================================================================================================

def center_crop_imagenet(image_size, arr):
    """EDM2 dataset_tool.py center_crop_imagenet, verbatim: ADM's center_crop_arr
    (guided-diffusion 8fb3ad9, guided_diffusion/image_datasets.py#L126)."""
    pil_image = PIL.Image.fromarray(arr)
    while min(*pil_image.size) >= 2 * image_size:
        new_size = tuple(x // 2 for x in pil_image.size)
        assert len(new_size) == 2
        pil_image = pil_image.resize(new_size, resample=PIL.Image.Resampling.BOX)

    scale = image_size / min(*pil_image.size)
    new_size = tuple(round(x * scale) for x in pil_image.size)
    assert len(new_size) == 2
    pil_image = pil_image.resize(new_size, resample=PIL.Image.Resampling.BICUBIC)

    arr = np.array(pil_image)
    crop_y = (arr.shape[0] - image_size) // 2
    crop_x = (arr.shape[1] - image_size) // 2
    return arr[crop_y: crop_y + image_size, crop_x: crop_x + image_size]


def transformed(recipe, image):
    size = recipe['resolution']
    if recipe['transform'] == 'center-crop-dhariwal':
        return center_crop_imagenet(size, image)
    if recipe['transform'] == 'lanczos' and image.shape[:2] != (size, size):  # StyleGAN/EDM2 scale()
        return np.array(PIL.Image.fromarray(image, 'RGB').resize((size, size), PIL.Image.Resampling.LANCZOS))
    return image


def convert(recipe, source, dest, max_images=None):
    """Source images -> a zip of uncompressed PNGs plus dataset.json, as EDM2's dataset_tool.py convert writes it."""
    entries = source_images(recipe, source)[:max_images]
    labels, progress = [], ec.Progress('convert', len(entries))
    with zipfile.ZipFile(dest, 'w', compression=zipfile.ZIP_STORED) as archive:
        for idx, (_, label, load) in enumerate(entries):
            img = transformed(recipe, load())
            index = f'{idx:08d}'
            name = f'{index[:5]}/img{index}.png'
            bits = io.BytesIO()
            PIL.Image.fromarray(img).save(bits, format='png', compress_level=0, optimize=False)
            archive.writestr(name, bits.getbuffer())
            labels.append([name, label] if label is not None else None)
            progress.update(1)
        archive.writestr('dataset.json', json.dumps({'labels': labels if all(x is not None for x in labels) else None}))


def zip_members(path, suffix):
    with zipfile.ZipFile(path) as archive:
        labels = json.loads(archive.read('dataset.json')).get('labels') if 'dataset.json' in archive.namelist() else None
        names = sorted(n for n in archive.namelist() if n.endswith(suffix))
    return names, dict(labels) if labels else {}


def encode(pixels, dest, vae):
    """Each image and its horizontal flip -> the VAE's posterior mean and std, at indices 2i and 2i+1. Strict FP32
    (ec.configure_precision): PyTorch's default TF32 convolutions make the latents depend on the GPU model."""
    import torch
    ec.configure_precision()
    names, labels = zip_members(pixels, '.png')
    out, progress = [], ec.Progress('encode', len(names))
    with zipfile.ZipFile(pixels) as source, zipfile.ZipFile(dest, 'w', compression=zipfile.ZIP_STORED) as archive, \
            torch.no_grad():
        for i, name in enumerate(names):
            with source.open(name) as stream:
                image = torch.tensor(np.array(PIL.Image.open(stream).convert('RGB'))).permute(2, 0, 1).unsqueeze(0)
            image = image.to('cuda' if torch.cuda.is_available() else 'cpu')
            mean_std = vae.encode_pixels(torch.cat([image, image.flip(3)])).cpu().numpy()
            for k in range(2):
                index = f'{2 * i + k:08d}'
                latent = f'{index[:5]}/img-mean-std-{index}.npy'
                bits = io.BytesIO()
                np.save(bits, mean_std[k])
                archive.writestr(latent, bits.getvalue())
                out.append([latent, labels.get(name)] if labels else None)
            progress.update(1)
        archive.writestr('dataset.json', json.dumps({'labels': out if all(x is not None for x in out) else None}))


def latent_stats(latents, dest):
    """Per-channel mean and std of the latents training samples, x = mean + std * noise:
    E[x] = E[mean] and Var[x] = E[mean^2] + E[std^2] - E[x]^2."""
    names, _ = zip_members(latents, '.npy')
    total = squares = variance = None
    count = 0
    with zipfile.ZipFile(latents) as archive:
        for name in names:
            mean, std = np.split(np.load(io.BytesIO(archive.read(name))).astype(np.float64), 2)
            total = mean.sum((1, 2)) + (0 if total is None else total)
            squares = np.square(mean).sum((1, 2)) + (0 if squares is None else squares)
            variance = np.square(std).sum((1, 2)) + (0 if variance is None else variance)
            count += mean.shape[1] * mean.shape[2]
    raw_mean = total / count
    raw_std = np.sqrt(np.maximum((squares + variance) / count - np.square(raw_mean), 0))
    with open(dest, 'wb') as stream:
        np.savez(stream, mean=raw_mean.astype(np.float32), std=raw_std.astype(np.float32))


def to_mmap(latents, dest):
    """The latent zip as one contiguous array (train.py's MMapLatentDataset, format r3gan2_latent_mmap_v1)."""
    names, labels = zip_members(latents, '.npy')
    dest.mkdir()
    with zipfile.ZipFile(latents) as archive:
        first = np.load(io.BytesIO(archive.read(names[0])))
        images = np.lib.format.open_memmap(dest / 'images.npy', 'w+', np.float32, (len(names), *first.shape))
        for i, name in enumerate(names):
            images[i] = np.load(io.BytesIO(archive.read(name)))
        images.flush()
    del images
    # train.py reads a raw array: drop the .npy header.
    with open(dest / 'images.npy', 'rb') as raw:
        np.lib.format.read_magic(raw)
        np.lib.format.read_array_header_1_0(raw)
        with open(dest / 'images.dat', 'wb') as out:
            shutil.copyfileobj(raw, out, 1 << 26)
    (dest / 'images.npy').unlink()
    if labels:
        np.save(dest / 'labels.npy', np.array([labels[n] for n in names], np.int64))
    (dest / 'filenames.txt').write_text('\n'.join(names) + '\n')
    shape = [len(names), *first.shape]
    (dest / 'metadata.json').write_text(json.dumps(dict(
        format='r3gan2_latent_mmap_v1', source=Path(latents).name, num_samples=len(names), shape=shape,
        sample_shape=list(first.shape), dtype='float32', images='images.dat',
        labels='labels.npy' if labels else None, filenames='filenames.txt'), indent=2))


# =====================================================================================================================
# Provenance and verification
# =====================================================================================================================

def fingerprint(path):
    """A pixel zip's fingerprint as results.json records it; other zips likewise over their .npy members."""
    if str(path).endswith('.zip') and zip_members(path, '.png')[0]:
        dataset = ec.RGBDataset(path)
        identity = dataset.identity()
        dataset.close()
        return dict(count=identity['count'], manifest=identity['image_manifest_sha256'])
    if str(path).endswith('.zip'):
        with zipfile.ZipFile(path) as archive:
            entries = sorted((i.filename, i.file_size, i.CRC) for i in archive.infolist() if i.filename.endswith('.npy'))
        return dict(count=len(entries), manifest=hashlib.sha256(json.dumps(entries, separators=(',', ':')).encode()).hexdigest())
    files = sorted(p for p in Path(path).rglob('*') if p.is_file()) if Path(path).is_dir() else [Path(path)]
    return dict(files={p.name: ec.file_hash(p) for p in files if p.stat().st_size < 1 << 30})


def provenance(step, source, output, extra):
    code = dict(ec.code_identity(HERE), script=str(Path(__file__).resolve()),
                script_sha256=hashlib.sha256(ec.lf_bytes(__file__)).hexdigest())
    versions = ec.installed_versions('numpy', 'Pillow', 'torch', 'diffusers', 'huggingface_hub', 'safetensors')
    versions['libjpeg'] = PIL.features.version('jpg')  # the libjpeg API level; the library's own release follows
    versions['libjpeg_turbo'] = PIL.features.version_feature('libjpeg_turbo')
    return dict(status='complete', step=step, created=time.strftime('%Y-%m-%d %H:%M:%S'), command=sys.argv,
                code=code, python=sys.version.split()[0], versions=versions, source=source,
                output=dict(path=str(output), **fingerprint(output)), **extra)


def run_step(step, output, source, build, extra=None):
    """Build `output` unless it is already complete; never touch an unfinished one."""
    output, record = Path(output), Path(f'{output}.json')
    if output.exists():
        if record.is_file() and json.loads(record.read_text()).get('status') == 'complete':
            log(f'{step}: {output} is complete; skipped')
            return json.loads(record.read_text())
        sys.exit(f'{step}: {output} exists without a complete record (interrupted?). Delete it to build it again.')
    temporary = output.with_name(output.name + '.incomplete')
    if temporary.exists():
        sys.exit(f'{step}: {temporary} exists: another run may still be writing it. If not, delete it and try again.')
    log(f'{step}: building {output}')
    build(temporary)
    temporary.rename(output)
    result = provenance(step, source, output, extra or {})
    ec.atomic_json(record, result)
    return result


def paper_match(path, result=None):
    """Whether a pixel zip holds exactly one of the paper's datasets."""
    found = result['output'] if result else dict(path=str(path), **fingerprint(path))
    for name, recipe in PAPER.items():
        if found.get('manifest') == recipe['manifest']:
            return f'{path}: exactly the paper\'s {name} images ({recipe["images"]:,})'
    near = next((n for n, r in PAPER.items() if found.get('count') == r['images']), None)
    if near:
        return (f'{path}: {found["count"]:,} images like the paper\'s {near}, but not identical (fingerprint '
                f'{found["manifest"][:16]}... vs {PAPER[near]["manifest"][:16]}...): your libraries decode or resample '
                'differently. FIDs against it may differ slightly from the paper\'s; see DATA.md.')
    return f'{path}: not one of the paper\'s datasets ({found.get("count")} images)'


# =====================================================================================================================
# Command line
# =====================================================================================================================

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('dataset', nargs='?', choices=list(PAPER), help='The paper dataset to build.')
    parser.add_argument('--source', help='Raw data (default: the recipe\'s place under downloads/).')
    parser.add_argument('--dest', default='datasets', help='Output folder (default: datasets).')
    parser.add_argument('--latents', action='store_true', help='imagenet256: also the FLUX.2 latents and their statistics.')
    parser.add_argument('--mmap', action='store_true', help='imagenet256 --latents: also the memory-mapped latents.')
    parser.add_argument('--max-images', type=int, help='Only the first N source images (for a quick trial).')
    parser.add_argument('--verify', metavar='ZIP', help='Say whether ZIP holds exactly one of the paper\'s datasets.')
    args = parser.parse_args(argv)
    if args.verify:
        log(paper_match(args.verify))
        return
    if not args.dataset or (args.latents and args.dataset != 'imagenet256') or (args.mmap and not args.latents):
        parser.error('give a dataset; --latents is for imagenet256 and --mmap needs --latents.')
    recipe, dest = PAPER[args.dataset], Path(args.dest)
    dest.mkdir(parents=True, exist_ok=True)
    source = fetch_source(args.dataset, args.source or recipe['source'])
    log(f'{args.dataset}: source {source}')
    recipe_record = dict(recipe={k: v for k, v in recipe.items() if k not in ('manifest', 'images')})
    pixels = run_step('convert', dest / recipe['pixels'], source_fingerprint(source),
                      lambda out: convert(recipe, source, out, args.max_images), recipe_record)
    log(paper_match(dest / recipe['pixels'], pixels))
    if args.latents:
        sys.path.insert(0, str(HERE))
        from training.encoders import Flux2VAEEncoder, VAE_REVISIONS
        vae = Flux2VAEEncoder(raw_mean=0, raw_std=1)  # encode_pixels uses no statistics; placeholders suffice
        vae_record = dict(vae=dict(name=vae.vae_name, revision=VAE_REVISIONS.get(vae.vae_name), mirror=True,
                                   precision='strict fp32'))
        latents = run_step('encode', dest / recipe['latents'], pixels['output'],
                           lambda out: encode(dest / recipe['pixels'], out, vae), vae_record)
        run_step('stats', dest / recipe['stats'], latents['output'], lambda out: latent_stats(dest / recipe['latents'], out))
        if args.mmap:
            run_step('mmap', dest / recipe['mmap'], latents['output'], lambda out: to_mmap(dest / recipe['latents'], out))


if __name__ == '__main__':
    main()
