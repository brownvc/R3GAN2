# Questions about the discriminator and memorization

The code behind the appendix "Questions from NeurIPS 2026 Poster Presentation": its two tables, and the numbers in its
text. Each analysis is *images → features → answer*:

| File | |
|---|---|
| [`images.py`](images.py) | where images come from: ImageNet validation images, training images, a model's samples |
| [`features.py`](features.py) | what the discriminators, the FLUX.2 latents and the reference networks make of them; saved once, then reused |
| [`metrics.py`](metrics.py) | AUROC, top-1 accuracy, linear probe, nearest-neighbour search |
| [`classifier.py`](classifier.py) | *Is the discriminator a good classifier?* |
| [`memorization.py`](memorization.py) | *Does R3GAN2 memorize its training set?* |
| [`robustness.py`](robustness.py) | *Do magnitude-preserving layers make the discriminator robust to adversarial attacks?* |

## What you need

- The released ImageNet models from Hugging Face: each repository's generator (top level) and discriminator
  (`training/…-D.pkl`):
  ```bash
  hf download brownvc/R3GAN2-ImageNet-256x256-S r3gan2-imagenet256-s-3111325-G-ema0.085.pkl training/r3gan2-imagenet256-s-3111325-D.pkl --local-dir models/S
  hf download brownvc/R3GAN2-ImageNet-256x256-M r3gan2-imagenet256-m-1808797-G-ema0.070.pkl training/r3gan2-imagenet256-m-1808797-D.pkl --local-dir models/M
  hf download brownvc/R3GAN2-ImageNet-256x256-L r3gan2-imagenet256-l-1690832-G-ema0.095.pkl training/r3gan2-imagenet256-l-1690832-D.pkl --local-dir models/L
  ```
- `datasets/img256.zip` and, for the encoding check, the training latents: `python prepare_data.py imagenet256
  --latents` makes `datasets/img256-flux2-mirror.zip` (about 670 GB; `--mmap` is not needed here; see
  [`DATA.md`](../DATA.md)).
- ImageNet's validation images and labels, `ILSVRC2012_img_val.tar` and `ILSVRC2012_devkit_t12.tar.gz`, from
  [image-net.org](https://image-net.org/download-images.php).
- Access to the gated [FLUX.2 [dev]](https://huggingface.co/black-forest-labs/FLUX.2-dev) autoencoder (accept its
  licence, then `hf auth login`). DINOv3 runs through `timm` (pinned in `requirements.txt`). DINOv2, ResNet-50, SSCD and DINOv3 download
  from their official sources on first use.

## Commands, in order

Run from the repository root, with the models downloaded as above.

```bash
VAL="--val-tar ILSVRC2012_img_val.tar --devkit ILSVRC2012_devkit_t12.tar.gz"
G() { ls models/$1/r3gan2-*-G-ema*.pkl; }        # the generator of S, M or L
D() { ls models/$1/training/r3gan2-*-D.pkl; }    # its discriminator

python -m analysis.classifier $VAL --train datasets/img256.zip \
    --discriminators S=$(D S) M=$(D M) L=$(D L) --features features --out results
python -m analysis.memorization check-encoding --train datasets/img256.zip \
    --latents datasets/img256-flux2-mirror.zip --out results
python -m analysis.memorization discriminator --features features --check results/encoding_check.json --out results
for SIZE in S M L; do
    python -m analysis.memorization generator --checkpoint $(G $SIZE) --name $SIZE $VAL --train datasets/img256.zip \
        --work work --out results
done
python -m analysis.robustness $VAL --models S=$(G S),$(D S) M=$(G M),$(D M) L=$(G L),$(D L) \
    --work work --out results
```

Each step saves what it computes (`features/`, `work/`) and reuses it when run again; files made by another model are
refused. `robustness.py` runs the models in the order S, M, L whatever order they are given in, since the attacks draw
from one random number generator in turn.

## Where each number appears in the paper

| Output | Paper |
|---|---|
| `classifier.json`: `highest_score_top1` | Table "ImageNet classification and memorization", *Label with the highest score* |
| `classifier.json`: `probe_top1` of `d-s/stage2`, `d-m/stage2`, `d-l/stage2` | *Linear probe, middle stage* |
| `classifier.json`: `probe_top1` of `d-rand/head`, `latents/feat`, `resnet50/feat`, `dinov2_s/feat` | the probe's comparison rows |
| `discriminator_auroc.json` | *Discriminator score* (AUROC) |
| `nearest_{S,M,L}.json`: `sscd/samples` `max`, `median`, `above_0_5` | *Highest*, *Median*, *Above 0.5* |
| `nearest_*.json`: `sscd/val` | the validation-image comparisons in those rows; `above_0_9`: the 1.7% in the text |
| `nearest_*.json`: `dinov3/samples` and `dinov3/val` `median` | the DINOv3 comparison in the text |
| `closest-{samples,val}-*.png` | the closest pairs described in the text |
| `robustness.json`: S's `clean`, `random[0.5]`, `attack[0.5, 1, 2]` | Table "Tiny perturbations defeat the discriminator" |
| `robustness.json`: M and L | "The M and L discriminators fall just as far" |

Accuracies, `above_0_5` and `above_0_9` in the JSON files are fractions, which the paper prints as percentages;
`robustness.json` is already in percent. AUROC and similarity are fractions in both.
