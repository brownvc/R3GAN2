# Third-party code

The evaluation code brings together reference implementations written by many people, so that one script
reproduces each metric as its authors published it: FID, KID and precision/recall from StyleGAN3; ADM's FID and
precision/recall from guided-diffusion; the DINOv2 metrics of Stein et al. from dgm-eval, with precision, recall,
density and coverage from generative-evaluation-prdc; and the CLIP metrics from clean-fid. Where code was copied
or adapted from these projects, the table below names it, and it keeps its project's licence; each function's
comment names the file it comes from. The rest of `evaluate_checkpoint.py` and `evaluate_run.py` is the authors'
own, under the MIT licence so that anyone can use and build upon it. `prepare_data.py` also uses EDM2's ImageNet
crop.

This file covers only these evaluation and data scripts. The network and training code is not covered here: each
of its files names its licence in its header, as [`LICENSE`](LICENSE) describes.

| Project | Copyright | Licence | Copied into | Functions |
|---|---|---|---|---|
| [guided-diffusion](https://github.com/openai/guided-diffusion) (ADM evaluator) @ `22e0df8` | (c) 2021 OpenAI | MIT | `evaluate_checkpoint.py` | `adm_*` |
| guided-diffusion, re-implemented: `evaluations/evaluator.py` (TensorFlow) @ `22e0df8` | (c) 2021 OpenAI | MIT | `evaluate_checkpoint.py` | `squared_distances`, `manifold_radii`, `manifold_coverage`: PyTorch re-implementations of its `DistanceBlock` and `ManifoldEstimator` (the method, not copied code) |
| [clean-fid](https://github.com/GaParmar/clean-fid) @ `e88c4d6` | (c) 2021 Gaurav Parmar | MIT | `evaluate_checkpoint.py` | `img_preprocess_clip`, `CLIP_fx`, `cleanfid_*` |
| [dgm-eval](https://github.com/layer6ai-labs/dgm-eval) @ `74c79f7` | (c) 2023 Layer 6 AI | MIT | `evaluate_checkpoint.py` | `dgm_*` |
| [generative-evaluation-prdc](https://github.com/clovaai/generative-evaluation-prdc), through dgm-eval | (c) 2020-present NAVER Corp. | MIT | `evaluate_checkpoint.py` | `dgm_compute_*`, `dgm_get_kth_value` |
| [EDM2](https://github.com/NVlabs/edm2) | (c) 2024 NVIDIA CORPORATION & AFFILIATES | [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) | `prepare_data.py` | `center_crop_imagenet`: EDM2's `dataset_tool.py` version of guided-diffusion's `center_crop_arr` |
| [StyleGAN3](https://github.com/NVlabs/stylegan3) | (c) 2021 NVIDIA CORPORATION & AFFILIATES | NVIDIA Source Code License (non-commercial), in `LICENSE-NVIDIA-StyleGAN3.txt` | `evaluate_checkpoint.py`, `evaluate_run.py` | `stylegan_*`; in `evaluate_run.py`: `setup_snapshot_image_grid`, `save_image_grid`, `get_feature_detector_name`, `get_feature_detector` and its cache, `FeatureStats`, and the file-based `torch.distributed` set-up in `_init_distributed` |

The four MIT projects grant their code under the following terms, with the copyright lines above:

```
Copyright (c) 2021 OpenAI
Copyright (c) 2021 Gaurav Parmar
Copyright (c) 2023 Layer 6 AI
Copyright (c) 2020-present NAVER Corp.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
