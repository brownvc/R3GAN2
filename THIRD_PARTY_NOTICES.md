# Third-party code

`evaluate_checkpoint.py` ports each metric from its reference implementation, copying the reference functions so
that its numbers match the published ones; `prepare_data.py` copies ADM's ImageNet crop. The copied code keeps its
licence. Each function's comment in those files names the file it comes from.

| Project | Copyright | Licence | Copied into | Functions |
|---|---|---|---|---|
| [guided-diffusion](https://github.com/openai/guided-diffusion) (ADM evaluator) @ `22e0df8` | (c) 2021 OpenAI | MIT | `evaluate_checkpoint.py`, `prepare_data.py` | `adm_*`, `manifold_radii`; `center_crop_imagenet` |
| [clean-fid](https://github.com/GaParmar/clean-fid) @ `e88c4d6` | (c) 2021 Gaurav Parmar | MIT | `evaluate_checkpoint.py` | `img_preprocess_clip`, `CLIP_fx`, `cleanfid_*` |
| [dgm-eval](https://github.com/layer6ai-labs/dgm-eval) @ `74c79f7` | (c) 2023 Layer 6 AI | MIT | `evaluate_checkpoint.py` | `dgm_*` |
| [generative-evaluation-prdc](https://github.com/clovaai/generative-evaluation-prdc), through dgm-eval | (c) 2020-present NAVER Corp. | MIT | `evaluate_checkpoint.py` | `dgm_compute_*`, `dgm_get_kth_value` |
| [StyleGAN3](https://github.com/NVlabs/stylegan3) | (c) 2021 NVIDIA CORPORATION & AFFILIATES | NVIDIA Source Code License (non-commercial), in `LICENSE-NVIDIA-StyleGAN3.txt` | `evaluate_checkpoint.py`, `evaluate_run.py` | `stylegan_*`; in `evaluate_run.py` the functions its header lists |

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
