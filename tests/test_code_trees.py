# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_kernel_failure_points_to_reference():
    # When the CUDA kernels cannot run (unsupported GPU, no CUTLASS, here an unknown model), the error says what to do.
    # A fresh process: the other tests import R3GAN2 from R3GAN2-didactic, which has no kernels.
    for call in ('import evaluate_checkpoint as m; m.install_generator_kernels(object())',
                 'import evaluate_run as m; m._USE_KERNELS = True; m._install_eval_kernels(object())'):
        run = subprocess.run([sys.executable, '-c', call], cwd=ROOT, capture_output=True, text=True)
        assert run.returncode != 0 and 'add --reference' in run.stderr.lower(), (call, run.stderr[-500:])


def test_both_code_trees_load_the_same_vae():
    # The CUDA-kernel tree (root) and R3GAN2-didactic each have training/encoders.py; whichever tree runs, the same
    # pinned FLUX.2 VAE must load, so the two files must not drift apart.
    read = lambda path: path.read_bytes().replace(b'\r\n', b'\n')
    assert read(ROOT / 'training' / 'encoders.py') == read(ROOT / 'R3GAN2-didactic' / 'training' / 'encoders.py')
