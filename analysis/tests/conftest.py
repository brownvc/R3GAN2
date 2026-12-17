# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

import os
import sys

# The repository root (evaluate_checkpoint.py, prepare_data.py) and its plain PyTorch model code (R3GAN2-didactic).
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [ROOT, os.path.join(ROOT, 'R3GAN2-didactic')]
