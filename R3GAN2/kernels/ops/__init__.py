# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

"""Arch-agnostic CUDA kernels, one folder per op: the kernel (.cu), its torch binding (.cpp) and the Python
loader/op surface (__init__.py exposing ext() / warm() and the op functions)."""
