# Copyright (c) 2024 Nick Huang, Aaron Gokaslan, Volodymyr Kuleshov, James Tompkin (R3GAN)
# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin (R3GAN2)
# SPDX-License-Identifier: MIT

"""Canonical correlation filters and kernel-installed 2x resampler modules."""
import math
import numpy as np
import torch
import torch.nn as nn


def CreateLowpassKernel(Weights, Inplace):
    weights = np.asarray(Weights, dtype=np.float64)
    if weights.ndim != 1 or len(weights) != 3 or not np.isfinite(weights).all():
        raise ValueError('Production resamplers require a finite three-tap filter, e.g. [1, 2, 1]')
    # Preserve v6.3: numpy convolution/outer product, FP32 cast, FP32 sum/divide.
    row = weights.reshape(1, -1) if Inplace else np.convolve(weights, [1, 1]).reshape(1, -1)
    kernel = torch.tensor(row.T @ row, dtype=torch.float32)
    total = kernel.sum()
    if not torch.isfinite(kernel).all() or not torch.isfinite(total) or total == 0:
        raise ValueError('Resampling filter must have a finite, nonzero normalization sum')
    return kernel / total


class _Resampler(nn.Module):
    def __init__(self, Filter, ChannelRatio, forward_up):
        super().__init__()
        if ChannelRatio not in (1, 2, 4):
            raise ValueError('ChannelRatio must be 1, 2 or 4')
        self.ChannelRatio = int(ChannelRatio)
        self.forward_up = bool(forward_up)
        self.register_buffer('Kernel', CreateLowpassKernel(Filter, Inplace=ChannelRatio != 1))
        self.FilterRadius = len(Filter) // 2

    def forward(self, x, channel_gain=None):
        raise NotImplementedError

    def explicit_vjp(self, v, input_shape, channel_gain=None):
        raise NotImplementedError


class InterpolativeUpsampler(_Resampler):
    forward_up = True
    ChannelRatio = 1

    def __init__(self, Filter):
        super().__init__(Filter, 1, True)


class InterpolativeDownsampler(_Resampler):
    forward_up = False
    ChannelRatio = 1

    def __init__(self, Filter):
        super().__init__(Filter, 1, False)


class PolyphaseUpsampler(_Resampler):
    forward_up = True

    def __init__(self, Filter, ChannelRatio):
        if ChannelRatio not in (2, 4):
            raise ValueError('Polyphase ChannelRatio must be 2 or 4')
        super().__init__(Filter, ChannelRatio, True)


class PolyphaseDownsampler(_Resampler):
    forward_up = False

    def __init__(self, Filter, ChannelRatio):
        if ChannelRatio not in (2, 4):
            raise ValueError('Polyphase ChannelRatio must be 2 or 4')
        super().__init__(Filter, ChannelRatio, False)


def ComputeRandomPhaseGainMatchingBilinearInit(
    WidthPerStage,
    ResamplingFilter=(1, 2, 1),
    IncludeHeadUpsampler=True,
    ReturnDiagnostics=False,
):
    """
    Compute initial scalar generator gain so that random/diverse LinearLayer3
    initialization has the same expected output magnitude as the old bilinear
    repeated-row initialization.

    Assumptions:
      - Generator stages go low-res -> high-res.
      - Valid channel ratios are Cin/Cout in {1, 2, 4}.
      - Ratio 1: [[A,A],[A,A]]
      - Ratio 2:
          even output channel: [[A,B],[A,B]]  # horizontal phase
          odd  output channel: [[A,A],[B,B]]  # vertical phase
      - Ratio 4: [[A,B],[C,D]]
      - Old bilinear init repeats stage-0 channels in contiguous groups of
        cumulative repeat factor prod(Cin/Cout).

    This is deterministic, not Monte Carlo. It computes the trace of the full
    fixed resampling operator via impulse-response energies.
    """

    WidthPerStage = [int(x) for x in WidthPerStage]

    Ratios = []
    for Cin, Cout in zip(WidthPerStage[:-1], WidthPerStage[1:]):
        assert Cin % Cout == 0, f"Invalid WidthPerStage transition: {Cin} -> {Cout}"
        Ratio = Cin // Cout
        assert Ratio in [1, 2, 4], (
            f"Invalid WidthPerStage transition {Cin} -> {Cout}. "
            f"Expected ratio in {{1,2,4}}, got {Ratio}."
        )
        Ratios.append(Ratio)

    Repeat = math.prod(Ratios)
    assert WidthPerStage[0] == WidthPerStage[-1] * Repeat

    h = np.asarray(ResamplingFilter, dtype=np.float64)
    h = (h / h.sum())[::-1]

    def Blur2dFull(k):
        # Correlation impulse response: convolve with reversed normalized taps.
        tmp = np.apply_along_axis(lambda m: np.convolve(m, h, mode="full"), 1, k)
        out = np.apply_along_axis(lambda m: np.convolve(m, h, mode="full"), 0, tmp)
        return out

    def PhaseUpsampleKernel(k, Phases):
        """
        Place kernel k into selected 2x2 phases, then blur.
        Phases are (row_phase, col_phase), with phase order:
          TL=(0,0), TR=(0,1), BL=(1,0), BR=(1,1)
        """
        H, W = k.shape
        out = np.zeros((2 * H, 2 * W), dtype=np.float64)
        for py, px in Phases:
            out[py::2, px::2] += k
        return Blur2dFull(out)

    def PhasesForRatio(Ratio, OutIndex, Pos):
        if Ratio == 1:
            return ((0, 0), (0, 1), (1, 0), (1, 1))

        if Ratio == 2:
            if OutIndex % 2 == 0:
                # [[A,B],
                #  [A,B]]
                return ((0, 0), (1, 0)) if Pos == 0 else ((0, 1), (1, 1))
            else:
                # [[A,A],
                #  [B,B]]
                return ((0, 0), (0, 1)) if Pos == 0 else ((1, 0), (1, 1))

        if Ratio == 4:
            # [[A,B],
            #  [C,D]]
            return (((0, 0), (0, 1), (1, 0), (1, 1))[Pos],)

        raise AssertionError

    def PhasePathsForFinalChannel(FinalChannel):
        """
        For one final-stage channel, trace the cumulative Repeat source channels
        at stage 0 and record which spatial phases each source channel occupies
        at every upsampling step.
        """
        Paths = []

        for Offset in range(Repeat):
            ChannelIndex = FinalChannel * Repeat + Offset
            Path = []

            if IncludeHeadUpsampler:
                Path.append(((0, 0), (0, 1), (1, 0), (1, 1)))

            for Ratio in Ratios:
                OutIndex = ChannelIndex // Ratio
                Pos = ChannelIndex % Ratio
                Path.append(PhasesForRatio(Ratio, OutIndex, Pos))
                ChannelIndex = OutIndex

            assert ChannelIndex == FinalChannel
            Paths.append(tuple(Path))

        return tuple(Paths)

    def EnergiesForPaths(Paths):
        """
        Random phase:
            independent source channels, so energies add:
            sum_i ||k_i||^2

        Bilinear repeated init:
            all source channels in the group are identical, so kernels add first:
            ||sum_i k_i||^2
        """
        Kernels = []

        for Path in Paths:
            k = np.ones((1, 1), dtype=np.float64)
            for Phases in Path:
                k = PhaseUpsampleKernel(k, Phases)
            Kernels.append(k)

        RandomEnergy = sum(float(np.sum(k * k)) for k in Kernels)
        BilinearEnergy = float(np.sum(np.square(np.stack(Kernels, axis=0).sum(axis=0))))

        return BilinearEnergy, RandomEnergy

    TotalBilinearEnergy = 0.0
    TotalRandomEnergy = 0.0
    Cache = {}

    for FinalChannel in range(WidthPerStage[-1]):
        Paths = PhasePathsForFinalChannel(FinalChannel)

        if Paths not in Cache:
            Cache[Paths] = EnergiesForPaths(Paths)

        BilinearEnergy, RandomEnergy = Cache[Paths]
        TotalBilinearEnergy += BilinearEnergy
        TotalRandomEnergy += RandomEnergy

    Gain = math.sqrt(TotalBilinearEnergy / TotalRandomEnergy)

    if ReturnDiagnostics:
        return {
            "gain": Gain,
            "bilinear_energy_mean": TotalBilinearEnergy / WidthPerStage[-1],
            "random_energy_mean": TotalRandomEnergy / WidthPerStage[-1],
            "repeat_factor": Repeat,
            "num_unique_phase_patterns": len(Cache),
            "ratios": Ratios,
            "include_head_upsampler": IncludeHeadUpsampler,
        }

    return Gain
