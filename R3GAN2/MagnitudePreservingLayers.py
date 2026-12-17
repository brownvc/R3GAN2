# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

"""Parameter containers and the small FP32 model operations.

Kernel-owned methods deliberately fail until install_kernels() installs
their implementations. There is no uninstalled numerical execution path.
"""
import math
import torch
import torch.nn as nn


def _require_fp32(x, name):
    if x.dtype != torch.float32:
        raise TypeError(f"{name} requires float32, got {x.dtype}")


def _initial_embedding_row(dimension):
    # Constructor-only initialization; never a runtime normalization fallback.
    row = torch.randn(1, dimension)
    row = row - row.mean(dim=1, keepdim=True)
    norm = torch.linalg.vector_norm(row, dim=1, keepdim=True, dtype=torch.float32)
    return row / torch.add(1e-4, norm, alpha=1 / math.sqrt(dimension))


class LeakyReLU(nn.Module):
    """FP32 magnitude-preserving activation; +0 slope 1, -0 slope alpha.

    Fused FFNs read alpha/Gain as metadata and do not call this forward.
    """
    def __init__(self, α=0.2):
        super().__init__()
        self.α = α
        self.Gain = 1 / math.sqrt(((1 + α ** 2) - (1 - α) ** 2 / math.pi) / 2)

    def forward(self, x):
        _require_fp32(x, "LeakyReLU")
        return self.Gain * torch.where(torch.signbit(x), self.α * x, x)


class BoundedParameter(nn.Module):

    def __init__(self, Dimension, Bound=1):
        super(BoundedParameter, self).__init__()

        self.Value = nn.Parameter(torch.zeros(Dimension))
        self.Bound = Bound

    def forward(self):
        _require_fp32(self.Value, "BoundedParameter")
        return self.Bound * torch.tanh(self.Value / self.Bound)


class NormalizedWeight(nn.Module):

    def __init__(self, InputChannels, OutputChannels, Groups, KernelSize, Centered):
        super(NormalizedWeight, self).__init__()

        self.Centered = Centered
        self.Weight = nn.Parameter(torch.randn(OutputChannels, InputChannels // Groups, *KernelSize))

    def forward(self):
        raise NotImplementedError


    def NormalizeWeight(self):
        raise NotImplementedError


class WeightNormalizedConvolution(nn.Module):

    def __init__(self, InputChannels, OutputChannels, Groups, EnablePadding, KernelSize, Centered):
        super(WeightNormalizedConvolution, self).__init__()

        self.Groups = Groups
        self.EnablePadding = EnablePadding
        self.Weight = NormalizedWeight(InputChannels, OutputChannels, Groups, KernelSize, Centered)

    def EffectiveWeight(self, DType=None, Gain=1):
        raise NotImplementedError


    def Padding(self, w=None):
        if not self.EnablePadding:
            return 0
        if w is None:
            # Works for all current convolutional uses.  Linear uses EnablePadding=False.
            k = self.Weight.Weight.shape[-1]
        else:
            k = w.shape[-1]
        return (k // 2,)

    def forward(self, x, Gain=1):
        raise NotImplementedError


class BiasedPointwiseConvolution(nn.Module):

    def __init__(self, InputChannels, OutputChannels, Centered=False):
        super(BiasedPointwiseConvolution, self).__init__()

        self.Weight = NormalizedWeight(InputChannels + 1, OutputChannels, 1, [1, 1], Centered)

    def EffectiveWeightBias(self, DType=None, Gain=1):
        raise NotImplementedError


    def forward(self, x, Gain=1):
        raise NotImplementedError


class BiasedPointwiseConvolutionWithNoiseInjection(nn.Module):

    def __init__(self, InputChannels, OutputChannels, Centered=False):
        super(BiasedPointwiseConvolutionWithNoiseInjection, self).__init__()

        self.Weight = NormalizedWeight(InputChannels + 2, OutputChannels, 1, [1, 1], Centered)

    def forward(self, x, Gain=1):
        raise NotImplementedError


class GenerativeBasis(nn.Module):

    def __init__(self, OutputChannels, ChannelsPerGroup):
        super(GenerativeBasis, self).__init__()

        self.Basis = NormalizedWeight(OutputChannels, OutputChannels, OutputChannels // ChannelsPerGroup, [4, 4], True)
        self.ChannelsPerGroup = ChannelsPerGroup

    def EffectiveBasis(self):
        raise NotImplementedError


    def forward(self, x):
        _require_fp32(x, "GenerativeBasis")
        w = self.EffectiveBasis()
        x = x.view(x.shape[0], -1, self.ChannelsPerGroup)
        w = w.view(x.shape[1], -1, *w.shape[1:]) / math.sqrt(x.shape[-1])
        x = torch.einsum('ngc,gochw->ngohw', x, w).contiguous()

        return x.view(x.shape[0], -1, *x.shape[3:])


class DiscriminativeBasis(nn.Module):

    def __init__(self, InputChannels, ChannelsPerGroup):
        super(DiscriminativeBasis, self).__init__()

        self.Basis = WeightNormalizedConvolution(InputChannels, InputChannels, InputChannels // ChannelsPerGroup, False, [4, 4], True)

    def forward(self, x):
        _require_fp32(x, "DiscriminativeBasis")
        return self.Basis(x).view(x.shape[0], -1)


class ClassEmbedder(nn.Module):

    def __init__(self, NumberOfClasses, EmbeddingDimension):
        super(ClassEmbedder, self).__init__()

        if NumberOfClasses < 1 or EmbeddingDimension < 1:
            raise ValueError("Class embeddings require positive class and embedding dimensions")
        self.Weight = NormalizedWeight(EmbeddingDimension, NumberOfClasses, 1, [], True)
        with torch.no_grad():
            self.Weight.Weight.copy_(_initial_embedding_row(EmbeddingDimension).repeat(NumberOfClasses, 1))

    def EffectiveWeight(self, DType=None):
        raise NotImplementedError


    def forward(self, x):
        _require_fp32(x, "ClassEmbedder")
        return x @ self.EffectiveWeight(x.dtype)


def Convolution(InputChannels, OutputChannels, KernelSize, Groups=1, Centered=False):
    return WeightNormalizedConvolution(InputChannels, OutputChannels, Groups, True, [KernelSize, KernelSize], Centered)

def Linear(InputDimension, OutputDimension, Centered=False):
    return WeightNormalizedConvolution(InputDimension, OutputDimension, 1, False, [], Centered)
