# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

import torch
import torch.nn as nn
import math

def Normalize(x, Dimensions=None, ε=1e-4):
    if Dimensions is None:
        Dimensions = list(range(1, x.ndim))
    Norm = torch.linalg.vector_norm(x, dim=Dimensions, keepdim=True, dtype=torch.float32)
    Norm = torch.add(ε, Norm, alpha=math.sqrt(Norm.numel() / x.numel()))
    return x / Norm

class LeakyReLU(nn.Module):
    def __init__(self, α=0.2):
        super(LeakyReLU, self).__init__()

        self.α = α
        self.Gain = 1 / math.sqrt(((1 + α ** 2) - (1 - α) ** 2 / math.pi) / 2)

    def forward(self, x):
        # Select by sign bit: +0 uses slope 1, -0 uses slope α.
        return self.Gain * torch.where(torch.signbit(x), self.α * x, x)

class BoundedParameter(nn.Module):
    def __init__(self, Dimension, Bound=1):
        super(BoundedParameter, self).__init__()

        self.Value = nn.Parameter(torch.zeros(Dimension))
        self.Bound = Bound

    def forward(self):
        return self.Bound * torch.tanh(self.Value / self.Bound)

class NormalizedWeight(nn.Module):
    def __init__(self, InputChannels, OutputChannels, Groups, KernelSize, Centered):
        super(NormalizedWeight, self).__init__()

        self.Centered = Centered
        self.Weight = nn.Parameter(torch.randn(OutputChannels, InputChannels // Groups, *KernelSize))

    def Evaluate(self, w):
        if self.Centered:
            w = w - torch.mean(w, axis=list(range(1, w.ndim)), keepdim=True)
        return Normalize(w)

    def forward(self):
        return self.Evaluate(self.Weight)

    def NormalizeWeight(self):
        self.Weight.copy_(self.Evaluate(self.Weight.detach()))

class WeightNormalizedConvolution(nn.Module):
    def __init__(self, InputChannels, OutputChannels, Groups, EnablePadding, KernelSize, Centered):
        super(WeightNormalizedConvolution, self).__init__()

        self.Groups = Groups
        self.EnablePadding = EnablePadding
        self.Weight = NormalizedWeight(InputChannels, OutputChannels, Groups, KernelSize, Centered)

    def forward(self, x, Gain=1):
        w = self.Weight()
        w = w * (Gain / math.sqrt(w[0].numel()))

        if w.ndim == 2:
            return x @ w.t()
        return nn.functional.conv2d(x, w, padding=(w.shape[-1] // 2,) if self.EnablePadding else 0, groups=self.Groups)

def Convolution(InputChannels, OutputChannels, KernelSize, Groups=1, Centered=False):
    return WeightNormalizedConvolution(InputChannels, OutputChannels, Groups, True, [KernelSize, KernelSize], Centered)

def Linear(InputDimension, OutputDimension, Centered=False):
    return WeightNormalizedConvolution(InputDimension, OutputDimension, 1, False, [], Centered)

class BiasedPointwiseConvolution(nn.Module):
    def __init__(self, InputChannels, OutputChannels, Centered=False):
        super(BiasedPointwiseConvolution, self).__init__()

        self.Weight = NormalizedWeight(InputChannels + 1, OutputChannels, 1, [1, 1], Centered)

    def forward(self, x, Gain=1):
        w = self.Weight()
        w = w / math.sqrt(w[0].numel())
        b = w[:, -1, :, :].view(-1)
        w = w[:, :-1, :, :] * Gain

        return nn.functional.conv2d(x, w, b)

class BiasedPointwiseConvolutionWithNoiseInjection(nn.Module):
    def __init__(self, InputChannels, OutputChannels, Centered=False):
        super(BiasedPointwiseConvolutionWithNoiseInjection, self).__init__()

        self.Weight = NormalizedWeight(InputChannels + 2, OutputChannels, 1, [1, 1], Centered)

    def forward(self, x, Gain=1, Noise=None):
        w = self.Weight()
        w = w / math.sqrt(w[0].numel())
        b = w[:, -1, :, :].view(-1)
        s = w[:, -2, :, :].view(-1)
        w = w[:, :-2, :, :] * Gain
        n = self.SampleNoise(x) if Noise is None else Noise

        return nn.functional.conv2d(x, w, b) + n * s.view(1, -1, 1, 1)

    # Device the noise is drawn on. None (training) draws it on the input's device; evaluate_checkpoint.py sets 'cpu'
    # so that the generated images, and so every metric, are the same on every GPU model.
    #
    # Why: PyTorch's CUDA generator gives each GPU thread its own random stream and launches as many threads as the
    # GPU runs at once (multiprocessor count x threads per multiprocessor; calc_execution_policy in
    # ATen/native/cuda/DistributionTemplates.h). A tensor with more elements than that wraps around, and the elements
    # past the wrap take their values from streams that differ between GPU models. For a block of 128 images, the
    # 256x256 noise (8.4M values) differs between an L40 (218,112 threads) and an A100 (221,184), and even the 32x32
    # noise (131,072 values) differs on an RTX A6000 (129,024). The CPU generator has no such dependence, and drawing
    # the noise there costs little next to the network itself. Training keeps the faster on-device draw.
    NoiseDevice = None

    @classmethod
    def SampleNoise(cls, x):
        return torch.randn([x.shape[0], 1, x.shape[2], x.shape[3]], device=cls.NoiseDevice or x.device).to(x.device)

class GenerativeBasis(nn.Module):
    def __init__(self, OutputChannels, ChannelsPerGroup):
        super(GenerativeBasis, self).__init__()

        self.Basis = NormalizedWeight(OutputChannels, OutputChannels, OutputChannels // ChannelsPerGroup, [4, 4], True)
        self.ChannelsPerGroup = ChannelsPerGroup

    def forward(self, x):
        w = self.Basis()
        x = x.view(x.shape[0], -1, self.ChannelsPerGroup)
        w = w.view(x.shape[1], -1, *w.shape[1:]) / math.sqrt(x.shape[-1])
        x = torch.einsum('ngc,gochw->ngohw', x, w).contiguous()

        return x.view(x.shape[0], -1, *x.shape[3:])

class DiscriminativeBasis(nn.Module):
    def __init__(self, InputChannels, ChannelsPerGroup):
        super(DiscriminativeBasis, self).__init__()

        self.Basis = WeightNormalizedConvolution(InputChannels, InputChannels, InputChannels // ChannelsPerGroup, False, [4, 4], True)

    def forward(self, x):
        return self.Basis(x).view(x.shape[0], -1)

class ClassEmbedder(nn.Module):
    def __init__(self, NumberOfClasses, EmbeddingDimension):
        super(ClassEmbedder, self).__init__()

        self.Weight = NormalizedWeight(EmbeddingDimension, NumberOfClasses, 1, [], True)
        self.Weight.Weight.data.copy_(NormalizedWeight(EmbeddingDimension, 1, 1, [], True)().repeat(NumberOfClasses, 1))

    def forward(self, x):
        return x @ self.Weight()
