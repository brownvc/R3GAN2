# Copyright (c) 2024 Nick Huang, Aaron Gokaslan, Volodymyr Kuleshov, James Tompkin (R3GAN)
# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin (R3GAN2)
# SPDX-License-Identifier: MIT

import math
import torch
import torch.nn as nn
from .Resamplers import InterpolativeUpsampler, InterpolativeDownsampler, PolyphaseUpsampler, PolyphaseDownsampler, ComputeRandomPhaseGainMatchingBilinearInit
from .MagnitudePreservingLayers import LeakyReLU, Convolution, Linear, BiasedPointwiseConvolution, BiasedPointwiseConvolutionWithNoiseInjection, GenerativeBasis, DiscriminativeBasis, BoundedParameter, ClassEmbedder

class FeedForwardNetwork(nn.Module):
    # Without autograd (sampling), a batch whose hidden activations would exceed InferenceSplitBytes is evaluated in
    # chunks of at most InferenceChunkBytes. Only FFHQ 256x256 is split (12 GiB per hidden activation for a 128-image
    # batch; ImageNet's largest is 1.5 GiB), in chunks small enough for a 24 GB GPU. With autograd the batch is never
    # split, since every chunk's activations would be kept for the backward pass anyway.
    InferenceSplitBytes = 2 ** 31
    InferenceChunkBytes = 2 ** 29

    def __init__(self, FirstConvolutionType, InputChannels, HiddenChannels, ChannelsPerGroup, KernelSize):
        super(FeedForwardNetwork, self).__init__()

        self.LinearLayer1 = FirstConvolutionType(InputChannels, HiddenChannels, Centered=True)
        self.LinearLayer2 = Convolution(HiddenChannels, HiddenChannels, KernelSize=KernelSize, Groups=HiddenChannels // ChannelsPerGroup, Centered=True)
        self.LinearLayer3 = Convolution(HiddenChannels, InputChannels, KernelSize=1, Centered=True)
        self.NonLinearity = LeakyReLU()

    def forward(self, x, InputGain, ResidualGain):
        # The noise for the whole batch is drawn first, in one call, so the output does not depend on the split.
        Noise = self.LinearLayer1.SampleNoise(x) if isinstance(self.LinearLayer1, BiasedPointwiseConvolutionWithNoiseInjection) else None
        HiddenBytes = self.LinearLayer2.Weight.Weight.shape[0] * x[0, 0].numel() * x.element_size()
        if torch.is_grad_enabled() or x.shape[0] * HiddenBytes <= self.InferenceSplitBytes:
            return self.Evaluate(x, InputGain, ResidualGain, Noise)

        y = torch.empty_like(x)
        ChunkSize = max(1, self.InferenceChunkBytes // HiddenBytes)
        for Start in range(0, x.shape[0], ChunkSize):
            Chunk = slice(Start, Start + ChunkSize)
            y[Chunk] = self.Evaluate(x[Chunk], InputGain, ResidualGain, None if Noise is None else Noise[Chunk])

        return y

    def Evaluate(self, x, InputGain, ResidualGain, Noise):
        Gain = InputGain.view(1, -1, 1, 1)
        y = self.LinearLayer1(x, Gain=Gain) if Noise is None else self.LinearLayer1(x, Gain=Gain, Noise=Noise)
        y = self.LinearLayer2(self.NonLinearity(y))
        y = self.LinearLayer3(self.NonLinearity(y), Gain=ResidualGain.view(-1, 1, 1, 1))

        return x + y

class ResidualGroup(nn.Module):
    def __init__(self, InputChannels, BlockConstructors):
        super(ResidualGroup, self).__init__()

        self.Layers = nn.ModuleList([Block(**Arguments) for Block, Arguments in BlockConstructors])
        self.ParametrizedAlphas = nn.ModuleList([BoundedParameter(InputChannels) for _ in range(len(self.Layers))])

    def forward(self, x):
        AccumulatedVariance = torch.ones([], device=x.device)
        for ParametrizedAlpha, Layer in zip(self.ParametrizedAlphas, self.Layers):
            Alpha = ParametrizedAlpha()
            x = Layer(x, InputGain=torch.rsqrt(AccumulatedVariance), ResidualGain=Alpha)
            AccumulatedVariance = AccumulatedVariance + Alpha * Alpha

        return x, AccumulatedVariance

class UpsampleLayer(nn.Module):
    def __init__(self, InputChannels, OutputChannels, ResamplingFilter):
        super(UpsampleLayer, self).__init__()

        if InputChannels == OutputChannels:
            self.Resampler = InterpolativeUpsampler(ResamplingFilter)
        elif InputChannels in [2 * OutputChannels, 4 * OutputChannels]:
            self.Resampler = PolyphaseUpsampler(ResamplingFilter, ChannelRatio=InputChannels // OutputChannels)
        else:
            raise NotImplementedError('Unsupported channel ratio')

    def forward(self, x, Gain):
        x = x * Gain.view(1, -1, 1, 1)

        return self.Resampler(x)

class DownsampleLayer(nn.Module):
    def __init__(self, InputChannels, OutputChannels, ResamplingFilter):
        super(DownsampleLayer, self).__init__()

        if InputChannels == OutputChannels:
            self.Resampler = InterpolativeDownsampler(ResamplingFilter)
        elif OutputChannels in [2 * InputChannels, 4 * InputChannels]:
            self.Resampler = PolyphaseDownsampler(ResamplingFilter, ChannelRatio=OutputChannels // InputChannels)
        else:
            raise NotImplementedError('Unsupported channel ratio')

    def forward(self, x, Gain):
        x = self.Resampler(x * Gain.view(1, -1, 1, 1))

        return x

class GenerativeHead(nn.Module):
    def __init__(self, InputDimension, OutputChannels, HiddenChannels, ChannelsPerGroup, ResamplingFilter):
        super(GenerativeHead, self).__init__()

        self.LinearLayer1 = Linear(InputDimension + 1, HiddenChannels, Centered=True)
        self.LinearLayer2 = GenerativeBasis(HiddenChannels, ChannelsPerGroup)
        self.LinearLayer3 = Convolution(HiddenChannels, OutputChannels, KernelSize=1, Centered=True)
        self.NonLinearity = LeakyReLU()
        self.Resampler = InterpolativeUpsampler(ResamplingFilter)

    def forward(self, x):
        y = self.LinearLayer1(torch.cat([x, torch.ones_like(x[:, :1])], dim=1))
        y = self.LinearLayer2(self.NonLinearity(y))
        y = self.LinearLayer3(self.NonLinearity(y))

        return self.Resampler(y)

class DiscriminativeHead(nn.Module):
    def __init__(self, InputChannels, OutputDimension, HiddenChannels, ChannelsPerGroup, ResamplingFilter):
        super(DiscriminativeHead, self).__init__()

        self.LinearLayer1 = BiasedPointwiseConvolution(InputChannels, HiddenChannels, Centered=True)
        self.LinearLayer2 = DiscriminativeBasis(HiddenChannels, ChannelsPerGroup)
        self.LinearLayer3 = Linear(HiddenChannels, OutputDimension, Centered=True)
        self.NonLinearity = LeakyReLU()
        self.Resampler = InterpolativeDownsampler(ResamplingFilter)

    def forward(self, x, Gain):
        y = self.LinearLayer1(self.Resampler(x), Gain=Gain.view(1, -1, 1, 1))
        y = self.LinearLayer2(self.NonLinearity(y))
        y = self.LinearLayer3(self.NonLinearity(y))

        return y

def BuildResidualGroups(WidthPerStage, BlocksPerStage, FFNFirstConvolutionType, FFNWidthRatio, ChannelsPerConvolutionGroup, KernelSize):
    ResidualGroups = []
    for Width, Blocks in zip(WidthPerStage, BlocksPerStage):
        BlockConstructors = []
        for BlockType in Blocks:
            if BlockType == 'FFN':
                BlockConstructors += [(FeedForwardNetwork, dict(FirstConvolutionType=FFNFirstConvolutionType, InputChannels=Width, HiddenChannels=round(Width * FFNWidthRatio), ChannelsPerGroup=ChannelsPerConvolutionGroup, KernelSize=KernelSize))]
            else:
                raise NotImplementedError('Unknown block type')
        ResidualGroups += [ResidualGroup(Width, BlockConstructors)]
    return ResidualGroups

class Generator(nn.Module):
    def __init__(self, NoiseDimension, OutputChannels, WidthPerStage, BlocksPerStage, FFNWidthRatio, ChannelsPerConvolutionGroup, NumberOfClasses=None, ClassEmbeddingDimension=0, KernelSize=3, ResamplingFilter=[1, 2, 1]):
        super(Generator, self).__init__()

        self.MainLayers = nn.ModuleList(BuildResidualGroups(WidthPerStage, BlocksPerStage, BiasedPointwiseConvolutionWithNoiseInjection, FFNWidthRatio, ChannelsPerConvolutionGroup, KernelSize))
        self.TransitionLayers = nn.ModuleList([UpsampleLayer(WidthPerStage[x], WidthPerStage[x + 1], ResamplingFilter) for x in range(len(WidthPerStage) - 1)])

        self.Head = GenerativeHead(NoiseDimension + ClassEmbeddingDimension, WidthPerStage[0], round(WidthPerStage[0] * FFNWidthRatio), ChannelsPerConvolutionGroup, ResamplingFilter)
        self.AggregationLayer = Convolution(WidthPerStage[-1], OutputChannels, KernelSize=1)
        self.Gain = nn.Parameter(ComputeRandomPhaseGainMatchingBilinearInit(WidthPerStage, ResamplingFilter) * torch.ones([]))

        if NumberOfClasses is not None:
            self.EmbeddingLayer = ClassEmbedder(NumberOfClasses, ClassEmbeddingDimension)

    def forward(self, x, y=None):
        x = torch.cat([x, self.EmbeddingLayer(y)], dim=1) if hasattr(self, 'EmbeddingLayer') else x
        x = self.Head(x)

        for Layer, Transition in zip(self.MainLayers[:-1], self.TransitionLayers):
            x, AccumulatedVariance = Layer(x)
            x = Transition(x, Gain=torch.rsqrt(AccumulatedVariance))
        x, AccumulatedVariance = self.MainLayers[-1](x)

        return self.AggregationLayer(x, Gain=self.Gain * torch.rsqrt(AccumulatedVariance).view(1, -1, 1, 1))

class Discriminator(nn.Module):
    def __init__(self, InputChannels, WidthPerStage, BlocksPerStage, FFNWidthRatio, ChannelsPerConvolutionGroup, NumberOfClasses=None, ClassEmbeddingDimension=0, KernelSize=3, ResamplingFilter=[1, 2, 1]):
        super(Discriminator, self).__init__()

        self.MainLayers = nn.ModuleList(BuildResidualGroups(WidthPerStage, BlocksPerStage, BiasedPointwiseConvolution, FFNWidthRatio, ChannelsPerConvolutionGroup, KernelSize))
        self.TransitionLayers = nn.ModuleList([DownsampleLayer(WidthPerStage[x], WidthPerStage[x + 1], ResamplingFilter) for x in range(len(WidthPerStage) - 1)])

        self.Head = DiscriminativeHead(WidthPerStage[-1], 1 if NumberOfClasses is None else ClassEmbeddingDimension, round(WidthPerStage[-1] * FFNWidthRatio), ChannelsPerConvolutionGroup, ResamplingFilter)
        self.ExtractionLayer = Convolution(InputChannels, WidthPerStage[0], KernelSize=1)

        if NumberOfClasses is not None:
            self.EmbeddingLayer = ClassEmbedder(NumberOfClasses, ClassEmbeddingDimension)

    def forward(self, x, y=None):
        if hasattr(self, 'EmbeddingLayer'):
            y = self.EmbeddingLayer(y)
        x = self.ExtractionLayer(x)

        for Layer, Transition in zip(self.MainLayers[:-1], self.TransitionLayers):
            x, AccumulatedVariance = Layer(x)
            x = Transition(x, Gain=torch.rsqrt(AccumulatedVariance))
        x, AccumulatedVariance = self.MainLayers[-1](x)

        x = self.Head(x, Gain=torch.rsqrt(AccumulatedVariance))
        x = (x * y / math.sqrt(y.shape[1])).sum(dim=1, keepdim=True) if hasattr(self, 'EmbeddingLayer') else x

        return x.view(x.shape[0])
