# Copyright (c) 2024 Nick Huang, Aaron Gokaslan, Volodymyr Kuleshov, James Tompkin (R3GAN)
# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin (R3GAN2)
# SPDX-License-Identifier: MIT

"""Model structure and full-discriminator VJP composition.

The installed kernels own mixed-precision arithmetic. Constructor names and
parameter paths intentionally remain stable for state dictionaries.
"""
import math
import torch
import torch.nn as nn
from .Resamplers import (
    InterpolativeUpsampler, InterpolativeDownsampler,
    PolyphaseUpsampler, PolyphaseDownsampler,
    ComputeRandomPhaseGainMatchingBilinearInit,
)
from .MagnitudePreservingLayers import (
    LeakyReLU, Convolution, Linear, BiasedPointwiseConvolution,
    BiasedPointwiseConvolutionWithNoiseInjection, GenerativeBasis,
    DiscriminativeBasis, BoundedParameter, ClassEmbedder,
)


def ToChannelsLast(x):
    if x is not None and x.ndim == 4:
        return x.contiguous(memory_format=torch.channels_last)
    return x

def ToNCHWContiguous(x):
    if x is not None and x.ndim == 4:
        return x.contiguous()
    return x

class FeedForwardNetwork(nn.Module):

    def __init__(self, FirstConvolutionType, InputChannels, HiddenChannels, ChannelsPerGroup, KernelSize):
        super(FeedForwardNetwork, self).__init__()

        self.LinearLayer1 = FirstConvolutionType(InputChannels, HiddenChannels, Centered=True)
        self.LinearLayer2 = Convolution(HiddenChannels, HiddenChannels, KernelSize=KernelSize, Groups=HiddenChannels // ChannelsPerGroup, Centered=True)
        self.LinearLayer3 = Convolution(HiddenChannels, InputChannels, KernelSize=1, Centered=True)
        self.NonLinearity = LeakyReLU()

    def forward(self, x, InputGain, ResidualGain):
        raise NotImplementedError


    def forward_with_cache(self, x, InputGain, ResidualGain):
        raise NotImplementedError


    def explicit_vjp(self, v, cache):
        raise NotImplementedError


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

    def forward_with_cache(self, x):
        """Forward with per-block caches for explicit_vjp()."""
        AccumulatedVariance = torch.ones([], device=x.device)
        Caches = []
        for ParametrizedAlpha, Layer in zip(self.ParametrizedAlphas, self.Layers):
            Alpha = ParametrizedAlpha()
            InputGain = torch.rsqrt(AccumulatedVariance)
            x, Cache = Layer.forward_with_cache(x, InputGain=InputGain, ResidualGain=Alpha)
            NewAccumulatedVariance = AccumulatedVariance + Alpha * Alpha
            Caches.append(Cache)
            AccumulatedVariance = NewAccumulatedVariance

        return x, AccumulatedVariance, Caches

    def explicit_vjp(self, v, Caches):
        """Propagate a cotangent through this residual group in reverse."""
        for Cache in reversed(Caches):
            v = Cache['Layer'].explicit_vjp(v, Cache)
        return v


class UpsampleLayer(nn.Module):

    def __init__(self, InputChannels, OutputChannels, ResamplingFilter):
        super(UpsampleLayer, self).__init__()

        if InputChannels == OutputChannels:
            self.ChannelRatio = 1
            self.Resampler = InterpolativeUpsampler(ResamplingFilter)

        elif InputChannels == 2 * OutputChannels:
            self.ChannelRatio = 2
            self.Resampler = PolyphaseUpsampler(
                ResamplingFilter,
                ChannelRatio=2,
            )

        elif InputChannels == 4 * OutputChannels:
            self.ChannelRatio = 4
            self.Resampler = PolyphaseUpsampler(
                ResamplingFilter,
                ChannelRatio=4,
            )

        else:
            raise ValueError(
                f"Unsupported upsample shape: "
                f"{InputChannels} -> {OutputChannels}. "
                "InputChannels / OutputChannels must be 1, 2, or 4."
            )

    def forward(self, x, Gain):
        return self.Resampler(x, channel_gain=Gain)


class DownsampleLayer(nn.Module):

    def __init__(self, InputChannels, OutputChannels, ResamplingFilter):
        super(DownsampleLayer, self).__init__()

        if OutputChannels == InputChannels:
            self.ChannelRatio = 1
            self.Resampler = InterpolativeDownsampler(ResamplingFilter)

        elif OutputChannels == 2 * InputChannels:
            self.ChannelRatio = 2
            self.Resampler = PolyphaseDownsampler(
                ResamplingFilter,
                ChannelRatio=2,
            )

        elif OutputChannels == 4 * InputChannels:
            self.ChannelRatio = 4
            self.Resampler = PolyphaseDownsampler(
                ResamplingFilter,
                ChannelRatio=4,
            )

        else:
            raise ValueError(
                f"Unsupported downsample shape: "
                f"{InputChannels} -> {OutputChannels}. "
                "OutputChannels / InputChannels must be 1, 2, or 4."
            )

    def forward(self, x, Gain):
        return self.Resampler(x, channel_gain=Gain)

    def forward_with_cache(self, x, Gain):
        y = self.Resampler(x, channel_gain=Gain)
        cache = dict(
            x_shape=x.shape,
            Gain=Gain,
        )
        return y, cache

    def explicit_vjp(self, v, cache):
        return self.Resampler.explicit_vjp(
            v,
            input_shape=cache["x_shape"],
            channel_gain=cache["Gain"],
        )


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

        # Move the NCHW -> NHWC boundary into the head: the basis/1x1
        # island remains NCHW, but the head upsample itself now runs on
        # channels_last and the entire generator trunk stays channels_last.
        y = ToChannelsLast(y)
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
        # Move the NHWC -> NCHW boundary into the head.  The final residual
        # stage supplies channels_last activations; the head downsample keeps
        # that layout and folds Gain into the resampler.  We then switch to
        # NCHW for the 4x4 basis/linear head island.
        x = ToChannelsLast(x)
        y = self.Resampler(x, channel_gain=Gain)
        y = ToNCHWContiguous(y)
        y = self.LinearLayer1(y)
        y = self.LinearLayer2(self.NonLinearity(y))
        y = self.LinearLayer3(self.NonLinearity(y))

        return y

    def forward_with_cache(self, x, Gain):
        """Forward with cache for explicit VJP.

        Forward order is intentionally identical to forward():
            x_cl -> Resampler(channel_gain=Gain) -> NCHW copy
                 -> biased 1x1 -> lrelu -> basis -> lrelu -> linear.

        In particular, Gain is not also passed to LinearLayer1.  This keeps the
        gain application boundary consistent between ordinary forward and the
        explicit VJP path.
        """
        x = ToChannelsLast(x)
        r_cl = self.Resampler(x, channel_gain=Gain)
        r = ToNCHWContiguous(r_cl)
        y1 = self.LinearLayer1(r)
        a1 = self.NonLinearity(y1)

        y2 = self.LinearLayer2(a1)
        a2 = self.NonLinearity(y2)

        y3 = self.LinearLayer3(a2)

        cache = dict(
            x_shape=x.shape,
            Gain=Gain,
            y1=y1,
            y2=y2,
        )
        return y3, cache

    def explicit_vjp(self, v, cache):
        raise NotImplementedError


def BuildResidualGroups(WidthPerStage, BlocksPerStage, FFNFirstConvolutionType, FFNWidthRatio, ChannelsPerConvolutionGroup, KernelSize):
    if not WidthPerStage or len(WidthPerStage) != len(BlocksPerStage):
        raise ValueError("WidthPerStage and BlocksPerStage must have the same nonzero length")
    if any(width <= 0 for width in WidthPerStage) or any(not blocks for blocks in BlocksPerStage):
        raise ValueError("Every stage must have positive width and at least one FFN")
    ResidualGroups = []
    for Width, Blocks in zip(WidthPerStage, BlocksPerStage):
        BlockConstructors = []
        for BlockType in Blocks:
            if BlockType == 'FFN':
                BlockConstructors += [(FeedForwardNetwork, dict(
                    FirstConvolutionType=FFNFirstConvolutionType,
                    InputChannels=Width,
                    HiddenChannels=round(Width * FFNWidthRatio),
                    ChannelsPerGroup=ChannelsPerConvolutionGroup,
                    KernelSize=KernelSize,
                ))]
            else:
                raise NotImplementedError('Unknown block type')
        ResidualGroups += [ResidualGroup(Width, BlockConstructors)]
    return ResidualGroups

class Generator(nn.Module):

    def __init__(self, NoiseDimension, OutputChannels, WidthPerStage, BlocksPerStage, FFNWidthRatio, ChannelsPerConvolutionGroup, NumberOfClasses=None, ClassEmbeddingDimension=0, KernelSize=3, ResamplingFilter=[1, 2, 1]):
        super(Generator, self).__init__()
        if NumberOfClasses is None:
            ClassEmbeddingDimension = 0
        elif NumberOfClasses < 1 or ClassEmbeddingDimension < 1:
            raise ValueError("Conditional models require positive class and embedding dimensions")


        self.MainLayers = nn.ModuleList(BuildResidualGroups(WidthPerStage, BlocksPerStage, BiasedPointwiseConvolutionWithNoiseInjection, FFNWidthRatio, ChannelsPerConvolutionGroup, KernelSize))
        self.TransitionLayers = nn.ModuleList([UpsampleLayer(WidthPerStage[x], WidthPerStage[x + 1], ResamplingFilter) for x in range(len(WidthPerStage) - 1)])


        self.Head = GenerativeHead(NoiseDimension + ClassEmbeddingDimension, WidthPerStage[0], round(WidthPerStage[0] * FFNWidthRatio), ChannelsPerConvolutionGroup, ResamplingFilter)
        self.AggregationLayer = Convolution(WidthPerStage[-1], OutputChannels, KernelSize=1)
        InitialGain = ComputeRandomPhaseGainMatchingBilinearInit(WidthPerStage=WidthPerStage, ResamplingFilter=ResamplingFilter, IncludeHeadUpsampler=True)
        self.Gain = nn.Parameter(InitialGain * torch.ones([]))

        if NumberOfClasses is not None:
            self.EmbeddingLayer = ClassEmbedder(NumberOfClasses, ClassEmbeddingDimension)

    def forward(self, x, y=None):
        raise NotImplementedError


class Discriminator(nn.Module):

    def __init__(self, InputChannels, WidthPerStage, BlocksPerStage, FFNWidthRatio, ChannelsPerConvolutionGroup, NumberOfClasses=None, ClassEmbeddingDimension=0, KernelSize=3, ResamplingFilter=[1, 2, 1]):
        super(Discriminator, self).__init__()
        if NumberOfClasses is None:
            ClassEmbeddingDimension = 0
        elif NumberOfClasses < 1 or ClassEmbeddingDimension < 1:
            raise ValueError("Conditional models require positive class and embedding dimensions")


        self.MainLayers = nn.ModuleList(BuildResidualGroups(WidthPerStage, BlocksPerStage, BiasedPointwiseConvolution, FFNWidthRatio, ChannelsPerConvolutionGroup, KernelSize))
        self.TransitionLayers = nn.ModuleList([DownsampleLayer(WidthPerStage[x], WidthPerStage[x + 1], ResamplingFilter) for x in range(len(WidthPerStage) - 1)])


        self.Head = DiscriminativeHead(WidthPerStage[-1], 1 if NumberOfClasses is None else ClassEmbeddingDimension, round(WidthPerStage[-1] * FFNWidthRatio), ChannelsPerConvolutionGroup, ResamplingFilter)
        self.ExtractionLayer = Convolution(InputChannels, WidthPerStage[0], KernelSize=1)

        if NumberOfClasses is not None:
            self.EmbeddingLayer = ClassEmbedder(NumberOfClasses, ClassEmbeddingDimension)

    def forward(self, x, y=None):
        raise NotImplementedError


    def _prepare_inputs(self, x, y=None):
        raise NotImplementedError

    def _extraction_vjp(self, v, input_spec):
        raise NotImplementedError

    def forward_with_cache(self, x, y=None):
        input_spec = (tuple(x.shape), x.dtype, x.is_contiguous(memory_format=torch.channels_last))
        x, y = self._prepare_inputs(x, y)
        stage_caches, transition_caches = [], []
        for i, group in enumerate(self.MainLayers):
            x, variance, cache = group.forward_with_cache(x)
            stage_caches.append(cache)
            if i < len(self.TransitionLayers):
                x, cache = self.TransitionLayers[i].forward_with_cache(x, Gain=torch.rsqrt(variance))
                transition_caches.append(cache)
        head_out, head_cache = self.Head.forward_with_cache(x, Gain=torch.rsqrt(variance))
        logits = (head_out * y / math.sqrt(y.shape[1])).sum(dim=1) if hasattr(self, 'EmbeddingLayer') else head_out.view(-1)
        return logits, dict(stages=stage_caches, transitions=transition_caches,
                            head=head_cache, conditions=y, input_spec=input_spec)

    def explicit_vjp(self, v, cache):
        y = cache['conditions']
        v = v.view(-1, 1)
        if hasattr(self, 'EmbeddingLayer'):
            # Reverse projection operations: divide first, then multiply.
            v = (v / math.sqrt(y.shape[1])) * y
        v = self.Head.explicit_vjp(v, cache['head'])
        for i in reversed(range(len(self.MainLayers))):
            v = self.MainLayers[i].explicit_vjp(v, cache['stages'][i])
            if i:
                v = self.TransitionLayers[i - 1].explicit_vjp(v, cache['transitions'][i - 1])
        return self._extraction_vjp(v, cache['input_spec'])

