# Copyright (c) 2024 Nick Huang, Aaron Gokaslan, Volodymyr Kuleshov, James Tompkin (R3GAN)
# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin (R3GAN2)
# SPDX-License-Identifier: MIT

import math
import torch
import torch.nn as nn

def CreateLowpassKernel(Weights, Inplace):
    Kernel = torch.tensor(Weights, dtype=torch.float32)
    if not Inplace:
        Kernel = nn.functional.pad(Kernel, [1, 0]) + nn.functional.pad(Kernel, [0, 1])
    Kernel = Kernel.view(-1, 1) * Kernel.view(1, -1)
    return Kernel / torch.sum(Kernel)

class InterpolativeUpsampler(nn.Module):
    def __init__(self, Filter):
        super(InterpolativeUpsampler, self).__init__()

        self.register_buffer('Kernel', CreateLowpassKernel(Filter, Inplace=False))
        self.FilterRadius = len(Filter) // 2

    def forward(self, x):
        # Transposed convolution needs reversed taps to match repetition + correlation.
        Kernel = 4 * self.Kernel.flip([0, 1]).view(1, 1, *self.Kernel.shape)
        y = nn.functional.conv_transpose2d(x.view(x.shape[0] * x.shape[1], 1, x.shape[2], x.shape[3]), Kernel, stride=2, padding=self.FilterRadius)

        return y.view(x.shape[0], x.shape[1], y.shape[2], y.shape[3])

class InterpolativeDownsampler(nn.Module):
    def __init__(self, Filter):
        super(InterpolativeDownsampler, self).__init__()

        self.register_buffer('Kernel', CreateLowpassKernel(Filter, Inplace=False))
        self.FilterRadius = len(Filter) // 2

    def forward(self, x):
        # Equivalent to correlation with the original filter, then 2x2 averaging.
        Kernel = self.Kernel.view(1, 1, *self.Kernel.shape)
        y = nn.functional.conv2d(x.view(x.shape[0] * x.shape[1], 1, x.shape[2], x.shape[3]), Kernel, stride=2, padding=self.FilterRadius)

        return y.view(x.shape[0], x.shape[1], y.shape[2], y.shape[3])

class PolyphaseUpsampler(nn.Module):
    def __init__(self, Filter, ChannelRatio):
        super(PolyphaseUpsampler, self).__init__()

        assert ChannelRatio in [2, 4]
        self.ChannelRatio = ChannelRatio
        self.register_buffer('Kernel', CreateLowpassKernel(Filter, Inplace=True))
        self.FilterRadius = len(Filter) // 2

    def forward(self, x):
        if self.ChannelRatio == 2:
            # Phase order: top-left, top-right, bottom-left, bottom-right.
            # Even output channels vary horizontally; odd channels vary vertically.
            Channels = torch.arange(x.shape[1] // 2, device=x.device)
            Phases = torch.tensor([[0, 1, 0, 1], [0, 0, 1, 1]], device=x.device)
            Indices = (2 * Channels[:, None] + Phases[Channels % 2]).flatten()
            x = x[:, Indices]

        x = nn.functional.pixel_shuffle(x, 2)
        Kernel = self.Kernel.view(1, 1, *self.Kernel.shape)
        y = nn.functional.conv2d(x.view(x.shape[0] * x.shape[1], 1, x.shape[2], x.shape[3]), Kernel, padding=self.FilterRadius)

        return y.view(*x.shape)

class PolyphaseDownsampler(nn.Module):
    def __init__(self, Filter, ChannelRatio):
        super(PolyphaseDownsampler, self).__init__()

        assert ChannelRatio in [2, 4]
        self.ChannelRatio = ChannelRatio
        self.register_buffer('Kernel', CreateLowpassKernel(Filter, Inplace=True))
        self.FilterRadius = len(Filter) // 2

    def forward(self, x):
        Kernel = self.Kernel.view(1, 1, *self.Kernel.shape)
        y = nn.functional.conv2d(x.view(x.shape[0] * x.shape[1], 1, x.shape[2], x.shape[3]), Kernel, padding=self.FilterRadius).view(*x.shape)
        y = nn.functional.pixel_unshuffle(y, 2)

        if self.ChannelRatio == 2:
            # Average rows for even input channels and columns for odd channels.
            Channels = torch.arange(x.shape[1], device=x.device)
            Phases = torch.tensor([[[0, 2], [1, 3]], [[0, 1], [2, 3]]], device=x.device)
            Indices = (4 * Channels[:, None, None] + Phases[Channels % 2]).flatten()
            y = y[:, Indices].view(y.shape[0], 2 * x.shape[1], 2, y.shape[2], y.shape[3]).mean(dim=2)

        return y

def ComputeRandomPhaseGainMatchingBilinearInit(WidthPerStage, ResamplingFilter=[1, 2, 1]):
    """Match the output variance of independent channels to repeated-channel initialization.

    For independent channels, impulse-response energies add. For identical
    repeated channels, the responses add before their energy is measured.
    Include the head upsampler and every transition, using full correlation
    to retain each response's complete support without image-boundary cropping.
    """
    Ratios = [InputChannels // OutputChannels for InputChannels, OutputChannels in zip(WidthPerStage[:-1], WidthPerStage[1:])]
    Repeat = math.prod(Ratios)
    if Repeat == 1:
        return 1.0

    Kernel = CreateLowpassKernel(ResamplingFilter, Inplace=True)
    Kernel = Kernel.view(1, 1, *Kernel.shape)
    AllPhases = ((0, 0), (0, 1), (1, 0), (1, 1))

    def PhasePaths(FinalChannel):
        Paths = []
        for Offset in range(Repeat):
            Channel = FinalChannel * Repeat + Offset
            Path = [AllPhases]  # The channel-preserving head upsampler.
            for Ratio in Ratios:
                OutputChannel, Position = divmod(Channel, Ratio)
                if Ratio == 1:
                    Phases = AllPhases
                elif Ratio == 2:
                    Phases = ((0, Position), (1, Position)) if OutputChannel % 2 == 0 else ((Position, 0), (Position, 1))
                else:
                    Phases = (AllPhases[Position],)
                Path.append(Phases)
                Channel = OutputChannel
            Paths.append(tuple(Path))
        return tuple(Paths)

    def ImpulseResponse(Path):
        x = torch.ones([1, 1, 1, 1])
        for Phases in Path:
            y = torch.zeros([1, 1, 2 * x.shape[2], 2 * x.shape[3]])
            for Row, Column in Phases:
                y[:, :, Row::2, Column::2] = x
            x = nn.functional.conv2d(y, Kernel, padding=Kernel.shape[-1] - 1)
        return x

    Cache = {}
    BilinearEnergy = torch.zeros([])
    RandomEnergy = torch.zeros([])
    for FinalChannel in range(WidthPerStage[-1]):
        Paths = PhasePaths(FinalChannel)
        if Paths not in Cache:
            Responses = torch.cat([ImpulseResponse(Path) for Path in Paths])
            Cache[Paths] = (Responses.sum(dim=0).square().sum(), Responses.square().sum())
        BilinearEnergy = BilinearEnergy + Cache[Paths][0]
        RandomEnergy = RandomEnergy + Cache[Paths][1]

    return torch.sqrt(BilinearEnergy / RandomEnergy).item()
