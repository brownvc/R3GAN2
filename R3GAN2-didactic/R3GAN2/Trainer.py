# Copyright (c) 2024 Nick Huang, Aaron Gokaslan, Volodymyr Kuleshov, James Tompkin (R3GAN)
# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin (R3GAN2)
# SPDX-License-Identifier: MIT

import torch
import torch.nn as nn

class AdversarialTraining:
    def __init__(self, Generator, Discriminator, Preprocessor=lambda x: x):
        # Model/parameter freezing is handled by training_loop.py.
        self.Generator = Generator
        self.Discriminator = Discriminator
        self.Preprocessor = Preprocessor

    @staticmethod
    def ZeroCenteredGradientPenalty(Samples, Critics):
        Gradient, = torch.autograd.grad(outputs=Critics.sum(), inputs=Samples, create_graph=True)
        return Gradient.square().sum([1, 2, 3])

    def AccumulateGeneratorGradients(self, Noise, RealSamples, Conditions, Scale=1):
        FakeSamples = self.Generator(Noise, Conditions)
        RealSamples = RealSamples.detach()
        TransformedFakeSamples, TransformedRealSamples = self.Preprocessor([FakeSamples, RealSamples])

        FakeLogits = self.Discriminator(TransformedFakeSamples, Conditions)
        RealLogits = self.Discriminator(TransformedRealSamples, Conditions)

        RelativisticLogits = FakeLogits - RealLogits
        AdversarialLoss = nn.functional.softplus(-RelativisticLogits)

        (Scale * AdversarialLoss.mean()).backward()

        return [x.detach() for x in [AdversarialLoss, RelativisticLogits]]

    def AccumulateDiscriminatorGradients(self, Noise, RealSamples, Conditions, R1Gamma, *, R2Gamma=0, Scale=1):
        RealSamples = RealSamples.detach().requires_grad_(R1Gamma > 0)
        FakeSamples = self.Generator(Noise, Conditions).detach().requires_grad_(R2Gamma > 0)
        TransformedRealSamples, TransformedFakeSamples = self.Preprocessor([RealSamples, FakeSamples])

        RealLogits = self.Discriminator(TransformedRealSamples, Conditions)
        FakeLogits = self.Discriminator(TransformedFakeSamples, Conditions)

        R1Penalty = AdversarialTraining.ZeroCenteredGradientPenalty(RealSamples, RealLogits) if R1Gamma > 0 else torch.zeros_like(RealLogits)
        R2Penalty = AdversarialTraining.ZeroCenteredGradientPenalty(FakeSamples, FakeLogits) if R2Gamma > 0 else torch.zeros_like(FakeLogits)

        RelativisticLogits = RealLogits - FakeLogits
        AdversarialLoss = nn.functional.softplus(-RelativisticLogits)

        DiscriminatorLoss = AdversarialLoss + (R1Gamma / 2) * R1Penalty + (R2Gamma / 2) * R2Penalty
        (Scale * DiscriminatorLoss.mean()).backward()

        return [x.detach() for x in [AdversarialLoss, RelativisticLogits, R1Penalty, R2Penalty]]
