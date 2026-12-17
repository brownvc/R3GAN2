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

    def ZeroCenteredGradientPenalty(self, InputSamples, DiscriminatorSamples, Conditions):
        Logits, Cache = self.Discriminator.forward_with_cache(DiscriminatorSamples, Conditions)
        Gradient = self.Discriminator.explicit_vjp(torch.ones_like(Logits), Cache)
        if DiscriminatorSamples is not InputSamples:
            # Autograd is needed only through the external augmentation.
            Gradient, = torch.autograd.grad(outputs=DiscriminatorSamples, inputs=InputSamples,
                grad_outputs=Gradient, create_graph=True, retain_graph=True)
        return Logits, Gradient.square().sum([1, 2, 3])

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

        if R1Gamma > 0:
            RealLogits, R1Penalty = self.ZeroCenteredGradientPenalty(RealSamples, TransformedRealSamples, Conditions)
        else:
            RealLogits = self.Discriminator(TransformedRealSamples, Conditions)
            R1Penalty = torch.zeros_like(RealLogits)
        if R2Gamma > 0:
            FakeLogits, R2Penalty = self.ZeroCenteredGradientPenalty(FakeSamples, TransformedFakeSamples, Conditions)
        else:
            FakeLogits = self.Discriminator(TransformedFakeSamples, Conditions)
            R2Penalty = torch.zeros_like(FakeLogits)

        RelativisticLogits = RealLogits - FakeLogits
        AdversarialLoss = nn.functional.softplus(-RelativisticLogits)

        DiscriminatorLoss = AdversarialLoss + (R1Gamma / 2) * R1Penalty + (R2Gamma / 2) * R2Penalty
        (Scale * DiscriminatorLoss.mean()).backward()

        return [x.detach() for x in [AdversarialLoss, RelativisticLogits, R1Penalty, R2Penalty]]
