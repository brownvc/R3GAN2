# Copyright (c) 2024 Nick Huang, Aaron Gokaslan, Volodymyr Kuleshov, James Tompkin (R3GAN)
# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin (R3GAN2)
# SPDX-License-Identifier: MIT

"""Loss functions."""

from torch_utils import training_stats
from R3GAN2.Trainer import AdversarialTraining
import torch

#----------------------------------------------------------------------------

class R3GANLoss:
    def __init__(self, G, D, augment_pipe=None):
        if augment_pipe is not None:
            self.trainer = AdversarialTraining(G, D, augment_pipe)
        else:
            self.trainer = AdversarialTraining(G, D)
        
    def accumulate_gradients(self, phase, real_img, real_c, gen_z, gamma, gain):
        # G
        if phase == 'G':
            AdversarialLoss, RelativisticLogits = self.trainer.AccumulateGeneratorGradients(gen_z, real_img, real_c, Scale=gain)
            
            training_stats.report('Loss/scores/fake', RelativisticLogits)
            training_stats.report('Loss/signs/fake', RelativisticLogits.sign())
            training_stats.report('Loss/G/loss', AdversarialLoss)
            
            training_stats.report('Progress/generator_gain', self.trainer.Generator.Model.Gain)
            
            for i, l in enumerate(self.trainer.Generator.Model.MainLayers):
                for j, a in enumerate(l.ParametrizedAlphas):
                    Alpha = torch.abs(a())
                    training_stats.report('ResidualG/'+str(i)+'/'+str(j), Alpha.mean())
            
        # D
        if phase == 'D':
            # gamma controls R1; R2 regularization is disabled for this configuration.
            AdversarialLoss, RelativisticLogits, R1Penalty, _ = self.trainer.AccumulateDiscriminatorGradients(gen_z, real_img, real_c, R1Gamma=gamma, R2Gamma=0, Scale=gain)
            
            training_stats.report('Loss/scores/real', RelativisticLogits)
            training_stats.report('Loss/signs/real', RelativisticLogits.sign())
            training_stats.report('Loss/D/loss', AdversarialLoss)
            training_stats.report('Loss/r1_penalty', R1Penalty)
            
            for i, l in enumerate(self.trainer.Discriminator.Model.MainLayers):
                for j, a in enumerate(l.ParametrizedAlphas):
                    Alpha = torch.abs(a())
                    training_stats.report('ResidualD/'+str(i)+'/'+str(j), Alpha.mean())
            
#----------------------------------------------------------------------------
