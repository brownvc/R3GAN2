# Copyright (c) 2024 Nick Huang, Aaron Gokaslan, Volodymyr Kuleshov, James Tompkin (R3GAN)
# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin (R3GAN2)
# SPDX-License-Identifier: MIT

import torch.nn as nn
import copy
import R3GAN2.Networks

class Generator(nn.Module):
    def __init__(self, *args, **kw):
        super(Generator, self).__init__()
        
        config = copy.deepcopy(kw)
        del config['c_dim']
        del config['img_resolution']
        del config['img_channels']
        
        if kw['c_dim'] != 0:
            config['NumberOfClasses'] = kw['c_dim']
        
        config['OutputChannels'] = kw['img_channels']
        
        self.Model = R3GAN2.Networks.Generator(*args, **config)
        self.z_dim = kw['NoiseDimension']
        self.c_dim = kw['c_dim']
        self.img_resolution = kw['img_resolution']
        
    def forward(self, x, c):
        return self.Model(x, c)
    
class Discriminator(nn.Module):
    def __init__(self, *args, **kw):
        super(Discriminator, self).__init__()
        
        config = copy.deepcopy(kw)
        del config['c_dim']
        del config['img_resolution']
        del config['img_channels']
        
        if kw['c_dim'] != 0:
            config['NumberOfClasses'] = kw['c_dim']
            
        config['InputChannels'] = kw['img_channels']
        
        self.Model = R3GAN2.Networks.Discriminator(*args, **config)
        
    def forward(self, x, c):
        return self.Model(x, c)

    def forward_with_cache(self, x, c):
        return self.Model.forward_with_cache(x, c)

    def explicit_vjp(self, v, cache):
        return self.Model.explicit_vjp(v, cache)
