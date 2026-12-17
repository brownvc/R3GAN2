# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

"""Complete model-entry requirements, using metadata rather than huge activations."""
import sys
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import torch
from _gates import Gates
from application_fixture import models, batch
from R3GAN2.kernels import install_kernels, api as K, install as I
from R3GAN2.kernels.contract import FFNSpec, ResampleSpec, HeadConvSpec
from R3GAN2.kernels.errors import UnsupportedOperation

G = Gates('test_runtime_invocation', verbose=True)
g, d = models((128,))
install_kernels(g, d)
dev = next(d.parameters()).device
G.route('arch', K.ready(dev).arch)

class Metadata:
    def __init__(self, shape, device=dev, dtype=torch.float32, layout=True, pointer=256):
        self.shape, self.device, self.dtype = shape, device, dtype
        self.ndim, self.is_cuda = len(shape), device.type == 'cuda'
        self.layout, self.pointer = layout, pointer
    def is_contiguous(self, **kwargs): return self.layout
    def data_ptr(self): return self.pointer

is_tensor = torch.is_tensor
def rejected(name, call, reason, preceding):
    with patch.object(torch, 'is_tensor', lambda t: isinstance(t, Metadata) or is_tensor(t)), \
         patch.object(preceding, 'forward', side_effect=AssertionError('numerical work before rejection')) as spy:
        try:
            call()
        except UnsupportedOperation as error:
            G.gate(name, reason in str(error) and spy.call_count == 0, str(error))
        except Exception as error:
            G.gate(name, False, repr(error))
        else:
            G.gate(name, False, 'request accepted')

entries = [('G', g.Model.forward, g.Model.Head, (65536, 32)),
           ('D', d.Model.forward, d.Model.ExtractionLayer, (65536, 32, 8, 8)),
           ('prepare', d.Model._prepare_inputs, d.Model.ExtractionLayer, (65536, 32, 8, 8)),
           ('full-cache', d.Model.forward_with_cache, d.Model.ExtractionLayer, (65536, 32, 8, 8))]
for label, net in [('G', g), ('D', d)]:
    specs = net.Model.forward.data.specs
    G.gate(label + ' all descriptor types', {type(s) for s in specs} == {FFNSpec, ResampleSpec, HeadConvSpec})
    for spec in specs:
        if isinstance(spec, FFNSpec):
            K._check_spec(K.ready(dev), I._with_batch(spec, 65536))
            G.gate(label + ' huge FFN fits int32', spec.cin == 128 and spec.hidden == 256 and
                   65536 * spec.hidden * spec.res**2 == 1073741824)
for label, entry, preceding, shape in entries:
    rejected(label + ' omitted resampler regression', lambda: entry(Metadata(shape)), '65535', preceding)

# A bad late descriptor must be caught before the head/extraction can start.
for label, entry, preceding, shape in entries:
    owner = g.Model if label == 'G' else d.Model
    binding = owner.forward if label == 'G' else owner._prepare_inputs
    original = binding.data
    for kind in (HeadConvSpec, ResampleSpec):
        selected = next(s for s in original.specs if isinstance(s, kind))
        bad = replace(selected, groups=0) if kind is HeadConvSpec else replace(selected, ratio=3)
        binding.data = replace(original, specs=tuple(bad if s is selected else s for s in original.specs))
        try:
            rejected(label + ' late ' + kind.__name__, lambda: entry(Metadata((2, *shape[1:]))),
                     'head convolution' if kind is HeadConvSpec else 'channel ratio', preceding)
        finally:
            binding.data = original

for name, x, reason in [
    ('device', Metadata((2, 32), device=torch.device('cuda', dev.index + 1)), 'installed CUDA device'),
    ('dtype', Metadata((2, 32), dtype=torch.bfloat16), 'fp32'),
    ('rank', Metadata((2, 32, 1)), 'rank'),
    ('channels', Metadata((2, 31)), 'channels'),
    ('layout', Metadata((2, 32), layout=False), 'layout'),
    ('alignment', Metadata((2, 32), pointer=257), 'alignment'),
    ('empty', Metadata((0, 32)), 'positive'),
]: rejected(name, lambda: g.Model(x), reason, g.Model.Head)
rejected('resolution', lambda: d.Model(Metadata((2,32,16,16))), 'resolution', d.Model.ExtractionLayer)
rejected('8x8 odd batch retained', lambda: d.Model(Metadata((3,32,8,8))), 'even', d.Model.ExtractionLayer)

# Check actual transitions separately from head resamplers.
g2, d2 = models((128, 128))
install_kernels(g2, d2, g_batch_gpu=4, d_batch_gpu=6)
for net in (g2, d2):
    b = net.Model._prepare_inputs if net is d2 else net.Model.forward
    original = b.data
    transition = next(s for s in original.specs if isinstance(s, ResampleSpec) and s.dtype is torch.bfloat16)
    b.data = replace(original, specs=tuple(replace(s, ratio=3) if s is transition else s for s in original.specs))
    try:
        is_d = net is d2
        rejected(('D' if is_d else 'G') + ' transition before work',
                 lambda: net.Model(Metadata((2,32,16,16) if is_d else (2,32))), 'channel ratio',
                 net.Model.ExtractionLayer if is_d else net.Model.Head)
    finally: b.data = original
for n in (2, 6, 4):
    z, x, c = batch(g2, n)
    with torch.no_grad(), patch.object(K, 'ffn_forward', wraps=K.ffn_forward) as designated:
        yy, dd = g2(z,c), d2(x,c)
    G.gate(f'actual batch {n} reaches designated FFN', yy.shape[0] == dd.shape[0] == n and designated.call_count == 4)

# Standalone extraction has no 8x8 FFN or even-batch restriction.
v = torch.randn(1,128,3,5,device=dev,dtype=torch.bfloat16).contiguous(memory_format=torch.channels_last)
image = torch.randn(1,32,3,5,device=dev)
dx = d.Model._extraction_vjp(v, (tuple(image.shape), image.dtype, image.is_contiguous(memory_format=torch.channels_last)))
G.gate('standalone extraction odd batch and other geometry', dx.shape == image.shape and dx.dtype == image.dtype)

# Conditional metadata must reject before embedding/weight preparation.
from training.networks import Generator, Discriminator
common = dict(c_dim=3, img_resolution=8, img_channels=32, BlocksPerStage=[['FFN']],
              WidthPerStage=[128], FFNWidthRatio=2, ChannelsPerConvolutionGroup=32)
gc = Generator(NoiseDimension=32, ClassEmbeddingDimension=16, **common).to(dev)
dc = Discriminator(ClassEmbeddingDimension=32, **common).to(dev)
install_kernels(gc, dc)
for net, shape in ((gc,(2,32)), (dc,(2,32,8,8))):
    for condition in (None, Metadata((3,3)), Metadata((2,4)), Metadata((2,3),dtype=torch.bfloat16),
                      Metadata((2,3),device=torch.device('cpu')), Metadata((2,3),layout=False)):
        rejected(type(net).__name__ + ' condition ' + repr(condition), lambda: net.Model(Metadata(shape),condition),
                 'conditioning', net.Model.EmbeddingLayer)
    with torch.no_grad():
        out = net(torch.randn(shape,device=dev),torch.randn(2,3,device=dev))
    G.gate(type(net).__name__ + ' valid conditioning', out.shape[0] == 2)
sys.exit(G.finish())
