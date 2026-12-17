# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

"""Versioned one-bit slope state shared by SM100 forward and backward.

Layout: uint8 [C/64][N*H*W][8], matching the forward GEMM sidecar.
Both producers record the sign bit of their stored BF16 result, including -0.
The state owns no activation tensor and orders cross-stream mask consumers.
"""
from dataclasses import dataclass,field,InitVar
import torch
from .errors import UnsupportedOperation
from .tensor import StreamReady,tensor_version

def selection(ready, shape, *, cached, needs_backward, needs_parameters):
    """All supported shapes use masks when backward or an explicit cache needs them."""
    return bool(getattr(ready.gconv, "PACKED_SLOPES", False) and (cached or needs_backward))

@dataclass(frozen=True,eq=False)
class SignState:
    bits: torch.Tensor
    shape: tuple
    kind: int
    publication: InitVar[object]=None
    _snapshot: tuple=field(init=False,repr=False)
    _ready: object=field(init=False,repr=False)
    _metadata_identity: tuple=field(init=False,repr=False)

    def __post_init__(self,publication=None):
        self._check_layout()
        object.__setattr__(self,'_snapshot',self._stamp())
        object.__setattr__(self,'_metadata_identity',(self.shape,self.kind))
        object.__setattr__(self,'_ready',publication if publication is not None else StreamReady(self.bits.device))

    def _stamp(self):
        t=self.bits
        return (tensor_version(t),t.data_ptr(),tuple(t.shape),tuple(t.stride()),t.dtype,t.device,self.shape,self.kind)

    def _check_layout(self):
        t=self.bits
        if (type(self.shape) is not tuple or len(self.shape)!=4 or
            any(type(v) is not int or v<1 for v in self.shape) or type(self.kind) is not int or self.kind != 0):
            raise UnsupportedOperation('packed slope: invalid shape/layout metadata')
        n,c,h,w=self.shape
        if c%128 or not ((h==8 and w==8 and n%2==0) or (h%16==0 and w%8==0)):
            raise UnsupportedOperation('packed slope: geometry outside the SM100 convolution contract')
        required=n*c*h*w//8
        if not (torch.is_tensor(t) and t.is_cuda and t.dtype is torch.uint8 and t.is_contiguous()
                and t.numel()==required and t.data_ptr()%16==0 and tensor_version(t) is not None):
            raise UnsupportedOperation('packed slope: invalid mask storage, alignment, or mutation version')

    def validate(self,shape=None,device=None):
        if (self.shape is not self._metadata_identity[0] or self.kind is not self._metadata_identity[1]
                or self._stamp()!=self._snapshot):
            raise UnsupportedOperation('packed slope: stale mask or metadata')
        # An unchanged complete stamp preserves the construction-time layout checks.
        if shape is not None and tuple(shape)!=self.shape:
            raise UnsupportedOperation('packed slope: shape mismatch')
        if device is not None and device!=self.bits.device:
            raise UnsupportedOperation('packed slope: device mismatch')

    def use(self,shape=None,device=None):
        self.validate(shape,device)
        self._ready.use(self.bits)
        return self.bits
