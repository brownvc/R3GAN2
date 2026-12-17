# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

"""Image-boundary GEMMs: original R1 autograd, fixed precision, no convolutions."""
import sys
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
import torch
from _gates import Gates
from ffn_fixture import cl,set_precision_policy,rel_l2,bw
from R3GAN2.kernels.ops.cublas_1x1 import image_projection, image_input_vjp
from R3GAN2.kernels.errors import UnsupportedOperation

G=Gates("test_image_projection",verbose=True)
set_precision_policy()
for extraction in (False,True):
    for n,h,c,o in ((2,8,32,128),(4,16,128,32),(2,32,32,256)):
        dtype=torch.float32 if extraction else torch.bfloat16
        x=cl(n,c,h,h,dtype=dtype).requires_grad_()
        w=torch.randn(o,c,1,1,device='cuda').requires_grad_()
        v=cl(n,o,h,h,dtype=torch.bfloat16 if extraction else torch.float32,seed=8).requires_grad_()
        label=f"{extraction}/{n},{h},{c},{o}"
        with (patch.object(torch.nn.functional,'conv2d',side_effect=AssertionError('convolution')),
              patch.object(torch.nn.functional,'conv_transpose2d',side_effect=AssertionError('convolution'))):
            y=image_projection(x,w,extraction=extraction)
            dx,=torch.autograd.grad(y,x,v,create_graph=True,retain_graph=True)
            u=cl(n,c,h,h,dtype=x.dtype,seed=19)
            dw,dv=torch.autograd.grad(dx,(w,v),u,retain_graph=True)
            explicit=image_input_vjp(v,w,extraction=extraction)
            explicit_dw,explicit_dv=torch.autograd.grad(explicit,(w,v),u)
        G.gate(label+"/explicit input VJP matches autograd bitwise",bw(explicit,dx)==0)
        G.gate(label+"/explicit R1 gradients match autograd bitwise",bw(explicit_dw,dw)==0 and bw(explicit_dv,dv)==0)
        # Independent fp64 oracle over the identical quantized operands and
        # cotangents; raw/effective-weight gradient keeps its fp32 output.
        xx=x.detach().bfloat16().double().requires_grad_()
        ww=w.detach().bfloat16().double().requires_grad_()
        vv=v.detach().bfloat16().double().requires_grad_()
        yy=torch.nn.functional.conv2d(xx,ww)
        dxx,=torch.autograd.grad(yy,xx,vv,create_graph=True)
        dww,dvv=torch.autograd.grad(dxx,(ww,vv),u.bfloat16().double())
        G.gate(label+"/forward",rel_l2(y,yy)<(0.004 if extraction else 1e-5))
        G.gate(label+"/input VJP",rel_l2(dx,dxx)<(1e-5 if extraction else 0.004))
        G.gate(label+"/R1 weight gradient",rel_l2(dw,dww)<1e-5)
        G.gate(label+"/R1 cotangent gradient",rel_l2(dv,dvv)<(0.004 if extraction else 1e-5))
        ordinary,=torch.autograd.grad(y,x,v)
        G.gate(label+"/ordinary and differentiable input gradients bitwise",bw(ordinary,dx)==0)
        try:
            torch.autograd.grad(dx.sum(),w,create_graph=True)
        except UnsupportedOperation:
            G.gate(label+"/unsupported third derivative rejects",True)
        else:
            G.gate(label+"/unsupported third derivative rejects",False)
sys.exit(G.finish())
