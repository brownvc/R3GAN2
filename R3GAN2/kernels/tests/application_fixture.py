# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

"""Acceptance helpers for the unchanged application caller (no research imports)."""
import copy
import gc
import time
from unittest.mock import patch

import torch
from training.networks import Generator, Discriminator
from training.loss import R3GANLoss
from R3GAN2.kernels import install_kernels


def models(widths=(128, 128), blocks=1, seed=2718, device="cuda"):
    torch.manual_seed(seed)
    common = dict(c_dim=0, img_resolution=4 * 2**len(widths), img_channels=32,
                  BlocksPerStage=[["FFN"]*blocks for _ in widths], FFNWidthRatio=2,
                  ChannelsPerConvolutionGroup=32)
    g = Generator(NoiseDimension=32, WidthPerStage=list(widths), **common).to(device)
    d = Discriminator(WidthPerStage=list(reversed(widths)), **common).to(device)
    with torch.no_grad():
        for net in (g, d):
            for group in net.Model.MainLayers:
                for a in group.ParametrizedAlphas:
                    a.Value.uniform_(-0.3, 0.3)
    return g, d


def optimizers(g, d):
    return [torch.optim.Adam(net.parameters(), lr=1e-3, betas=(0.0, 0.9), eps=1e-8) for net in (g, d)]


def batch(g, n, seed=987):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    z = torch.randn(n, 32, generator=gen, device="cuda")
    x = torch.randn(n, 32, g.img_resolution, g.img_resolution, generator=gen, device="cuda")
    return z, x, torch.empty(n, 0, device="cuda")


def tensor_state(t):
    return t.detach().cpu().clone()


def model_state(g, d):
    return [[tensor_state(t) for t in net.state_dict().values()] for net in (g, d)]


def equal_tree(a, b):
    if torch.is_tensor(a):
        return torch.equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(equal_tree(a[k], b[k]) for k in a)
    if isinstance(a, (tuple, list)):
        return len(a) == len(b) and all(equal_tree(x, y) for x, y in zip(a, b))
    return a == b


def vjp_nodes(t):
    todo, seen, result = [t.grad_fn], set(), []
    while todo:
        node = todo.pop()
        if node is None or node in seen:
            continue
        seen.add(node)
        if type(node).__name__ == "_FusedFFNVjpBackward":
            result.append(node)
        todo.extend(n for n, _ in node.next_functions)
    return result


def retained_vjp_state(t):
    """Count unique storage in the VJP contexts, including their nested metadata.

    Tensor version snapshots and FFNCache references are traversed too. Readiness
    contains code handles; original-parameter validators contain weights only.
    The separate weakref test proves omitted intermediates have no other owners.
    """
    storages, seen = {}, {}

    def walk(obj):
        if id(obj) in seen:
            return
        seen[id(obj)] = obj  # retain temporary saved_tensors tuples while traversing
        if torch.is_tensor(obj):
            if obj.is_cuda:
                s = obj.untyped_storage()
                storages[(s.data_ptr(), s.nbytes())] = s.nbytes()
        elif isinstance(obj, dict):
            for value in obj.values():
                walk(value)
        elif isinstance(obj, (tuple, list)):
            for value in obj:
                walk(value)
        elif type(obj).__name__ in ("FFNCache", "FFNParams", "_OriginalParameters"):
            walk(vars(obj))

    nodes = vjp_nodes(t)
    saved_intermediate_bytes = 0
    for node in nodes:
        walk(node.saved_tensors)
        walk(vars(node))
        saved_intermediate_bytes += sum(v.untyped_storage().nbytes() for v in node.saved_tensors[1:3] if v is not None)
    return dict(blocks=len(nodes), unique_retained_bytes=sum(storages.values()),
                device_allocated_bytes=torch.cuda.memory_allocated(),
                saved_intermediate_bytes=saved_intermediate_bytes,
                modes=[node.vjp_recompute for node in nodes])


def training_step(g, d, opts, n, *, accumulation=2, inspect=False, record_grads=True, check_grads=True):
    """Exactly the original loss -> optimizer -> forced normalization sequence."""
    loss = R3GANLoss(g, d)
    z, x, c = batch(g, n)
    observations, gradients = [], []
    explicit_vjp = d.explicit_vjp

    def observe(*args, **kwargs):
        result = explicit_vjp(*args, **kwargs)
        observations.append(retained_vjp_state(result))
        return result

    with patch.object(d, "explicit_vjp", observe if inspect else explicit_vjp):
        for phase, net, opt in zip(("G", "D"), (g, d), opts):
            g.requires_grad_(phase == "G")
            d.requires_grad_(phase == "D")
            opt.zero_grad(set_to_none=True)
            for _ in range(accumulation):
                loss.accumulate_gradients(phase, x, c, z, gamma=1.5, gain=1/accumulation)
            if record_grads:
                gradients.append([tensor_state(p.grad) if p.grad is not None else None for p in net.parameters()])
            if check_grads and not all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters()):
                raise AssertionError(f"{phase}: missing or nonfinite parameter gradient")
            opt.step()
            with torch.no_grad():
                for module in net.modules():
                    if hasattr(module, "NormalizeWeight"):
                        module.NormalizeWeight()
            net.requires_grad_(False)
    return gradients, observations
