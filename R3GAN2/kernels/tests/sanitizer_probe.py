#!/usr/bin/env python
# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

"""Workload for compute-sanitizer (run by tests/test_sanitizer.py under memcheck / racecheck / initcheck / synccheck),
the retained kernels only, small and boundary-shaped.
  gconv       gconv32_act / gconv32_dgrad_slope / gconv32_conv_slope at r8 / r16 / r32 (N = 2), C = 3072 (the
              workload's hidden width) and C = 128 (one group slab)
  wgrad       gconv_wgrad on the designated configurations (wgD_r8 / wgD_t16), C = 3072 and 128
  gemm        the FFN forward GEMMs: every configuration of gemm_forward_configs.cu forced once through
              FFNForward._call for l1 / l1n / l3 (N / K = 3072 / 1536 and 1536 / 3072, M = 512), and both dx tiles
              (tile_for is a fixed function of M: M = 512 below and M = 18432 above the 16384 boundary) with the
              slope and the residual epilogue
  normweight  effective_weight fwd + bwd at K = 3072 (the generic row loop; fp32 and bf16 out) and K = 2049 (just
              past the register-resident path)
  dbds        reduce_db / reduce_dbds at (M, C) = (4096, 3072) and an odd M (4097, 3072)
  resample    the ratio-1 2x up / down resampler (ops/resample/api.resample + explicit_vjp) in bf16 and fp32 at a
              production-like shape ([4, 1536, 16, 16]) and an odd non-square one ([3, 64 | 96, 6, 10]), with a
              per-channel gain and (the G head's fp32 up) without one
  blockops    the operand pack fwd + bwd at the workload's widths (1536 -> 3072 -> 1536), noise and no-noise
Every output is consumed (summed) so a lazy path cannot skip work -- except under --no-consume (the initcheck run:
outputs written by TMA-store epilogues are invisible to initcheck, so reading them back would only report the tool's
blind spot; the kernels' own reads of their inputs are what that run checks).
    python sanitizer_probe.py [--ops gconv,wgrad,gemm,normweight,dbds,resample,blockops] [--no-consume]
                              [--exclude-configs pat1,pat2] [--only-configs pat1,pat2] [--list-configs]
There is no autotuning: every GEMM launch is one forced configuration (a timing sweep under an instrumenting tool is
thousands of launches).  --exclude-configs / --only-configs select the GEMM configurations (the forward configs and
the dx tiles) by name prefix (tests/test_sanitizer.py runs racecheck one process per configuration).  No polyphase
resampler, no plain grouped conv, no pair layout.  Runs on the B200 only (cc 10.0:
any other device is refused before anything runs); exit 0 iff everything ran and the checksum is finite.
"""
import math
import os
import sys
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
sys.path.insert(0, ROOT)
import torch
from R3GAN2.kernels.contract import arch_of

dev = torch.device("cuda", torch.cuda.current_device())
ARCH = arch_of(torch.cuda.get_device_capability(dev))        # UnsupportedOperation for a capability outside contract.ARCHS
ALPHA = 0.2
GAIN2 = 1.0 / math.sqrt(((1 + ALPHA ** 2) - (1 - ALPHA) ** 2 / math.pi) / 2)   # the workload's act_gain
CIN, HID = 1536, 3072
ALL_OPS = ("gconv", "wgrad", "gemm", "normweight", "dbds", "resample", "blockops")
OPS = set((sys.argv[sys.argv.index("--ops") + 1] if "--ops" in sys.argv else ",".join(ALL_OPS)).split(","))
unknown = OPS - set(ALL_OPS)
if unknown:
    print(f"[probe] unknown ops {sorted(unknown)} (known: {ALL_OPS})", flush=True); sys.exit(2)
acc = torch.zeros((), device=dev, dtype=torch.float64)


def cl(n, c, h, w, scale=0.5, dtype=torch.bfloat16, seed=1):
    g = torch.Generator(device=dev).manual_seed(seed)
    return (torch.randn(n, c, h, w, generator=g, device=dev) * scale).to(dtype).contiguous(memory_format=torch.channels_last)


def rnd(*shape, seed=11, scale=1.0):
    g = torch.Generator(device=dev).manual_seed(seed)
    return torch.randn(*shape, generator=g, device=dev) * scale


NO_CONSUME = "--no-consume" in sys.argv
EXCLUDE = [p for p in (sys.argv[sys.argv.index("--exclude-configs") + 1] if "--exclude-configs" in sys.argv else "").split(",") if p]
ONLY = [p for p in (sys.argv[sys.argv.index("--only-configs") + 1] if "--only-configs" in sys.argv else "").split(",") if p]


def config_selected(name):
    if ONLY and not any(name.startswith(p) for p in ONLY):
        return False
    return not any(name.startswith(p) for p in EXCLUDE)


def consume(*ts):
    global acc
    for t in ts:
        if t is not None and not NO_CONSUME:
            acc = acc + t.double().sum()


ran = []

# ------------------------------------------------------------------------------------------ gconv / wgrad
if {"gconv", "wgrad"} & OPS:
    from R3GAN2.kernels.sm100 import grouped_conv as GC, grouped_wgrad as WG
    GC.warm(dev); WG.warm(dev)
    for res in (8, 16, 32):
        for C in (HID, 128):
            N = 2
            x = cl(N, C, res, res); w = cl(C, 32, 3, 3, scale=288 ** -0.5).contiguous()
            dz = cl(N, C, res, res, seed=2); sl = cl(N, C, res, res, seed=3)
            assert GC.in_scope(N, C, res, res), (N, C, res)
            if "gconv" in OPS:
                consume(GC.gconv32_act(x, w, ALPHA), GC.gconv32_dgrad_slope(dz, w, sl, ALPHA), GC.gconv32_conv_slope(dz, w, sl, ALPHA))
                ran.append(f"gconv r{res} C{C}")
            if "wgrad" in OPS:
                cfg = WG.wgrad_config(N, C, res, res)
                assert cfg == {8: "wgD_r8", 16: "wgD_t16", 32: "wgD_t16"}[res], cfg
                consume(WG.gconv_wgrad(x, dz))
                ran.append(f"wgrad {cfg} C{C}")

# ------------------------------------------------------------------------------------------ the FFN GEMMs
if "gemm" in OPS or "--list-configs" in sys.argv:
    from R3GAN2.kernels.sm100.gemm_forward import FFNForward
    from R3GAN2.kernels.sm100.gemm_backward import FFNBackward, tile_for
    ffn, bwd = FFNForward(), FFNBackward()
    fwd_cfgs = [c for c in ffn.cfgs if config_selected(c)]
    dx_names = list(bwd.symbols())                            # dx_256x128_2x1 (M < 16384), dx_256x256_2x1 (M >= 16384)
    if "--list-configs" in sys.argv:
        print(f"[probe] configs: {' '.join(sorted(set(list(ffn.cfgs) + dx_names)))}", flush=True)
        sys.exit(0)
    N, H, W = 2, 16, 16
    M = N * H * W
    x = cl(N, CIN, H, W).permute(0, 2, 3, 1).contiguous()                       # NHWC [M, CIN] bf16
    w1 = rnd(HID, CIN, seed=21, scale=CIN ** -0.5).to(torch.bfloat16).contiguous()
    w3 = rnd(CIN, HID, seed=22, scale=HID ** -0.5).to(torch.bfloat16).contiguous()
    b1 = rnd(HID, seed=23); s1 = rnd(HID, seed=24, scale=0.1); noise = rnd(M, seed=25)
    resid = cl(N, CIN, H, W, seed=4).permute(0, 2, 3, 1).contiguous()
    for cfg in fwd_cfgs:                                       # every forward configuration once: l1 / l1n / l3
        a1 = ffn._call(cfg, "L1", x, w1, b1, None, None, None, ALPHA)
        a1n = ffn._call(cfg, "L1N", x, w1, b1, noise, s1, None, ALPHA)
        out = ffn._call(cfg, "L3", a1, w3, None, None, None, resid, 0.0)
        consume(a1, a1n, out); ran.append(f"gemm {cfg}")
    for (n2, h2, w2) in ((2, 16, 16), (2, 96, 96)):             # both dx tiles, selected by M (512 / 18432)
        M2 = n2 * h2 * w2
        tile = tile_for(M2)
        if not config_selected(tile):
            continue
        gy = cl(n2, CIN, h2, w2, seed=5).permute(0, 2, 3, 1).contiguous()      # the block output's cotangent [M, CIN]
        act = cl(n2, HID, h2, w2, seed=7).permute(0, 2, 3, 1).contiguous()     # the slope source [M, HID]
        dz2 = bwd.dx(gy, w3, residual=None, act=act)                            # [M, HID] with the slope epilogue
        dx = bwd.dx(dz2, w1, residual=gy, act=None)                             # [M, CIN] with the residual epilogue
        consume(dz2, dx); ran.append(f"dx {tile} M{M2}")
    print(f"[probe] gemm configs run: fwd {fwd_cfgs} dx {[tile_for(m) for m in (512, 18432) if config_selected(tile_for(m))]}", flush=True)

# ------------------------------------------------------------------------------------------ normweight
if "normweight" in OPS:
    from R3GAN2.kernels.ops.normweight import effective_weight as nw_eff, warm as nw_warm
    nw_warm(dev)
    for (R, K, out_dt, cen) in ((8, HID, torch.float32, True), (8, HID, torch.bfloat16, False), (5, 2049, torch.float32, True)):
        xw = rnd(R, K, seed=31 + K).requires_grad_(True)
        eff = nw_eff(xw, cen, K ** -0.5, out_dt)
        (eff.float() * rnd(R, K, seed=32 + K)).sum().backward()
        consume(eff, xw.grad); ran.append(f"normweight K{K} {str(out_dt)[6:]}")

# ------------------------------------------------------------------------------------------ db / ds reductions
if "dbds" in OPS:
    from R3GAN2.kernels.ops.dbds_reduce import reduce_db, reduce_dbds, warm as dbds_warm
    dbds_warm(dev)
    for (M, C) in ((4096, HID), (4097, HID)):
        dz = rnd(M, C, seed=41 + M, scale=1e-2).to(torch.bfloat16); noise = rnd(M, seed=42 + M)
        consume(reduce_dbds(dz, noise), reduce_db(dz)); ran.append(f"dbds M{M} C{C}")

# ------------------------------------------------------------------------------------------ the ratio-1 resampler
if "resample" in OPS:
    from R3GAN2.kernels.ops.resample import api as RS, warm as rs_warm
    import numpy as np
    rs_warm(dev)
    row = np.convolve([1, 2, 1], [1, 1]).reshape(1, -1).astype(np.float64)
    k4 = torch.tensor(row.T @ row, dtype=torch.float32); f4 = (k4 / k4.sum()).contiguous().to(dev)
    for (N, C, h, w, dt) in ((4, CIN, 16, 16, torch.bfloat16), (4, CIN, 16, 16, torch.float32),
                             (3, 64, 6, 10, torch.bfloat16), (3, 96, 6, 10, torch.float32)):
        x = cl(N, C, h, w, scale=1.0, dtype=dt, seed=51 + C + h)
        gain = (torch.rand(C, device=dev, generator=torch.Generator(device=dev).manual_seed(52)) + 0.5).contiguous()
        for up in (True, False):
            y = RS.resample(x, f4, gain, 1, up); consume(y)
            consume(RS.explicit_vjp(cl(*y.shape, scale=1.0, dtype=dt, seed=5), f4, tuple(x.shape), gain, 1, up))
        if dt is torch.float32:                                # the G head's gain-less fp32 up
            consume(RS.resample(x, f4, None, 1, True))
        ran.append(f"resample {str(dt)[6:]} [{N},{C},{h},{w}]")

# ------------------------------------------------------------------------------------------ the operand pack
if "blockops" in OPS:
    from R3GAN2.kernels.ops import blockops as BO
    BO.warm(dev)
    for has_noise in (True, False):
        K1 = CIN + (2 if has_noise else 1)
        W1 = rnd(HID, K1, seed=61); W2 = rnd(HID, 288, seed=62); W3 = rnd(CIN, HID, seed=63)
        ig = (torch.rand(CIN, device=dev, generator=torch.Generator(device=dev).manual_seed(64)) + 0.5).contiguous()
        rg = (torch.rand(CIN, device=dev, generator=torch.Generator(device=dev).manual_seed(65)) * 0.5 + 0.25).contiguous()
        meta = dict(cin=CIN, has_noise=has_noise, centered=(1, 1, 1), scales=(1.0 / math.sqrt(K1), GAIN2 / math.sqrt(288), 1.0 / math.sqrt(HID)),
                    gain2=GAIN2)
        w1k, b1, s1, w2k, w3k, stats = BO.pack_fwd(W1, W2, W3, ig, rg, **meta)
        consume(w1k, b1, s1, w2k, w3k, stats)
        gW1, gW2, gW3, dig, drg = BO.pack_bwd(W1, W2, W3, stats, ig, rg, rnd(HID, CIN, seed=66), rnd(HID, seed=67),
                                              rnd(HID, seed=68) if has_noise else None, rnd(HID, 288, seed=69), rnd(CIN, HID, seed=70),
                                              **meta, want_dig=True, want_drg=True)
        consume(gW1, gW2, gW3, dig, drg); ran.append(f"blockops noise={int(has_noise)}")

torch.cuda.synchronize()
print(f"[probe] ops {sorted(OPS)} ran {ran} checksum {float(acc.detach()):.6e}", flush=True)
sys.exit(0 if ran and bool(torch.isfinite(acc)) else 1)
