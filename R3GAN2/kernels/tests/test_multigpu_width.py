#!/usr/bin/env python
# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

"""Step-2 width x world-size x accumulation isolation (torch.distributed), model-free, on every
architecture of contract.ARCHS.

    torchrun --standalone --nproc_per_node=N R3GAN2/kernels/tests/test_multigpu_width.py [--quick] [--expect-gpus N]

Every rank declares the SAME descriptors with the fixture (configure_cells -> api.preflight on its OWN device,
which returns that device's Readiness; a rejection ends that rank): two widths -- the 3x width (1536 -> 3072 ->
1536, 96 groups) and the 1x width (512 -> 1024 -> 512, 32 groups; an unlisted geometry the rules admit) -- as
no-noise normal blocks at r16 for the per-rank batch (8) and its accumulation half (4).  Then every rank builds the
same seeded api.FFNParams, runs its own shard of a fixed dataset through the fused block (api.ffn_forward +
backward) with and without gradient accumulation, all-reduces the gradients (the DDP contract), and rank 0 compares
the result with a single-process reference that consumes every shard sequentially.  The matrix answers whether a
difference correlates with the width, the world size, accumulation, or an interaction: each cell prints the relL2
vs the sequential reference and the expected association-class level (the reference's own accumulation delta).
With one process (nproc_per_node=1) the matrix degenerates to width x accumulation on one GPU and still gates.  The
import blocker below keeps the application's two model modules unimportable on every rank.
Expected executed checks on rank 0: 1 (preflight) + 2 widths x 2 (accum off / on) = 5.
Exit 0 iff every gate passes on rank 0 (structured result through tests/_gates.py)."""
import os, sys
os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
_HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(_HERE, "..", "..", ".."))
sys.path.insert(0, ROOT); sys.path.insert(0, _HERE)
from pytest_model_independence import install_blocker   # noqa: E402
install_blocker()
import torch                                             # noqa: E402
import torch.distributed as dist                         # noqa: E402
from _gates import Gates                                 # noqa: E402
from ffn_fixture import make_params, make_gains, cl as _cl, rel_l2 as rel, zero_grads, activation_gain, configure_cells   # noqa: E402
from R3GAN2.kernels import api as K                       # noqa: E402
from R3GAN2.kernels import contract as C                  # noqa: E402

QUICK = "--quick" in sys.argv
WORLD = int(os.environ.get("WORLD_SIZE", "1")); RANK = int(os.environ.get("RANK", "0")); LOCAL = int(os.environ.get("LOCAL_RANK", "0"))
EXPECT = int(sys.argv[sys.argv.index("--expect-gpus") + 1]) if "--expect-gpus" in sys.argv else int(os.environ.get("R3GAN2_EXPECT_WORLD", WORLD))
if RANK == 0:
    print(f"[MGW] world size {WORLD} (expected {EXPECT}){'' if WORLD > 1 else '  -- ONE process: this is NOT a multi-GPU certification'}", flush=True)
if WORLD != EXPECT:
    if RANK == 0:
        print(f"[MGW world size] FAIL got {WORLD}, expected {EXPECT} (launch with torchrun --nproc_per_node={EXPECT})", flush=True)
        print("[MGW] FAIL", flush=True)
    sys.exit(1)
if WORLD > 1:
    dist.init_process_group("nccl")
torch.cuda.set_device(LOCAL)
dev = torch.device("cuda", LOCAL)
CC = tuple(int(v) for v in torch.cuda.get_device_capability(dev))
ARCH = C.arch_of(CC)
GATES = Gates("test_multigpu_width", tag="MGW", verbose=True)

widths = [("3x", 1536, 3072), ("1x", 512, 1024)]        # the production width and an unlisted one (the rules, not a table)
res, per_rank = 16, 8
# the descriptors of every rank: each width at the per-rank batch and at its accumulation half (N = 8 and 4 at r16)
CELLS = [K.FFNSpec(batch=n, cin=cin, hidden=hid, groups=hid // 32, res=res, noise=False, boundary="normal", alpha=0.2,
                   act_gain=activation_gain(0.2), centered=(True, True, True))
         for _, cin, hid in widths for n in (per_rank, per_rank // 2)]
RDY = configure_cells(*CELLS, device=dev)               # every rank checks its own device; a rejection ends that rank
status = K.kernel_readiness(dev)


def gate(name, cond, detail=""):
    if RANK == 0:
        return GATES.gate(name, cond, detail)
    return bool(cond)


gate("preflight accepts every declared cell (widths x batches)", RDY.training and RDY.arch == ARCH and all(c in RDY.specs for c in CELLS),
     f"{len(RDY.specs)} / {len(CELLS)} arch {RDY.arch}")


def cl(n, c, h, w, seed):
    return _cl(n, c, h, w, seed=seed, device=dev)


def grads_of(p, x, g, ig, rg, accum):
    zero_grads(p)
    parts = x.split(x.shape[0] // 2) if accum else [x]
    gparts = g.split(g.shape[0] // 2) if accum else [g]
    for xp, gp in zip(parts, gparts):
        out = K.ffn_forward(xp.contiguous(memory_format=torch.channels_last), p, ig, rg)
        out.backward(gp.contiguous(memory_format=torch.channels_last))
    return torch.cat([t.grad.float().reshape(-1) for t in (p.W1, p.W2, p.W3)])


for name, cin, hid in widths:
    p = make_params(cin, hid, noise=False, device=dev, seed=100)          # identical on every rank (seeded)
    ig, rg = make_gains(cin, dev, seed=101, per_channel=True)             # one fp32 value per channel (the contract)
    # a fixed dataset of WORLD shards; rank r owns shard r
    shards = [cl(per_rank, cin, res, res, 200 + r) for r in range(WORLD)]
    gshards = [cl(per_rank, cin, res, res, 300 + r) for r in range(WORLD)]
    # sequential reference on rank 0: every shard, one process (mean over ranks = the DDP all-reduce average)
    ref = {}
    if RANK == 0:
        for accum in (False, True):
            acc = None
            for r in range(WORLD):
                gr = grads_of(p, shards[r], gshards[r], ig, rg, accum)
                acc = gr if acc is None else acc + gr
            ref[accum] = acc / WORLD
        torch.cuda.synchronize()
    for accum in (False, True):
        mine = grads_of(p, shards[RANK], gshards[RANK], ig, rg, accum)
        if WORLD > 1:
            dist.all_reduce(mine, op=dist.ReduceOp.SUM)
        mine = mine / WORLD
        torch.cuda.synchronize()
        if RANK == 0:
            r_seq = rel(mine, ref[accum])
            r_acc = rel(ref[True], ref[False])
            # the all-reduce and the sequential sum differ only by fp32 association; accumulation likewise
            gate(f"{name} gpus={WORLD} accum={'on' if accum else 'off'}", r_seq <= max(1e-5, 3 * r_acc),
                 f"relL2 vs sequential {r_seq:.2e} (sequential accum delta {r_acc:.2e})")
    K.invalidate_caches(p)
    del p
GATES.route("arch", ARCH); GATES.route("cc", CC); GATES.route("device", torch.cuda.get_device_name(dev))
GATES.route("hardware_verified", bool(status.get("hardware_verified")))
GATES.route("world_size", WORLD); GATES.route("widths", [w[0] for w in widths]); GATES.route("cells", len(CELLS))
GATES.route("expected_executed", 1 + 2 * len(widths))
ok_all = GATES.ok
if WORLD > 1:
    flag = torch.tensor([0 if ok_all else 1], device=dev)
    dist.broadcast(flag, 0)
    ok_all = int(flag.item()) == 0
    dist.destroy_process_group()
if RANK == 0:
    sys.exit(GATES.finish(dict(expected_executed=1 + 2 * len(widths))))
sys.exit(0 if ok_all else 1)
