# Copyright (c) 2026 Nick Yiwen Huang, Jackson Woodleigh, Aaron Gokaslan, Xinjie Yi, James Tompkin
# SPDX-License-Identifier: MIT

"""Production configuration reachability from complete selector rules, independent of numerical test shapes."""
from pathlib import Path
import importlib
import re
import subprocess
import sys
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from gate_results import script_main
import R3GAN2.kernels as _package
KERNELS = Path(_package.__file__).resolve().parent


def modules(arch):
    return [importlib.import_module(f"R3GAN2.kernels.{arch}.{m}")
            for m in ("gemm_forward", "gemm_backward", "grouped_conv", "grouped_wgrad")]


def expanded(path, macro, end, flags=()):
    source = path.read_text()
    begin = source.index("#ifndef " + macro)
    source = source[begin:source.index(end, begin)]
    source += f"\n#define ENTRY(name, ...) name\n{macro}(ENTRY)\n"
    result = subprocess.run(["cpp", "-P", *flags, "-"], input=source, text=True, capture_output=True, check=True)
    names = result.stdout.split()
    assert len(names) == len(set(names)), names
    return set(names)


def gemm_reachable(fwd, bwd):
    expected = {f"{v.lower()}_{tile}" for rule in (fwd.RULE, bwd.RULE)
                for v, bands in rule.items() for _, tile in bands}
    # Exercise each band's endpoints, including the unbounded tail; no dependence on measured model shapes.
    observed = set()
    for rule in (fwd.RULE, bwd.RULE):
        for variant, bands in rule.items():
            lower = 1
            for upper, tile in bands:
                for rows in (lower, upper or lower+1048576):
                    actual = (fwd.config_for(variant, rows, 128, 256) if variant in ("L1", "L1N", "L3")
                              else bwd.tile_for(rows, "residual" if variant == "DXR" else "slope"))
                    assert actual == tile
                    observed.add(f"{variant.lower()}_{actual}")
                lower = (upper or lower) + 1
    assert observed == expected
    return expected


def check_sm8x(arch):
    fwd, bwd, gc, wg = modules(arch)
    flags = ["-DR3GAN2_SM8X_TARGET="+arch[2:]]
    native = KERNELS / "sm89"
    assert expanded(native/"gemm_ffn_kernel.cu", "FFN_GEMM_CFGS", "#define FFN_GEMM_ENTRY", flags) == gemm_reachable(fwd, bwd)
    assert expanded(native/"gconv_kernel.cu", "GCONV_CFGS", "#define X_ENTRY", flags) == set(gc.CONFIGS_USED)
    assert expanded(native/"gconv_kernel.cu", "GCONV_WG_CFGS", "#define X_WGENTRY", flags) == set(wg.CONFIGS_USED)
    # These are all branch boundaries of the production grouped selectors, including widths beyond training.
    observed_gc, observed_wg = set(), set()
    for n in (2, 128, 256, 512, 514, 1024):
        for c in (128, 1024, 2048, 4096):
            for h,w in ((8,8),(16,16),(16,32),(16,40),(32,32),(64,64)):
                for route in gc.ROUTES:
                    observed_gc.add(gc.RULE(route,n,c,h,w))
                observed_wg.add(wg.RULE(n,c,h,w))
    assert observed_gc == set(gc.CONFIGS_USED)
    assert observed_wg == set(wg.CONFIGS_USED)


def test_sm80(): check_sm8x("sm80")
def test_sm86(): check_sm8x("sm86")
def test_sm89(): check_sm8x("sm89")


def test_sm120():
    fwd,bwd,gc,wg = modules("sm120")
    assert expanded(KERNELS/"sm120/gemm_ffn_kernel.cu", "FFN_GEMM_CFGS", "#define FFN_GEMM_ENTRY") == gemm_reachable(fwd,bwd)
    assert set(gc.CONFIGS) == set(gc.CONFIGS_USED) and set(wg.CONFIGS) == set(wg.CONFIGS_USED)


def test_sm90():
    fwd,bwd,gc,wg = modules("sm90")
    assert {cfg for bands in fwd._RULE.values() for _,cfg in bands} == set(fwd.CONFIGS)
    assert {cfg for bands in bwd._RULE.values() for _,cfg in bands} == set(bwd.DX_CONFIGS)
    observed_gc, observed_wg = set(), set()
    for c in (128,1024,2048,4096):
        for h,w in ((8,8),(16,8),(16,16),(16,24),(32,32),(64,64)):
            for rule in (gc._config_act,gc._config_slope,gc._config_stats):
                observed_gc.add(rule(2,c,h,w))
            observed_wg.add(wg._designate(2,c,h,w)[0])
    assert observed_gc == set(gc.CONFIGS)
    assert observed_wg == set(wg.CONFIGS) == set(gc.WGRAD_CONFIGS)



def test_sm100():
    fwd,bwd,gc,wg = modules("sm100")
    compiled = {n for _,n in fwd._scan_configs(str(KERNELS/"sm100/gemm_forward_configs.cu"))}
    assert compiled == set(fwd.CONFIG_NAMES) == {cfg for bands in fwd._RULE.values() for _,cfg in bands}
    native = (KERNELS/"sm100/gemm_backward_configs.cu").read_text()
    assert set(re.findall(r"DX_SIG\((\w+)\)",native)) == {bwd.tile_for(1),bwd.tile_for(16384),bwd.tile_for(1048576)}
    designated = {wg._designate(2,128,h,h)[0] for h in (8,16,32,64)}
    assert designated == {"wgD_r8", "wgD_t16"}
    assert set(wg.CONFIGS) == designated
    native = (KERNELS/"sm100/grouped_wgrad_kernel.cu").read_text()
    assert set(re.findall(r'\{"(wg\w+)"', native)) == designated


if __name__ == "__main__":
    sys.exit(script_main("pytest_production_configs", globals()))
