"""
Scan throughput during generation: measured on the GPU vs. projected for the hardware lane.

GPU: one decode step of the Mamba-2 selective scan (h = exp(dt*A) h + dt x B ; y = C.h + D x)
as a fused Triton kernel (one read and one write of the state, like mamba_ssm's
selective_state_update), all layers of a token captured in one CUDA graph, batch 1.
Lane: one token per cycle per lane, 16 states of one channel per cycle, so a layer with
H heads x P channels x N states needs H*P*ceil(N/16) lane-cycles per token.

Only the scan is counted on both sides (no projections). The lane projection assumes the state
sits in on-chip SRAM next to the lanes. Writes results/throughput_estimate.json.
"""

from __future__ import annotations
import json
import math
import os
import torch
import triton
import triton.language as tl

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")

# (name, layers, heads H, channels per head P, states N)
MODELS = [("artigo (2 camadas)", 2, 4, 32, 16),
          ("camada Mamba do Nemotron 3 Super", 1, 128, 64, 128)]


@triton.autotune(configs=[triton.Config({"BP": bp}, num_warps=w) for bp in (1, 2, 4, 8, 16, 32) for w in (1, 2, 4, 8)],
                 key=["P", "N"])
@triton.jit
def scan_step(h_ptr, x_ptr, dt_ptr, a_ptr, b_ptr, c_ptr, d_ptr, y_ptr,
              P: tl.constexpr, N: tl.constexpr, BP: tl.constexpr):
    hd = tl.program_id(0)
    pb = tl.program_id(1)
    p = pb * BP + tl.arange(0, BP)
    n = tl.arange(0, N)
    dt = tl.load(dt_ptr + hd)
    da = tl.exp(dt * tl.load(a_ptr + hd))
    x = tl.load(x_ptr + hd * P + p)
    offs = hd * P * N + p[:, None] * N + n[None, :]
    h = tl.load(h_ptr + offs).to(tl.float32)
    h = h * da + (dt * x)[:, None] * tl.load(b_ptr + n)[None, :]
    tl.store(h_ptr + offs, h.to(h_ptr.dtype.element_ty))
    y = tl.sum(h * tl.load(c_ptr + n)[None, :], axis=1) + tl.load(d_ptr + hd) * x
    tl.store(y_ptr + hd * P + p, y)


def gpu_tokens_per_s(layers, H, P, N, dtype=torch.float32, iters=2000):
    dev = "cuda"
    st = [dict(h=torch.zeros(H, P, N, device=dev, dtype=dtype), x=torch.randn(H, P, device=dev),
               dt=torch.rand(H, device=dev) * 0.1, a=-torch.rand(H, device=dev) * 8, b=torch.randn(N, device=dev),
               c=torch.randn(N, device=dev), d=torch.randn(H, device=dev), y=torch.empty(H, P, device=dev))
          for _ in range(layers)]
    def step():
        for s in st:
            scan_step[lambda m: (H, P // m["BP"])](s["h"], s["x"], s["dt"], s["a"], s["b"], s["c"], s["d"], s["y"], P=P, N=N)

    for _ in range(3):
        step()
    for s in st:
        s["h"].zero_()                       # autotuning ran the kernel many times
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        step()
    for _ in range(2000):                    # let the laptop GPU reach its boost clock
        g.replay()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    ts = []
    for _ in range(7):                       # laptop GPU clocks drift: median of 7 timed runs
        torch.cuda.synchronize()
        e0.record()
        for _ in range(iters):
            g.replay()
        e1.record()
        torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1) / 1e3 / iters)
    t = sorted(ts)[3]
    state_bytes = layers * H * P * N * torch.tensor([], dtype=dtype).element_size()
    return {"us_per_token": t * 1e6, "us_per_token_min_max": [min(ts) * 1e6, max(ts) * 1e6], "tokens_per_s": 1 / t, "state_bytes": state_bytes,
            "effective_GBps": 2 * state_bytes / t / 1e9}


def lane_tokens_per_s(layers, H, P, N, lanes, mhz):
    cycles = layers * H * P * math.ceil(N / 16) / lanes
    return mhz * 1e6 / cycles


def main():
    dse = json.load(open(os.path.join(RES, "quartus_dse.json")))
    asic = json.load(open(os.path.join(RES, "asic_nangate45.json")))
    cp = next(r for r in dse["results"] if r["name"] == "scan_cpot_s32_g10_round")
    ca = [r for r in asic["results"] if r["name"] == "scan_cpot_s32_g10_round"]
    asic_mhz = max(r["fmax_mhz"] for r in ca)
    asic_area = next(r for r in ca if r["period_ns"] == max(x["period_ns"] for x in ca))["design_area_um2"]
    board = json.load(open(os.path.join(RES, "board_de0cv.json"))) if os.path.exists(os.path.join(RES, "board_de0cv.json")) else {}
    ok = [r for r in board.get("runs", []) if r["variant"] == "cpot" and r["pass"]]
    platforms = [("FPGA DE10-Nano (2 lanes, STA)", 112 // cp["dsp_blocks"], cp["fmax_mhz_slow100"])]
    if ok:
        best = max(ok, key=lambda r: r["pll_mhz"])
        platforms.append((f"FPGA DE0-CV (1 lane, medido a {best['pll_mhz']} MHz)", 1, best["pll_mhz"]))
    platforms += [(f"ASIC 45 nm, {m} lanes ({m * asic_area / 1e6:.2f} mm2)", m, asic_mhz) for m in (16, 64, 256)]

    out = {"gpu": torch.cuda.get_device_name(), "asic_fmax_mhz": asic_mhz, "asic_lane_area_um2": asic_area, "models": []}
    for name, L, H, P, N in MODELS:
        g32 = gpu_tokens_per_s(L, H, P, N, torch.float32)
        g16 = gpu_tokens_per_s(L, H, P, N, torch.float16)
        lanes = [{"platform": pn, "lanes": m, "mhz": f, "tokens_per_s": lane_tokens_per_s(L, H, P, N, m, f)}
                 for pn, m, f in platforms]
        out["models"].append({"model": name, "layers": L, "H": H, "P": P, "N": N, "gpu_fp32": g32, "gpu_fp16": g16, "lanes": lanes})
        print(f"\n== {name}: L={L} H={H} P={P} N={N}")
        print(f"  GPU fp32 {g32['tokens_per_s']:12,.0f} tok/s  ({g32['us_per_token']:.2f} us/token, {g32['effective_GBps']:.0f} GB/s)")
        print(f"  GPU fp16 {g16['tokens_per_s']:12,.0f} tok/s  ({g16['us_per_token']:.2f} us/token, {g16['effective_GBps']:.0f} GB/s)")
        for l in lanes:
            print(f"  {l['platform']:45s} {l['tokens_per_s']:12,.0f} tok/s")
    json.dump(out, open(os.path.join(RES, "throughput_estimate.json"), "w"), indent=2)
    print("-> results/throughput_estimate.json")


if __name__ == "__main__":
    main()
