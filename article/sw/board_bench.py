"""
On-board at-speed test of the scan lane on a Terasic DE0-CV (Cyclone V E 5CEBA4F23C7).

  python3 board_bench.py sim      # Icarus check of the whole bench (stub PLL/JTAG), no board, no Quartus
  python3 board_bench.py build    # Quartus compile of every (variant, clock) bitstream, no board needed
  python3 board_bench.py run      # board on USB: program each bitstream, run, read results over JTAG

The bench (hw/board/scan_bench.v) streams REPS sequences of T tokens from on-chip ROM through
the lane at the PLL clock, checks every output against the golden model and counts cycles.
Results: results/board_de0cv.json. Env: QUARTUS_BIN (dir with quartus_sh[.exe]), QUARTUS_BUILD
(build dir; with a Windows Quartus under WSL it must be on /mnt/c).
"""

from __future__ import annotations
import json
import os
import re
import shutil
import subprocess
import sys
import numpy as np

from models.golden_model_bitexact import ScanCfg, scan_lane_run, encode_cpot, decode_cpot
from verify_rtl import hexw, pack_fields, write_lines, ivl_cmds, RTL

HERE = os.path.dirname(os.path.abspath(__file__))
BOARD = os.path.join(os.path.dirname(HERE), "hw", "board")
DEVICE = "5CEBA4F23C7"                       # DE0-CV
CLOCK_PIN = "PIN_M9"                         # CLOCK_50, DE0-CV user manual
T, N = 1024, 16
REPS = 100_000                               # ~1e8 tokens per run: < 2 s at 60 MHz
VARIANTS = {"cpot": 0, "mult": 1}            # DECAY parameter of scan_lane
CLOCKS_MHZ = [50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150]   # far past the STA Fmax: finds the silicon limit
REAL = os.path.join(HERE, "results", "real_vectors_1.3b.npz")    # ptq_mamba2.py vectors: one Mamba-2 1.3B channel
REAL_MHZ = 60                                                     # below the STA Fmax of both variants (mult: 65.9 MHz)
QBIN = os.environ.get("QUARTUS_BIN", "/mnt/c/altera_lite/25.1std/quartus/bin64")
BUILD = os.environ.get("QUARTUS_BUILD", "/mnt/c/Users/andre/fpga_build/scan_bench")
OUT = os.path.join(HERE, "results", "board_de0cv.json")


def tool(name):
    for e in (name, name + ".exe"):
        p = os.path.join(QBIN, e)
        if os.path.exists(p):
            return p
    return shutil.which(name) or name


def winpath(p):
    """Path as seen by a Windows Quartus when running under WSL."""
    return subprocess.run(["wslpath", "-w", p], capture_output=True, text=True).stdout.strip() \
        if tool("quartus_sh").endswith(".exe") else p


def gen_vectors(decay: int, d: str, src: str = "synth", seed: int = 2026):
    """One T-token sequence. synth: same stimulus distribution as verify_rtl.test_scan.
    real: lane codes of a Mamba-2 1.3B channel (multiplier baseline gets the real decay in Q1.15)."""
    cfg = ScanCfg(decay="mult" if decay else "cpot")
    if src == "real":
        r = np.load(REAL)
        x, b, c, j = r["x"][:T], r["b"][:T], r["c"][:T], r["j"][:T]
        m, k = encode_cpot(r["abar"][:T])
        a_q15 = np.round(r["abar"][:T] * 32768).clip(0, 32767).astype(np.int64)
    else:
        rng = np.random.default_rng(seed)
        x = rng.integers(-128, 128, size=T)
        b = rng.integers(-128, 128, size=(T, N))
        c = rng.integers(-128, 128, size=(T, N))
        abar = 1 - 10 ** rng.uniform(-3.5, -0.2, size=T)
        abar[rng.random(T) < 0.15] = rng.uniform(0.02, 0.6)
        m, k = encode_cpot(abar)
        j = rng.integers(0, 16, size=T)
        a_q15 = np.round(decode_cpot(m, k) * 32768).clip(0, 32767).astype(np.int64)
    y = scan_lane_run(x, b, c, m, k, j, a_q15, cfg)
    toks = [hexw(pack_fields([(x[t], 8)] + [(v, 8) for v in b[t][::-1]] + [(v, 8) for v in c[t][::-1]]
                             + [(m[t], 1), (k[t], 4), (j[t], 4), (a_q15[t], 16)]), 8 + 16 * N + 25)
            for t in range(T)]
    os.makedirs(d, exist_ok=True)
    write_lines(os.path.join(d, "scan_tok.hex"), toks)
    write_lines(os.path.join(d, "scan_y.hex"), [hexw(v, cfg.y_w) for v in y])


def sim():
    iverilog, vvp = ivl_cmds()
    d = os.path.join(BOARD, "sim", "build")
    ok = True
    for name, decay, src in [(n + s, dc, src) for n, dc in VARIANTS.items() for s, src in (("", "synth"), ("_real", "real"))]:
        gen_vectors(decay, d, src)
        out = os.path.join(d, f"bench_{name}.vvp")
        subprocess.run(iverilog + ["-g2012", "-DREPS=3", "-o", out, "-s", "tb_bench", "-P", f"tb_bench.DECAY={decay}",
                                   os.path.join(BOARD, "sim", "tb_bench.v"), os.path.join(BOARD, "sim", "stubs.v"),
                                   os.path.join(BOARD, "scan_bench.v"), os.path.join(RTL, "scan_lane.v"),
                                   os.path.join(RTL, "adder_tree.v")], check=True)
        res = subprocess.run(vvp + [out], cwd=d, capture_output=True, text=True, check=True).stdout
        line = [l for l in res.splitlines() if l.startswith("RESULT")][-1]
        print(f"  {name:5s} {line}")
        ok &= bool(re.search(rf"outs={3 * T} mism=0", line))
    print("[OK]" if ok else "[FAIL]")
    raise SystemExit(0 if ok else 1)


def jobs():
    """(tag, variant, decay, MHz, data): synthetic data at every clock, real data at REAL_MHZ."""
    return [(f"{n}_{f}mhz", n, dc, f, "synth") for n, dc in VARIANTS.items() for f in CLOCKS_MHZ] + \
           [(f"{n}_real_{REAL_MHZ}mhz", n, dc, REAL_MHZ, "real") for n, dc in VARIANTS.items()] + \
           [(f"{n}_125mhz", n, dc, 125, "synth") for n, dc in VARIANTS.items()] + \
           [(f"{n}_130mhz_s{sd}", n, dc, 130, "synth") for sd in (2, 3) for n, dc in VARIANTS.items()]   # P&R seeds at the edge


def project(tag, decay, mhz, src):
    d = os.path.join(BUILD, tag)
    gen_vectors(decay, d, src)
    for s in ("scan_lane.v", "adder_tree.v"):
        shutil.copy(os.path.join(RTL, s), d)
    shutil.copy(os.path.join(BOARD, "scan_bench.v"), d)
    q = ['set_global_assignment -name FAMILY "Cyclone V"', f"set_global_assignment -name DEVICE {DEVICE}",
         "set_global_assignment -name TOP_LEVEL_ENTITY scan_bench", "set_global_assignment -name SDC_FILE bench.sdc",
         'set_global_assignment -name OPTIMIZATION_MODE "HIGH PERFORMANCE EFFORT"',
         "set_global_assignment -name NUM_PARALLEL_PROCESSORS 4",
         *[f"set_global_assignment -name VERILOG_FILE {s}" for s in ("scan_bench.v", "scan_lane.v", "adder_tree.v")],
         f"set_parameter -name DECAY {decay}", f'set_parameter -name PLL_OUT "{mhz}.000000 MHz"',
         f"set_global_assignment -name SEED {tag.rsplit('_s', 1)[1] if '_s' in tag.split('mhz')[-1] else 1}",
         f"set_location_assignment {CLOCK_PIN} -to CLOCK_50",
         'set_instance_assignment -name IO_STANDARD "3.3-V LVTTL" -to CLOCK_50']
    write_lines(os.path.join(d, "scan_bench.qsf"), q)
    write_lines(os.path.join(d, "scan_bench.qpf"), ['PROJECT_REVISION = "scan_bench"'])
    write_lines(os.path.join(d, "bench.sdc"), ["create_clock -name CLOCK_50 -period 20.000 [get_ports {CLOCK_50}]",
                                               "derive_pll_clocks", "derive_clock_uncertainty"])
    return tag, d


def outdir(d):
    od = os.path.join(d, "output_files")
    return od if os.path.isdir(od) else d


def parse_build(d):
    od = outdir(d)
    fit = open(os.path.join(od, "scan_bench.fit.summary")).read()
    g = lambda pat: (lambda m: int(m.group(1).replace(",", "")) if m else None)(re.search(pat, fit))
    sta = open(os.path.join(od, "scan_bench.sta.rpt")).read()
    sec = sta.split("Slow 1100mV 85C Model Fmax Summary", 1)
    fm = [float(v) for v, clk in re.findall(r";\s*([\d.]+)\s*MHz\s*;\s*[\d.]+\s*MHz\s*;\s*(\S*u_pll\S*)", sec[1])] if len(sec) > 1 else []
    return {"alms": g(r"Logic utilization \(in ALMs\)\s*:\s*([\d,]+)"), "dsp_blocks": g(r"Total DSP Blocks\s*:\s*([\d,]+)"),
            "m10k": g(r"Total RAM Blocks\s*:\s*([\d,]+)"),
            "dsp_total": g(r"Total DSP Blocks\s*:\s*[\d,]+\s*/\s*([\d,]+)"), "sta_fmax_mhz_slow85": min(fm) if fm else None}


def build(only_tag=None):
    qsh = tool("quartus_sh")
    res = []
    for tag, name, decay, mhz, src in jobs():
        if only_tag and tag != only_tag:
            continue
        tag, d = project(tag, decay, mhz, src)
        print(f"=== {tag} ===", flush=True)
        r = {"tag": tag, "variant": name, "data": src, "pll_mhz": mhz}
        if not os.path.exists(os.path.join(outdir(d), "scan_bench.sof")):   # else already built
            p = subprocess.run([qsh, "--flow", "compile", "scan_bench"], cwd=d,
                               stdout=open(os.path.join(d, "compile.log"), "w"), stderr=subprocess.STDOUT)
            if p.returncode != 0:
                log = open(os.path.join(d, "compile.log"), errors="replace").read()
                r.update(fits=False, error=(re.findall(r"Error \(\d+\): [^\n]+", log) or ["see compile.log"])[0][:300])
        if "fits" not in r:
            r.update(fits=True, **parse_build(d))
        print("  ", r, flush=True)
        res.append(r)
        save({"device": DEVICE, "builds": res})


TCL = r"""
set hw [lindex [get_hardware_names] 0]
set dev [lindex [get_device_names -hardware_name $hw] 0]
start_insystem_source_probe -device_name $dev -hardware_name $hw
write_source_data -instance_index 0 -value_in_hex -value [format %%09X [expr {%(reps)d << 1}]]
write_source_data -instance_index 0 -value_in_hex -value [format %%09X [expr {(%(reps)d << 1) | 1}]]
set t0 [clock milliseconds]
while {1} {
    set p [read_probe_data -instance_index 0 -value_in_hex]
    scan [string range $p end-28 end-28] %%x nib
    if {($nib & 1) || [clock milliseconds] - $t0 > 60000} break
    after 50
}
puts "PROBE $p"
write_source_data -instance_index 0 -value_in_hex -value 000000000
end_insystem_source_probe
"""


def run():
    jc = subprocess.run([tool("jtagconfig")], capture_output=True, text=True).stdout
    print(jc.strip())
    if "No JTAG hardware" in jc or not jc.strip():
        raise SystemExit("board not found: plug the DE0-CV USB-Blaster port and power it on")
    data = load()
    runs = []
    todo = sorted([b for b in data.get("builds", []) if b.get("fits")], key=lambda b: b["pll_mhz"] > 110)  # overclock last
    for b in todo:
        d = os.path.join(BUILD, b["tag"])
        r = {"tag": b["tag"], "variant": b["variant"], "data": b.get("data", "synth"), "pll_mhz": b["pll_mhz"], "pass": False}
        sof = winpath(os.path.join(outdir(d), "scan_bench.sof"))
        pg = subprocess.run([tool("quartus_pgm"), "-c", "1", "-m", "JTAG", "-o", f"p;{sof}"], capture_output=True, text=True)
        if pg.returncode != 0:
            r["error"] = "programming failed: " + pg.stdout[-300:]
        else:
            tcl = os.path.join(d, "run.tcl")
            open(tcl, "w").write(TCL % {"reps": REPS})
            out = subprocess.run([tool("quartus_stp"), "-t", winpath(tcl)], capture_output=True, text=True).stdout
            mt = re.search(r"PROBE\s+([0-9A-Fa-f]+)", out)
            if not mt:
                r["error"] = "no probe readout: " + out[-300:]
            else:
                v = int(mt.group(1), 16)
                cycles, outs, mism = v & (2**48 - 1), (v >> 48) & (2**32 - 1), (v >> 80) & (2**32 - 1)
                done, locked = (v >> 112) & 1, (v >> 113) & 1
                r.update(locked=bool(locked), done=bool(done), tokens=outs, expected_tokens=REPS * T, mismatches=mism,
                         cycles=cycles, tokens_per_cycle=outs / cycles if cycles else None,
                         tokens_per_s=outs / cycles * b["pll_mhz"] * 1e6 if cycles else None,
                         **{"pass": bool(done and locked and outs == REPS * T and mism == 0)})
        print("  ", r, flush=True)
        runs.append(r)
        data["runs"] = runs
        save(data)                                       # one board session only: keep every result


def load():
    return json.load(open(OUT)) if os.path.exists(OUT) else {}


def save(d):
    old = load()
    old.update(d)
    json.dump(old, open(OUT, "w"), indent=2)
    print("->", OUT)


if __name__ == "__main__":
    {"sim": sim, "build": build, "run": run}[sys.argv[1] if len(sys.argv) > 1 else "sim"](*sys.argv[2:])
