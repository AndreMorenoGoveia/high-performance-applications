"""FPGA power with the input activity of real data (per-pin toggle rates instead of the 12.5% default).

Same per-bit activity as asic_power_real.py (1024 tokens of a Mamba-2 1.3B channel), set as
POWER_TOGGLE_RATE_PERCENTAGE / POWER_STATIC_PROBABILITY on each virtual input pin; the Power Analyzer
propagates it through the fitted netlist at 50 MHz (same setting as quartus_power.py).
Env: QUARTUS_BIN, QUARTUS_BUILD (on /mnt/c for a Windows Quartus). Writes results/fpga_power_real.json.
"""
import json, os, re, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import synth_quartus as sq
from synth_yosys import JOBS, HERE
import asic_power_real as apr      # per-bit activity of the real vectors (ports dict)
import numpy as np

QBIN = os.environ["QUARTUS_BIN"]
BUILD = os.environ["QUARTUS_BUILD"]
exe = lambda t: os.path.join(QBIN, t + (".exe" if os.path.exists(os.path.join(QBIN, t + ".exe")) else ""))
NAMES = ["scan_cpot_s32_g10_round", "scan_mult_q15_s32_g10"]


def assignments():
    q = []
    for p, bv in apr.ports.items():
        act, duty = (bv[1:] != bv[:-1]).mean(0), bv.mean(0)
        for i in range(bv.shape[1]):
            name = p if bv.shape[1] == 1 else f"{p}[{i}]"
            q.append(f'set_instance_assignment -name POWER_TOGGLE_RATE_PERCENTAGE {max(100 * act[i], 0.01):.2f} -to "{name}"')
            q.append(f'set_instance_assignment -name POWER_STATIC_PROBABILITY {duty[i]:.4f} -to "{name}"')
    for p, duty in (("valid_in", 1), ("clear", 0), ("rst_n", 1)):
        q.append(f'set_instance_assignment -name POWER_TOGGLE_RATE_PERCENTAGE 0.01 -to "{p}"')
        q.append(f'set_instance_assignment -name POWER_STATIC_PROBABILITY {duty} -to "{p}"')
    return q


def run(n):
    job = next(j for j in JOBS if j["name"] == n)
    d = os.path.join(BUILD, n)
    sq.write_project(job, d)
    open(os.path.join(d, "clk.sdc"), "w").write("create_clock -name clk -period 20.000 [get_ports {clk}]\nderive_clock_uncertainty\n")
    with open(os.path.join(d, f"{n}.qsf"), "a") as f:
        f.write("\n".join(assignments()) + "\n")
    for tool, args in (("quartus_sh", ["--flow", "compile", n]), ("quartus_pow", [n])):
        r = subprocess.run([exe(tool), *args], cwd=d, capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError(f"{n} {tool}: " + "\n".join(l for l in r.stdout.splitlines() if "Error" in l)[:2000])
    rpt = open(next(p for p in (os.path.join(d, "output_files", f"{n}.pow.rpt"), os.path.join(d, f"{n}.pow.rpt"))
                    if os.path.exists(p))).read()
    g = lambda pat: float(re.search(pat, rpt).group(1))
    return n, {"core_dynamic_mw": g(r"Core Dynamic Thermal Power Dissipation\s*;\s*([\d.]+) mW"),
               "confidence": re.search(r"Power Estimation Confidence\s*;\s*([^;]+);", rpt).group(1).strip()}


if __name__ == "__main__":
    with ThreadPoolExecutor(2) as ex:
        res = dict(ex.map(run, NAMES))
    json.dump({"clock_mhz": 50, "source": "real_vectors_1.3b.npz", "results": res},
              open(os.path.join(HERE, "results", "fpga_power_real.json"), "w"), indent=2)
    print(json.dumps(res, indent=1))
