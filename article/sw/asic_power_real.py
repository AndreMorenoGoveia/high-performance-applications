"""ASIC power with the input activity of real data instead of the 12.5% default.

Per-bit toggle rate and duty of every lane input are measured on the 1024 tokens of a Mamba-2 1.3B
channel (results/real_vectors_1.3b.npz, the same vectors run on the board), set with
set_power_activity -input_ports, and propagated by OpenSTA through the routed netlist at 250 MHz.
Re-runs the T4.0 place-and-route of each variant (asic_flow.py) with only the activity line changed.
Writes results/asic_power_real.json.
"""
import json, os, re, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models.golden_model_bitexact import encode_cpot
from asic_flow import BIN, BUILD

HERE = os.path.dirname(os.path.abspath(__file__))
r = np.load(os.path.join(HERE, "results", "real_vectors_1.3b.npz"))
T = len(r["x"])
m, k = encode_cpot(r["abar"][:T])
a_q15 = np.round(r["abar"][:T] * 32768).clip(0, 32767).astype(np.int64)


def bits(v, w):
    v = np.asarray(v, dtype=np.int64) & ((1 << w) - 1)
    return ((v[:, None] >> np.arange(w)) & 1)


ports = {"x_in": bits(r["x"], 8), "m_in": bits(m, 1), "k_in": bits(k, 4), "j_in": bits(r["j"], 4),
         "a_q15_in": bits(a_q15, 16),
         "b_flat": np.concatenate([bits(r["b"][:, n], 8) for n in range(r["b"].shape[1])], 1),
         "c_flat": np.concatenate([bits(r["c"][:, n], 8) for n in range(r["c"].shape[1])], 1)}
lines, stats = [], {}
for p, bv in ports.items():
    act = (bv[1:] != bv[:-1]).mean(0)          # transitions per clock cycle, per bit
    duty = bv.mean(0)
    stats[p] = float(act.mean())
    for i in range(bv.shape[1]):
        name = p if bv.shape[1] == 1 else f"{p}[{i}]"
        lines.append(f"set_power_activity -input_ports [get_ports {{{name}}}] -activity {act[i]:.4f} -duty {duty[i]:.4f}")
for p in ("valid_in", "clear", "rst_n"):
    lines.append(f"set_power_activity -input_ports [get_ports {p}] -activity 0 -duty {1 if p != 'clear' else 0}")
act_tcl = "\n".join(lines)


def run(v):
    src = os.path.join(BUILD, f"{v}_T4.0")
    d = os.path.join(BUILD, f"{v}_T4.0_real")
    os.makedirs(d, exist_ok=True)
    tcl = open(os.path.join(src, "pnr.tcl")).read().replace(os.path.join(src, "netlist.v"), os.path.join(src, "netlist.v"))
    tcl = re.sub(r"set_power_activity -input -activity [0-9.]+", lambda _: act_tcl, tcl)
    open(os.path.join(d, "pnr.tcl"), "w").write(tcl)
    out = subprocess.run([f"{BIN}/openroad", "-no_init", "-exit", os.path.join(d, "pnr.tcl")],
                         capture_output=True, text=True, timeout=1800).stdout
    open(os.path.join(d, "pnr.log"), "w").write(out)
    tot = re.search(r"^Total\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)", out, re.M)
    p = float(tot.group(4))
    return v, {"power_total_w": p, "energy_pj_per_cycle": p * 4.0 * 1e3}


if __name__ == "__main__":
    vs = ["scan_cpot_s32_g10_round", "scan_mult_q15_s32_g10", "scan_cpot_s16_g0_trunc"]
    with ThreadPoolExecutor(3) as ex:
        res = dict(ex.map(run, vs))
    json.dump({"clock_mhz": 250, "source": "real_vectors_1.3b.npz", "mean_input_activity": stats, "results": res},
              open(os.path.join(HERE, "results", "asic_power_real.json"), "w"), indent=2)
    print(json.dumps(stats, indent=1)); print(json.dumps(res, indent=1))
