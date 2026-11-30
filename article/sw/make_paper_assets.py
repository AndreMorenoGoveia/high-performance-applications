"""
Builds every number-bearing table and figure of the paper from results/*.json,
so the manuscript contains no hand-typed results.
Outputs: paper/generated/*.tex and paper/figures/*.pdf
"""

from __future__ import annotations
import json
import re
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix"})   # Times-like, matches the paper text

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
PAPER = os.path.join(os.path.dirname(HERE), "paper")
GEN = os.path.join(PAPER, "generated")
FIG = os.path.join(PAPER, "figures")

SERIES = ["#222222", "#9a9a9a", "#5f5f5f", "#b4501e", "#d9a27f"]   # Q1.15, PoT k>=1, PoT k>=0, CPoT, CPoT-2: grey for
                                                                    # existing schemes, accent for this work (matches TikZ figures)
MARKERS = ["o", "s", "^", "D", "v"]
LINESTYLES = ["-", (0, (4, 2)), (0, (1, 1.5)), "-", (0, (4, 2))]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
MODE_LABEL = {"fixed16": "Q1.15 (mult.)", "pot": "PoT $2^{-k}$, $k\\geq1$",
              "pot0": "PoT $2^{-k}$, $k\\geq0$", "cpot": "CPoT", "cpot2": "CPoT-2"}


def load(name):
    p = os.path.join(RES, name)
    return json.load(open(p)) if os.path.exists(p) else None


def br(x, d=2):
    """Brazilian decimal comma."""
    s = f"{x:.{d}f}"
    if float(s) == 0:
        s = s.lstrip("-")
    return s.replace(".", "{,}")


def thousands(n):
    return f"{n:,}".replace(",", ".")


def write(name, s):
    os.makedirs(GEN, exist_ok=True)
    with open(os.path.join(GEN, name), "w") as f:
        f.write(s)
    print("  wrote", name)


def style(ax):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(INK2)
        ax.spines[sp].set_linewidth(0.6)
    ax.tick_params(colors=INK2, labelsize=7.5, width=0.6)
    ax.grid(True, color=GRID, lw=0.5)
    ax.set_axisbelow(True)


# ------------------------------------------------------------------------------

def verification_table():
    v = load("rtl_verification.json")
    lab = {"scan_cpot_s32_g10_round": "CPoT, 32 bits, 10 bits de guarda, arredondamento (proposta)",
           "scan_cpot_s16_g0_trunc": "CPoT, 16 bits, truncamento (legado)",
           "scan_mult_q15_s32_g10": "Multiplicador Q1.15, 32 bits (baseline)"}
    by = {t["test"]: t for t in v["tests"]}
    rows = [f"{l} & {thousands(by[n]['checked'])} & {by[n]['mismatches']} \\\\" for n, l in lab.items()]
    tot = sum(by[n]["checked"] for n in lab)
    mis = sum(by[n]["mismatches"] for n in lab)
    rows += ["\\midrule", f"\\textbf{{Total}} & \\textbf{{{thousands(tot)}}} & \\textbf{{{mis}}} \\\\"]
    write("tab_verification.tex", "\n".join(rows) + "\n\\bottomrule\n")
    return tot, mis


def abar_table():
    r = load("long_range_results.json")
    e1, e2 = r["E1_grid_0.90_0.999"], r["E2_readout_vs_L"]
    Ls = e2["seq_lengths"]
    idx = [Ls.index(L) for L in (256, 4096, 16384)]
    rows = []
    hw = {"fixed16": "1 mult.", "pot": "1 shift", "pot0": "1 shift", "cpot": "1 shift + 1 sub.",
          "cpot2": "2 shifts + 2 sub."}
    for m in ["fixed16", "pot", "pot0", "cpot", "cpot2"]:
        g = e1[m]
        tau = "$\\infty$" if not np.isfinite(g["tau_rel_err_median"]) else br(100 * g["tau_rel_err_median"], 1) + "\\%"
        sq = " & ".join(br(e2[m]["sqnr_mean"][i], 1) for i in idx)
        name = MODE_LABEL[m] + (" (só software)" if m == "cpot2" else "")
        rows.append(f"{name} & {hw[m]} & {g['distinct_levels']} & {br(g['max_abs_err'], 4)} & {tau} & {sq} \\\\")
    write("tab_abar.tex", "\n".join(rows) + "\n\\bottomrule\n")

    e3, e4 = r["E3_integer_impulse"], r["E4_integer_random_sqnr"]
    lab = {"legacy_s16_g0_trunc": "Legado: 16 bits, sem guarda, truncamento",
           "proposed_s32_g10_round": "Corrigido: 32 bits, 10 bits de guarda, arredondamento",
           "mult_q15_s32_g10": "Baseline: multiplicador Q1.15, 32 bits"}
    rows = []
    for name in ["legacy_s16_g0_trunc", "proposed_s32_g10_round", "mult_q15_s32_g10"]:
        imp = e3.get(name)
        cells = " & ".join(br(imp[k]["h_over_ideal_at_4tau"], 2) for k in ("8", "10", "12")) if imp else "--- & --- & ---"
        rows.append(f"{lab[name]} & {cells} & {br(e4[name]['sqnr_mean_db'], 1)} \\\\")
    write("tab_state.tex", "\n".join(rows) + "\n\\bottomrule\n")


def long_range_figure():
    r = load("long_range_results.json")
    e2, e3 = r["E2_readout_vs_L"], r["E3_integer_impulse"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(5.6, 2.45))
    Ls = e2["seq_lengths"]
    for i, m in enumerate(["fixed16", "pot", "pot0", "cpot", "cpot2"]):
        a.plot(Ls, e2[m]["sqnr_mean"], color=SERIES[i], marker=MARKERS[i], ms=4, lw=1.4, ls=LINESTYLES[i], label=MODE_LABEL[m])
    a.set_xscale("log", base=2)
    a.set_xlabel("Comprimento $L$", color=INK, fontsize=8.5, labelpad=1)
    a.set_ylabel("SQNR de $y_L$ (dB)", color=INK, fontsize=8.5)
    a.set_title("(a) Quantização de $\\bar{A}_t$", fontsize=9, color=INK)
    style(a)
    a.legend(fontsize=7.5, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.33), handlelength=1.8, columnspacing=0.8)

    k = 10
    tau = 2 ** k
    t = np.arange(4 * tau + 1)
    ideal = (1 - 2.0 ** -k) ** t
    # re-simulate trajectories with the golden model for the plot
    from models.golden_model_bitexact import LEGACY_16, PROPOSED_32, _shr
    for i, (cfg, lab) in enumerate(((LEGACY_16, "16 bits, trunc. (legado)"), (PROPOSED_32, "32 bits, guarda 10, arred."))):
        h = np.array([4096 << cfg.guard], dtype=np.int64)
        tr = [h[0]]
        for _ in t[1:]:
            h = h - _shr(h, k, cfg.round_shift)
            tr.append(h[0])
        b.plot(t / tau, np.array(tr) / (4096 << cfg.guard), color=SERIES[[2, 3][i]], lw=1.6, label=lab)
    b.plot(t / tau, ideal, color=INK, lw=1.0, ls=(0, (3, 3)), label="ideal $(1-2^{-10})^t$", zorder=3)
    b.set_yscale("log")
    b.set_xlabel("Tempo $t/\\tau$ ($\\tau = 2^{10}$ passos)", color=INK, fontsize=8.5, labelpad=1)
    b.set_ylabel("$h_t / h_0$", color=INK, fontsize=8.5)
    b.set_title("(b) Resposta ao impulso do estado inteiro", fontsize=9, color=INK)
    style(b)
    b.legend(fontsize=7.5, frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.33), handlelength=1.8, columnspacing=0.8)
    fig.tight_layout()
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(os.path.join(FIG, "fig_long_memory.pdf"), bbox_inches="tight")
    plt.close(fig)
    print("  wrote fig_long_memory.pdf")


ABL_LABEL = {
    "S0_fp32": "S0 & FP32 (referência) & FP32 & float exato",
    "S1_w8a8": "S1 & W8A8, \\emph{scan} ideal & INT8 & float exato",
    "S2_q15": "S2 & \\emph{scan} inteiro & INT8 & Q1.15 (mult.)",
    "S3_pot1": "S3 & \\emph{scan} inteiro & INT8 & PoT, $k\\geq1$",
    "S4_pot0": "S4 & \\emph{scan} inteiro & INT8 & PoT, $k\\geq0$",
    "S5_cpot": "S5 & \\emph{scan} inteiro & INT8 & CPoT",
    "S6_cpot2": "S6 & \\emph{scan} inteiro & INT8 & CPoT-2 (só software)",
}
INT_LABEL = {
    "int_mult_q15_s32": "S2$^\\dagger$ & \\multicolumn{2}{l}{S2 com \\emph{scan} inteiro bit-exato} & Q1.15, 32b",
    "int_cpot_s32_g10_round": "S5$^\\dagger$ & \\multicolumn{2}{l}{S5 com \\emph{scan} inteiro bit-exato} & CPoT, 32b",
    "int_cpot_s16_g0_trunc": "S5$^\\ddagger$ & \\multicolumn{2}{l}{S5 com estado legado (16b, trunc.)} & CPoT, 16b",
}


def _num(c):
    """Numeric value of a formatted table cell: '$92{,}7 \pm 0{,}3$', '7/10', '3.299', '$\geq$400'."""
    c = c.replace("$\\geq$", "").split("\\pm")[0].replace("$", "").strip()
    if "/" in c:
        a, b = c.split("/")
        return int(a) / int(b)
    return float(c.replace(".", "").replace("{,}", "."))


def bold_best(rows, ncols, higher, skip=()):
    """Bold the best value of each of the last `ncols` columns (ties included), the usual convention.
    `higher[i]` says whether larger is better in column i; rows whose index is in `skip` are not ranked."""
    cells = [r.split(" & ") for r in rows]
    for i in range(ncols):
        col = len(cells[0]) - ncols + i
        vals = {r: _num(cs[len(cs) - ncols + i]) for r, cs in enumerate(cells) if r not in skip}
        best = (max if higher[i] else min)(vals.values())
        for r, v in vals.items():
            if v == best:
                k = len(cells[r]) - ncols + i
                c = cells[r][k]
                cells[r][k] = f"{{\\boldmath{c}}}" if c.startswith("$") else f"\\textbf{{{c}}}"
    return [" & ".join(cs) for cs in cells]


TASK_ORDER = ("ecg5000", "cue256", "cue1024", "win512")
SHORT = {"ecg5000": "ecg", "cue256": "cueA", "cue1024": "cueB", "win512": "win"}
TAG = {"ecg5000": "Ecg", "cue256": "CueA", "cue1024": "CueB", "win512": "Win"}


def ablation_table():
    tasks = [t for t in TASK_ORDER if load(f"ablation_{t}.json")]
    data = {t: load(f"ablation_{t}.json") for t in tasks}
    pm = lambda vals: f"${br(np.mean(vals), 1)} \\pm {br(np.std(vals), 1)}$"
    # recall is all-or-nothing per seed: report seeds solved (acc > 90%) instead of mean +- std
    cell = lambda vals, t="": f"{sum(a > 90 for a in vals)}/{len(vals)}" if t.startswith("cue") else pm(vals)
    rows = []
    for name, label in ABL_LABEL.items():
        cs = []
        for t in tasks:
            c = data[t]["configs"].get(name)
            cs.append(cell(c["acc"], t) if c else "---")
            if t == "ecg5000":
                cs.append(cell(c["bal_acc"]) if c else "---")
        rows.append(label + " & " + " & ".join(cs))
    for parent, ints in (("S2_q15", ["int_mult_q15_s32"]),
                         ("S5_cpot", ["int_cpot_s32_g10_round", "int_cpot_s16_g0_trunc"])):
        for iname in ints:
            cs = []
            for t in tasks:
                c = data[t]["configs"].get(parent, {}).get("int_eval", {}).get(iname)
                cs.append(cell(c["acc"], t) if c else "---")
                if t == "ecg5000":
                    cs.append(cell(c["bal_acc"]) if c else "---")
            rows.append(INT_LABEL[iname] + " & " + " & ".join(cs))
    rows = [r + " \\\\" for r in bold_best(rows, 5, [True] * 5)]
    rows.insert(len(ABL_LABEL), "\\midrule")
    body = "\n".join(rows) + "\n"

    head = {"ecg5000": "\\multicolumn{2}{c}{ECG5000 ($L=140$)}", "cue256": "Record. $L=256$",
            "cue1024": "Record. $L=1024$", "win512": "Janela $L=512$"}
    sub = {"ecg5000": "Acur. & Acur. bal.", "cue256": "Resolve", "cue1024": "Resolve", "win512": "Acur."}
    ncols = sum(2 if t == "ecg5000" else 1 for t in tasks)
    write("tab_ablation.tex",
          f"\\begin{{tabular}}{{llll{'c' * ncols}}}\n\\toprule\n"
          f" & & & & {' & '.join(head[t] for t in tasks)} \\\\\n"
          f"ID & Configuração & Projeções & $\\bar{{A}}_t$ & {' & '.join(sub[t] for t in tasks)} \\\\\n\\midrule\n"
          + body + "\\bottomrule\n\\end{tabular}\n")
    meta = []
    for t in tasks:
        d = data[t]
        meta.append(f"{t}: L={d['seq_len']}, treino={d['n_train']}, teste={d['n_test']}, "
                    f"épocas={d['epochs']}, seeds={len(d['seeds'])}")
    write("ablation_meta.tex", "% " + " | ".join(meta) + "\n")

    s = data[tasks[0]]["configs"]["S5_cpot"]["summary"]
    macros = {"NParams": thousands(s["total_params"])}
    for t in TASK_ORDER:                            # missing tasks stay visibly pending
        for a_ in ("Seeds", "Epochs", "Train", "Test"):
            macros[f"{a_}{TAG[t]}"] = "\\textbf{??}"
    for t in tasks:
        d = data[t]
        macros[f"Seeds{TAG[t]}"] = str(len(d["seeds"]))
        macros[f"Epochs{TAG[t]}"] = str(d["epochs"])
        macros[f"Train{TAG[t]}"] = thousands(d["n_train"])
        macros[f"Test{TAG[t]}"] = thousands(d["n_test"])
    # per task/config results: \acc{task}{id}, \solved{task}{id} (seeds with acc > 90%)
    lines = ["\\providecommand{\\acc}[2]{\\csname acc@#1@#2\\endcsname}",
             "\\providecommand{\\solved}[2]{\\csname solved@#1@#2\\endcsname}"]
    short = SHORT
    for t in tasks:
        for name, c in data[t]["configs"].items():
            cid = name.split("_")[0]
            entries = [(cid, c["acc"])] + [(cid + iname.split("_")[1] + iname.split("_")[2], r["acc"])
                                           for iname, r in c["int_eval"].items()]
            for key, accs in entries:
                lines.append(f"\\expandafter\\def\\csname acc@{short[t]}@{key}\\endcsname{{{br(np.mean(accs), 1)}}}")
                lines.append(f"\\expandafter\\def\\csname solved@{short[t]}@{key}\\endcsname"
                             f"{{{sum(a > 90 for a in accs)}/{len(accs)}}}")
    write("macros_ablation.tex", "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in macros.items())
          + "\n".join(lines) + "\n")


SCAN_HW = {"scan_cpot_s32_g10_round": "CPoT, 32b + guarda (proposta)",
           "scan_cpot_s16_g0_trunc": "CPoT, 16b, trunc. (legado, incorreto)",
           "scan_mult_q15_s32_g10": "Multiplicador Q1.15, 32b (baseline)"}


def quartus_table():
    q = load("quartus_dse.json")
    by = {r["name"]: r for r in q["results"]}
    pw = {r["name"]: r for r in (load("quartus_power.json") or {"results": []})["results"]}
    for n in by:
        by[n]["dyn_mw"] = pw.get(n, {}).get("core_dynamic_mw")
    rows = [f"{l} & {thousands(by[n]['alms'])} & {thousands(by[n]['registers'])} & {by[n]['dsp_blocks']} & "
            f"{br(by[n]['fmax_mhz_slow100'], 1)} & {br(by[n]['dyn_mw'], 1)} \\\\" for n, l in SCAN_HW.items()]
    write("tab_quartus.tex", "\n".join(rows) + "\n\\bottomrule\n")
    ver = q["tool"][1].split("Build")[0].replace("Version", "").strip()
    write("macros_quartus.tex", f"\\newcommand{{\\QuartusVersion}}{{Quartus Prime Lite {ver}}}\n")
    return by


def asic_table():
    """Nangate45 OpenROAD results: fmax from the tightest run, area/power at the iso-frequency run."""
    a = load("asic_nangate45.json")
    if not a:
        return {}
    res = a["results"]
    iso = max(r["period_ns"] for r in res)                      # every variant meets the slowest target
    by = {}
    for n in SCAN_HW:
        rs = [r for r in res if r["name"] == n]
        it = next(r for r in rs if r["period_ns"] == iso)
        tight = min(rs, key=lambda r: r["period_ns"])
        by[n] = dict(it, fmax_best=tight["fmax_mhz"], fmax_met=tight["wns_ns"] >= 0, iso_mhz=1000 / iso)
    ge = lambda n: "$\\geq$" if by[n]["fmax_met"] else ""        # target met: fmax is only a lower bound
    rows = [f"{l} & {thousands(round(by[n]['design_area_um2']))} & {ge(n)}{br(by[n]['fmax_best'], 0)} & "
            f"{br(by[n]['power_total_w'] * 1e3, 1)} & {br(by[n]['energy_pj_per_cycle'], 1)} \\\\"
            for n, l in SCAN_HW.items()]
    write("tab_asic.tex", "\n".join(rows) + "\n\\bottomrule\n")
    return by


def summary_table(qby, aby):
    """Main result: proposal (CPoT lane) against the baseline (Q1.15 multiplier lane), accuracy and cost."""
    from ptq_stats import compare
    from scipy.stats import ttest_ind
    win = load("ablation_win512.json")["configs"]
    w = {k: np.array(win[k]["acc"]) for k in ("S2_q15", "S5_cpot")}
    # Holm over the 5 pre-planned window comparisons; S5 vs S2 is the 3rd smallest p (factor 3), as in the text
    p_win = min(1, 3 * ttest_ind(w["S5_cpot"], w["S2_q15"], equal_var=False).pvalue)
    R = {k: load(f"ptq_{k}.json")[k] for k, _ in PTQ_MODELS}
    lq = {k: compare(R[k]["lane32ch_dfold_cpot"], R[k]["lane32ch_dfold_q15"], np.random.default_rng(0)) for k, _ in PTQ_MODELS}
    ps = sorted((lq[k]["p_mcnemar"], k) for k in lq)
    holm, prev = {}, 0
    for i_, (pv, k) in enumerate(ps):
        prev = max(prev, min(1, (len(ps) - i_) * pv)); holm[k] = prev
    big = R["1.3b"]
    b = load("board_de0cv.json")
    sta = {v: np.array([x["sta_fmax_mhz_slow85"] for x in b["builds"] if x["variant"] == v and x["pll_mhz"] > 50])
           for v in ("cpot", "mult")}
    p_sta = ttest_ind(sta["cpot"], sta["mult"], equal_var=False).pvalue
    runs = b["runs"] + b.get("repeats", []) + b.get("repeats_extra", [])
    okmax = {v: max(r["pll_mhz"] for r in runs if r["pass"] and r["tag"].startswith(v)) for v in ("cpot", "mult")}
    c, m_ = qby["scan_cpot_s32_g10_round"], qby["scan_mult_q15_s32_g10"]
    ac, am = aby["scan_cpot_s32_g10_round"], aby["scan_mult_q15_s32_g10"]
    real = load("asic_power_real.json")
    if real:
        ac = dict(ac, energy_pj_per_cycle=real["results"]["scan_cpot_s32_g10_round"]["energy_pj_per_cycle"])
        am = dict(am, energy_pj_per_cycle=real["results"]["scan_mult_q15_s32_g10"]["energy_pj_per_cycle"])
    fpw = (load("fpga_power_real.json") or {}).get("results")   # fpga_power_real.py, real input activity
    rel = lambda x, y: ("+" if x > y else "$-$") + br(abs(100 * (x / y - 1)), 0) + "\%"
    pfmt = lambda p: br(p, 2) if p >= 0.01 else "{}\\cdot10^{{{}}}".format(*f"{p:.0e}".split("e")[0:1], int(f"{p:.0e}".split("e")[1]))
    pm = lambda a: f"${br(a.mean(), 1)} \\pm {br(a.std(ddof=1 if len(a) > 10 else 0), 1)}$"
    # (label, baseline, proposal, difference, higher_is_better, significant)
    d_acc = round(100 * big["lane32ch_dfold_cpot"]["lambada_acc"], 1) - round(100 * big["lane32ch_dfold_q15"]["lambada_acc"], 1)
    rows = [
        ("Janela $L=512$, modelo treinado (\\%)", pm(w["S2_q15"]), pm(w["S5_cpot"]),
         f"${br(round(w['S5_cpot'].mean(), 1) - round(w['S2_q15'].mean(), 1), 1)}$ pt ($p={br(p_win, 2)}$)", True, p_win < 0.05),
        ("LAMBADA, Mamba-2 1,3B (\\%)", br(100 * big["lane32ch_dfold_q15"]["lambada_acc"], 1),
         br(100 * big["lane32ch_dfold_cpot"]["lambada_acc"], 1), f"${br(d_acc, 1)}$ pt ($p={br(holm['1.3b'], 2)}$)", True, holm["1.3b"] < 0.05),
        ("Perplexidade WikiText-2, 1,3B", br(big["lane32ch_dfold_q15"]["wikitext2_ppl"], 2), br(big["lane32ch_dfold_cpot"]["wikitext2_ppl"], 2),
         "+" + br(100 * (round(big["lane32ch_dfold_cpot"]["wikitext2_ppl"], 2) / round(big["lane32ch_dfold_q15"]["wikitext2_ppl"], 2) - 1), 1)
         + ("\\% ($p<10^{-4}$)" if lq["1.3b"]["p_boot"] < 1e-4 else f"\\% ($p={br(lq['1.3b']['p_boot'], 2)}$)"),
         False, lq["1.3b"]["p_boot"] < 0.05),   # bootstrap with 10k resamples: p=0 means p<1e-4
        None,
        ("FPGA, blocos DSP", str(m_["dsp_blocks"]), str(c["dsp_blocks"]), rel(c["dsp_blocks"], m_["dsp_blocks"]), False, True),
        ("FPGA, ALMs", thousands(m_["alms"]), thousands(c["alms"]), rel(c["alms"], m_["alms"]), False, True),
        ("FPGA, \\emph{lanes} no chip (112 DSPs)", str(112 // m_["dsp_blocks"]), str(112 // c["dsp_blocks"]),
         f"{(112 // c['dsp_blocks']) / (112 // m_['dsp_blocks']):.0f}$\\times$", True, True),
        ("FPGA, vazão no chip (M\\emph{tokens}/s)", br((112 // m_["dsp_blocks"]) * m_["fmax_mhz_slow100"], 1),
         br((112 // c["dsp_blocks"]) * c["fmax_mhz_slow100"], 1),
         br((112 // c["dsp_blocks"]) * c["fmax_mhz_slow100"] / ((112 // m_["dsp_blocks"]) * m_["fmax_mhz_slow100"]), 1) + "$\\times$", True, True),
        (f"FPGA, F$_{{\\max}}$ de pior caso, 85\\,°C (MHz)", pm(sta["mult"]), pm(sta["cpot"]),
         rel(sta["cpot"].mean(), sta["mult"].mean()) + f" ($p={pfmt(p_sta)}$)", True, True),
    ] + ([("FPGA, potência a 50\\,MHz (mW)", br(fpw["scan_mult_q15_s32_g10"]["core_dynamic_mw"], 1),
            br(fpw["scan_cpot_s32_g10_round"]["core_dynamic_mw"], 1),
            rel(fpw["scan_cpot_s32_g10_round"]["core_dynamic_mw"], fpw["scan_mult_q15_s32_g10"]["core_dynamic_mw"]), False, True)]
          if fpw else []) + [
        None,
        ("ASIC, área ($\\mu$m$^2$)", thousands(round(am["design_area_um2"])), thousands(round(ac["design_area_um2"])),
         rel(ac["design_area_um2"], am["design_area_um2"]), False, True),
        ("ASIC, energia por passo (pJ)", br(am["energy_pj_per_cycle"], 1), br(ac["energy_pj_per_cycle"], 1),
         rel(ac["energy_pj_per_cycle"], am["energy_pj_per_cycle"]), False, True),
        ("ASIC, F$_{\\max}$ (MHz)", br(am["fmax_best"], 0), br(ac["fmax_best"], 0), rel(ac["fmax_best"], am["fmax_best"]), True, True),
    ]
    heads = ["\\multicolumn{4}{l}{\\emph{Acurácia}} \\\\", "\\multicolumn{4}{l}{\\emph{FPGA Cyclone~V}} \\\\",
             "\\multicolumn{4}{l}{\\emph{ASIC 45\\,nm}} \\\\"]
    bold = lambda x: f"{{\\boldmath{x}}}" if x.startswith("$") else f"\\textbf{{{x}}}"
    out = []
    for r in rows:
        if r is None:
            out.append("\\midrule")
            continue
        lab, bb, pp, diff, hi, sig = r
        vb, vp = _num(bb), _num(pp)
        if not sig or vb == vp:            # not significantly different: both count as best
            bb, pp = bold(bb), bold(pp)
        elif (vp > vb) == hi:
            pp = bold(pp)
        else:
            bb = bold(bb)
        out.append(f"{lab} & {bb} & {pp} & {diff} \\\\")
    write("tab_summary.tex", "\n".join(out) + "\n\\bottomrule\n")


def number_macros(ver_tot, ver_mis, qby, aby):
    r = load("long_range_results.json")
    e1, e3, e4 = r["E1_grid_0.90_0.999"], r["E3_integer_impulse"], r["E4_integer_random_sqnr"]
    c, m_ = qby["scan_cpot_s32_g10_round"], qby["scan_mult_q15_s32_g10"]
    m = {
        "VerTests": "3", "VerTotal": thousands(ver_tot), "VerMism": str(ver_mis),
        "SqnrLegacy": br(e4["legacy_s16_g0_trunc"]["sqnr_mean_db"], 1),
        "SqnrProposed": br(e4["proposed_s32_g10_round"]["sqnr_mean_db"], 1),
        "SqnrMult": br(e4["mult_q15_s32_g10"]["sqnr_mean_db"], 1),
        "ImpLegacyTwelve": br(e3["legacy_s16_g0_trunc"]["12"]["h_over_ideal_at_4tau"], 1),
        "ImpLegacyEight": br(e3["legacy_s16_g0_trunc"]["8"]["h_over_ideal_at_4tau"], 2),
        "TauErrCpot": br(100 * e1["cpot"]["tau_rel_err_median"], 1) + "\\%",
        "TauErrCpotTwo": br(100 * e1["cpot2"]["tau_rel_err_median"], 1) + "\\%",
        "TauErrPot": br(100 * e1["pot"]["tau_rel_err_median"], 1) + "\\%",
        "LevelsCpot": str(e1["cpot"]["distinct_levels"]),
        "DspCpot": str(c["dsp_blocks"]), "DspMult": str(m_["dsp_blocks"]),
        "AlmCpot": thousands(c["alms"]), "AlmMult": thousands(m_["alms"]),
        "FmaxCpot": br(c["fmax_mhz_slow100"], 1), "FmaxMult": br(m_["fmax_mhz_slow100"], 1),
        "DspSaving": br(100 * (1 - c["dsp_blocks"] / m_["dsp_blocks"]), 0) + "\\%",
        "LanesCpot": str(112 // c["dsp_blocks"]), "LanesMult": str(112 // m_["dsp_blocks"]),
        # 5CSEBA6U23I7: 112 DSP blocks, 41,910 ALMs (fit summary); ALMs alone would allow many more lanes
        "LanesAlmCpot": str(41910 // c["alms"]), "LanesAlmMult": str(41910 // m_["alms"]),
        "ChipSpeedup": br((112 // c["dsp_blocks"]) * c["fmax_mhz_slow100"] / ((112 // m_["dsp_blocks"]) * m_["fmax_mhz_slow100"]), 1),
        "QPowCpot": br(c["dyn_mw"], 1), "QPowMult": br(m_["dyn_mw"], 1),
    }
    if aby:
        ac, am = aby["scan_cpot_s32_g10_round"], aby["scan_mult_q15_s32_g10"]
        real = load("asic_power_real.json")      # input activity of real Mamba-2 1.3B data (asic_power_real.py)
        if real:
            ac = dict(ac, energy_pj_per_cycle=real["results"]["scan_cpot_s32_g10_round"]["energy_pj_per_cycle"])
            am = dict(am, energy_pj_per_cycle=real["results"]["scan_mult_q15_s32_g10"]["energy_pj_per_cycle"])
        m.update({
            "AsicAreaCpot": thousands(round(ac["design_area_um2"])), "AsicAreaMult": thousands(round(am["design_area_um2"])),
            "AsicAreaSaving": br(100 * (1 - ac["design_area_um2"] / am["design_area_um2"]), 0) + "\\%",
            "AsicFmaxCpot": br(ac["fmax_best"], 0), "AsicFmaxMult": br(am["fmax_best"], 0),
            "AsicIsoMhz": br(ac["iso_mhz"], 0),
            "AsicPowCpot": br(ac["power_total_w"] * 1e3, 1), "AsicPowMult": br(am["power_total_w"] * 1e3, 1),
            "AsicEnergyCpot": br(ac["energy_pj_per_cycle"], 1), "AsicEnergyMult": br(am["energy_pj_per_cycle"], 1),
            "AsicEnergySaving": br(100 * (1 - ac["energy_pj_per_cycle"] / am["energy_pj_per_cycle"]), 0) + "\\%",
            # energy saved per state element per step (lane has 16 states), and for one Mamba layer of
            # Nemotron 3 Ultra (256 heads x 64 channels x 128 states = 2^21 elements) per generated token
            # per state element per step, and with ~10 pJ of local SRAM read+write per 32-bit element (Horowitz)
            "AsicPerStateCpot": br(ac["energy_pj_per_cycle"] / 16, 1), "AsicPerStateMult": br(am["energy_pj_per_cycle"] / 16, 1),
            "AsicSaveWithSram": br(100 * (1 - (ac["energy_pj_per_cycle"] / 16 + 10) / (am["energy_pj_per_cycle"] / 16 + 10)), 0) + "\\%",
            "AsicSavedPerState": br((am["energy_pj_per_cycle"] - ac["energy_pj_per_cycle"]) / 16, 1),
            "AsicSavedPerLayer": br((am["energy_pj_per_cycle"] - ac["energy_pj_per_cycle"]) / 16 * 2**21 * 1e-6, 1),
        })
    write("macros_numbers.tex", "".join(f"\\newcommand{{\\{k}}}{{{val}}}\n" for k, val in m.items()))


PTQ_MODELS = [("130m", "130M"), ("370m", "370M"), ("780m", "780M"), ("1.3b", "1,3B")]


def ptq_assets():
    """Pretrained Mamba-2 (no retraining) with the scan formats: table + macros (ptq_mamba2.py, ptq_stats.py)."""
    from ptq_stats import compare
    R = {k: load(f"ptq_{k}.json")[k] for k, _ in PTQ_MODELS}
    groups = [[("float", "FP32"), ("pot", "decaimento PoT, $k\\geq1$"), ("cpot", "decaimento CPoT")],
              [("cpot_dpot", "CPoT, $\\Delta_t=2^{-j}$"), ("cpot_int8", "CPoT, INT8 por tensor"),
               ("cpot_int8ch", "CPoT, INT8 por canal")],
              [("lane32ch_dfold_cpot", "\\emph{lane} CPoT (proposta)"), ("lane32ch_dfold_q15", "\\emph{lane} Q1.15 (baseline)")]]
    rows = []
    for g in groups:
        for v, lab in g:
            rows.append(lab + "".join(f" & {br(100 * R[k][v]['lambada_acc'], 1)} & {br(R[k][v]['wikitext2_ppl'], 2)}"
                                      for k, _ in PTQ_MODELS))
    rows = bold_best(rows, 2 * len(PTQ_MODELS), [True, False] * len(PTQ_MODELS))
    out, n = [], 0
    for g in groups:
        out += [r + " \\\\" for r in rows[n:n + len(g)]] + ["\\midrule"]
        n += len(g)
    write("tab_ptq.tex", "\n".join(out[:-1]) + "\n\\bottomrule\n")

    rng = np.random.default_rng(0)
    S = {k: {p: compare(R[k][a], R[k][b], rng) for p, (a, b) in
             {"cpot": ("cpot", "float"), "lane": ("lane32ch_dfold_cpot", "float"),
              "lq": ("lane32ch_dfold_cpot", "lane32ch_dfold_q15")}.items()} for k, _ in PTQ_MODELS}
    pct = lambda r: br(100 * (r - 1), 1)
    A = lambda k, v: round(100 * R[k][v]["lambada_acc"], 1)          # as printed in Table 3
    P = lambda k, v: round(R[k][v]["wikitext2_ppl"], 2)
    pr = lambda k, a, b: P(k, a) / P(k, b)
    lq = sorted(S[k]["lq"]["p_mcnemar"] for k, _ in PTQ_MODELS)
    holm = min(1, len(lq) * lq[0])                                     # smallest Holm-adjusted p
    sat = sum(R[k][v]["sat_events"] for k, _ in PTQ_MODELS for v in ("lane32ch_dfold_cpot", "lane32ch_dfold_q15"))
    big = S["1.3b"]
    m = {
        "PtqCpotPMin": br(min(S[k]["cpot"]["p_mcnemar"] for k, _ in PTQ_MODELS), 2),
        "PtqCpotPplMin": pct(min(pr(k, "cpot", "float") for k, _ in PTQ_MODELS)) + "\\%",
        "PtqCpotPplMax": pct(max(pr(k, "cpot", "float") for k, _ in PTQ_MODELS)) + "\\%",
        "PtqLaneDropMin": br(min(A(k, "float") - A(k, "lane32ch_dfold_cpot") for k, _ in PTQ_MODELS), 1),
        "PtqLaneDropMax": br(max(A(k, "float") - A(k, "lane32ch_dfold_cpot") for k, _ in PTQ_MODELS), 1),
        "PtqLaneDropBig": br(A("1.3b", "float") - A("1.3b", "lane32ch_dfold_cpot"), 1),
        "PtqLanePplBig": pct(pr("1.3b", "lane32ch_dfold_cpot", "float")) + "\\%",
        "PtqLanePBig": br(big["lane"]["p_mcnemar"], 2),
        "PtqLqMax": br(max(abs(A(k, "lane32ch_dfold_cpot") - A(k, "lane32ch_dfold_q15")) for k, _ in PTQ_MODELS), 1),
        "PtqLqPplMax": pct(max(pr(k, "lane32ch_dfold_cpot", "lane32ch_dfold_q15") for k, _ in PTQ_MODELS)) + "\\%",
        "PtqLqPMin": br(lq[0], 3), "PtqLqHolm": br(holm, 2),
        "PtqDpotDrop": br(100 * max(R[k]["cpot"]["lambada_acc"] - R[k]["cpot_dpot"]["lambada_acc"] for k, _ in PTQ_MODELS), 0),
        "PtqSat": thousands(sat),
        "PtqWindows": str(len(R["130m"]["float"]["wikitext2_window_nll"])),
        "PtqLambadaN": thousands(len(R["130m"]["float"]["lambada_correct"])),
    }

    # on-board test (board_bench.py): DE0-CV, Cyclone V E 5CEBA4F23C7
    from scipy.stats import ttest_ind
    b = load("board_de0cv.json")
    runs = b["runs"] + b.get("repeats", []) + b.get("repeats_extra", [])
    ok = [r["pll_mhz"] for r in runs if r["pass"]]
    bad = [r["pll_mhz"] for r in runs if not r["pass"]]
    sta = {v: np.array([x["sta_fmax_mhz_slow85"] for x in b["builds"] if x["variant"] == v and x["pll_mhz"] > 50])
           for v in ("cpot", "mult")}          # 50 MHz builds stop optimising once the target is met
    t = ttest_ind(sta["cpot"], sta["mult"], equal_var=False)
    e = f"{t.pvalue:.0e}".split("e")
    bd = {v: next(x for x in b["builds"] if x["variant"] == v) for v in ("cpot", "mult")}
    tpc = max(r["tokens_per_cycle"] for r in runs if r["pass"])
    m.update({
        "BoardTokens": f"$1{{,}}02\\times10^{{8}}$" if runs[0]["expected_tokens"] == 102400000 else thousands(runs[0]["expected_tokens"]),
        "BoardRuns": str(sum(r["pass"] for r in runs)), "BoardPassMhz": str(max(ok)), "BoardFailMhz": str(min(bad)),
        "BoardTokPerCycle": br(tpc, 3), "BoardMtok": br(max(ok) * tpc, 0),
        "BoardBuilds": str(len(sta["cpot"])),
        "BoardStaCpot": f"{br(sta['cpot'].mean(), 1)} $\\pm$ {br(sta['cpot'].std(ddof=1), 1)}",
        "BoardStaMult": f"{br(sta['mult'].mean(), 1)} $\\pm$ {br(sta['mult'].std(ddof=1), 1)}",
        "BoardStaGain": br(100 * (sta["cpot"].mean() / sta["mult"].mean() - 1), 0) + "\\%",
        "BoardStaP": f"${e[0]}\\cdot10^{{{int(e[1])}}}$",
        "BoardDspCpot": str(bd["cpot"]["dsp_blocks"]), "BoardDspMult": str(bd["mult"]["dsp_blocks"]),
        "BoardDspTotal": str(bd["cpot"]["dsp_total"]),
        "BoardAlmCpot": thousands(bd["cpot"]["alms"]), "BoardAlmMult": thousands(bd["mult"]["alms"]),
    })
    write("macros_ptq.tex", "".join(f"\\newcommand{{\\{k}}}{{{val}}}\n" for k, val in m.items()))


if __name__ == "__main__":
    ptq_assets()
    tot, mis = verification_table()
    abar_table()
    long_range_figure()
    qby, aby = quartus_table(), asic_table()
    number_macros(tot, mis, qby, aby)
    if aby:
        summary_table(qby, aby)
    if any(load(f"ablation_{t}.json") for t in TASK_ORDER):
        ablation_table()
    else:   # placeholders so the paper still compiles; visibly marked as missing
        print("  (no ablation results yet -> placeholders)")
        keys = ["NParams"] + [f"{a}{TAG[t]}" for a in ("Seeds", "Epochs", "Train", "Test") for t in TASK_ORDER]
        write("macros_ablation.tex", "".join(f"\\newcommand{{\\{k}}}{{\\textbf{{??}}}}\n" for k in keys)
              + "\\providecommand{\\acc}[2]{\\textbf{??}}\\providecommand{\\solved}[2]{\\textbf{??}}\n")
        write("tab_ablation.tex", "\\begin{tabular}{c}\\toprule\n\\textbf{resultados pendentes} \\\\\n\\bottomrule\n\\end{tabular}\n")
