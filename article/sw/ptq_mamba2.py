"""
Post-training quantisation of the public Mamba-2 checkpoints (state-spaces/mamba2-130m ... -1.3b)
with the number formats of the scan unit. No retraining: only the scan changes, the projections,
convolution and norms stay in fp32.

Variants (all of the scan only):
  float      exact exp(dt*A)
  q15        decay rounded to Q1.15 (multiplier baseline)
  pot        decay rounded to 2^-k
  cpot       decay rounded to {2^-k, 1-2^-k}
  lane16_cpot  full lane, bit-exact integer scan: int8 x/B/C (static PoT scales), Delta=2^-j,
               CPoT decay, 16-bit state, no guard bits (legacy design)
  lane32_cpot  same, 32-bit state, G=10, rounding (proposed)
  lane32_q15   same, Q1.15 multiplier decay (hardware baseline)

Metrics: WikiText-2 test perplexity (non-overlapping 2048-token windows) and LAMBADA (OpenAI)
last-word accuracy (greedy, all target tokens must match), per-window NLL and per-example
correctness are saved for paired tests.

  python3 ptq_mamba2.py prep                   # tokenise (needs `tokenizers` + `pandas`)
  python3 ptq_mamba2.py run [--models ..] [--variants ..] [--batch 8]
Results: results/ptq_mamba2.json (resumes, skips finished model/variant pairs).
"""

from __future__ import annotations
import argparse
import json
import math
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from models.mamba2_ssd_qat import BitMamba2Block, StaticPoTQuant, quant_abar, quant_delta_pot  # noqa: E402
from models.golden_model_bitexact import ScanCfg, LEGACY_16, PROPOSED_32, MULT_Q15  # noqa: E402

DATA = os.path.join(HERE, "data", "ptq")
OUT = os.path.join(HERE, "results", "ptq_mamba2.json")
MODELS = ["130m", "370m", "780m", "1.3b"]
SEQ = 2048
# abar: decay format | dpot: Delta=2^-j | int8: static PoT scales for x/B/C ("tensor", or "channel" for x)
# | int: bit-exact integer scan with that ScanCfg (else float chunked scan with fake-quant inputs)
V = {"float": dict(abar="exact"), "q15": dict(abar="fixed16"), "pot": dict(abar="pot"), "cpot": dict(abar="cpot"),
     "cpot_dpot": dict(abar="cpot", dpot=True), "cpot_int8": dict(abar="cpot", int8="tensor"),
     "cpot_int8ch": dict(abar="cpot", int8="channel"), "cpot_dpot_int8ch": dict(abar="cpot", dpot=True, int8="channel"),
     "lane16_cpot": dict(abar="cpot", dpot=True, int8="tensor", int=LEGACY_16),
     "lane32_cpot": dict(abar="cpot", dpot=True, int8="tensor", int=PROPOSED_32),
     "lane32_q15": dict(abar="fixed16", dpot=True, int8="tensor", int=MULT_Q15),
     "lane32ch_cpot": dict(abar="cpot", dpot=True, int8="channel", int=PROPOSED_32),
     "lane32ch_q15": dict(abar="fixed16", dpot=True, int8="channel", int=MULT_Q15),
     # dfold: decay from the exact Delta (encoded outside the lane), mantissa Delta/2^-j folded into x
     # before int8, so the lane still shifts by j and is unchanged
     "cpot_dfold_int8ch": dict(abar="cpot", dfold=True, int8="channel"),
     "lane32ch_dfold_cpot": dict(abar="cpot", dfold=True, int8="channel", int=PROPOSED_32),
     "lane32ch_dfold_q15": dict(abar="fixed16", dfold=True, int8="channel", int=MULT_Q15)}
VARIANTS = list(V)


# ------------------------------------------------------------------------------ data
def prep():
    import pandas as pd
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(os.path.join(DATA, "tok", "tokenizer.json"))
    enc = lambda s: tok.encode(s).ids
    for split in ("test", "train"):
        df = pd.read_parquet(os.path.join(DATA, "wikitext-2-raw-v1", f"{split}-00000-of-00001.parquet"))
        ids = np.array(enc("\n\n".join(df["text"])), dtype=np.int32)
        np.save(os.path.join(DATA, f"wikitext2_{split}.npy"), ids)
        print(f"wikitext2 {split}: {len(ids):,} tokens")
    ctx, tgt = [], []
    for line in open(os.path.join(DATA, "data", "lambada_test_en.jsonl")):
        text = json.loads(line)["text"]
        c, w = text.rsplit(" ", 1)
        ctx.append(enc(c))
        tgt.append(enc(" " + w))
    np.savez(os.path.join(DATA, "lambada.npz"),
             ctx=np.concatenate(ctx).astype(np.int32), ctx_len=np.array([len(c) for c in ctx]),
             tgt=np.concatenate(tgt).astype(np.int32), tgt_len=np.array([len(t) for t in tgt]))
    print(f"lambada: {len(ctx)} examples")


# ------------------------------------------------------------------------------ model
class Mamba2LM:
    """Plain PyTorch forward of a mamba_ssm MambaLMHeadModel (Mamba-2 mixer, ngroups=1)."""

    def __init__(self, path, dev):
        cfg = json.load(open(os.path.join(path, "config.json")))
        sd = torch.load(os.path.join(path, "pytorch_model.bin"), map_location="cpu", weights_only=True)
        self.p = {k: v.to(dev, torch.float32) for k, v in sd.items()}
        self.L = cfg["n_layer"]
        d = cfg["d_model"]
        ssm = cfg.get("ssm_cfg", {})
        self.N, self.P = ssm.get("d_state", 128), ssm.get("headdim", 64)
        assert ssm.get("ngroups", 1) == 1
        self.Di = 2 * d
        self.H = self.Di // self.P
        self.variant, self.calib = "float", None
        self.quant = [SimpleNamespace(qx=StaticPoTQuant().to(dev).eval(), qxc=StaticPoTQuant().to(dev).eval(),
                                      qxf=StaticPoTQuant().to(dev).eval(),
                                      qb=StaticPoTQuant().to(dev).eval(), qc=StaticPoTQuant().to(dev).eval())
                      for _ in range(self.L)]          # eval(): the scales stay fixed after calibration
        for q in self.quant:
            q.qxc.running_max = torch.zeros(self.H, self.P, device=dev)   # one static scale per channel
            q.qxf.running_max = torch.zeros(self.H, self.P, device=dev)
        self.sat = 0

    def _scan(self, i, x, Bm, Cm, dt, A):
        v = self.variant
        B_, L_ = x.shape[:2]
        Bh = Bm[:, :, None].expand(B_, L_, self.H, self.N)
        Ch = Cm[:, :, None].expand(B_, L_, self.H, self.N)
        if self.calib is not None:               # record |x|,|B|,|C| max for the static scales
            q = self.quant[i]
            for qq, t in zip((q.qx, q.qb, q.qc), (x, Bm, Cm)):
                qq.running_max.copy_(torch.maximum(qq.running_max, t.abs().amax()))
            q.qxc.running_max.copy_(torch.maximum(q.qxc.running_max, x.abs().amax(dim=(0, 1))))
            xf = x * (dt / quant_delta_pot(dt.clamp(max=1.0)))[..., None]
            q.qxf.running_max.copy_(torch.maximum(q.qxf.running_max, xf.abs().amax(dim=(0, 1))))
        if getattr(self, "capture", None) is not None:   # lane codes of this layer, for the board bench
            q = self.quant[i]
            dq = quant_delta_pot(dt.clamp(max=1.0))
            self.capture[i] = dict(x=(x / q.qx.scale()).round().clamp(-127, 127), b=(Bm / q.qb.scale()).round().clamp(-127, 127),
                                   c=(Cm / q.qc.scale()).round().clamp(-127, 127), j=(-torch.log2(dq)).round(),
                                   abar=torch.exp(dq * A))
        c, q = V[v], self.quant[i]
        qx = q.qxf if c.get("dfold") else q.qxc if c.get("int8") == "channel" else q.qx
        x_skip = x
        if c.get("dfold"):
            abar = quant_abar(torch.exp(dt * A), c["abar"])
            dq = quant_delta_pot(dt.clamp(max=1.0))
            x, dt = x * (dt / dq)[..., None], dq
        if c.get("int8"):
            x, Bh, Ch = qx(x), q.qb(Bh), q.qc(Ch)
        if c.get("dpot"):
            dt = quant_delta_pot(dt.clamp(max=1.0))
        if not c.get("dfold"):
            abar = quant_abar(torch.exp(dt * A), c["abar"])
            x_skip = x
        if "int" not in c:
            shim = SimpleNamespace(cfg=SimpleNamespace(chunk=256))
            return BitMamba2Block._scan_float(shim, x, Bh, Ch, dt, abar), x_skip
        shim = SimpleNamespace(cfg=SimpleNamespace(abar_mode=c["abar"]), int_emul=c["int"], qx=qx, qb=q.qb, qc=q.qc)
        y = BitMamba2Block._scan_int(shim, x, Bh, Ch, dt, abar)
        self.sat += shim.last_sat_events
        return y, x_skip

    def _mixer(self, i, u):
        g = lambda n: self.p[f"backbone.layers.{i}.mixer.{n}"]
        B_, L_, _ = u.shape
        Di, N, H, P = self.Di, self.N, self.H, self.P
        z, xBC, dt = torch.split(u @ g("in_proj.weight").T, [Di, Di + 2 * N, H], dim=-1)
        w = g("conv1d.weight")
        xBC = F.silu(F.conv1d(xBC.transpose(1, 2), w, g("conv1d.bias"), padding=w.shape[-1] - 1,
                              groups=w.shape[0])[..., :L_].transpose(1, 2))
        x, Bm, Cm = torch.split(xBC, [Di, N, N], dim=-1)
        dt = F.softplus(dt + g("dt_bias"))
        A = -torch.exp(g("A_log"))
        y, xq = self._scan(i, x.reshape(B_, L_, H, P), Bm, Cm, dt, A)
        y = (y + g("D")[:, None] * xq).reshape(B_, L_, Di) * F.silu(z)
        y = F.rms_norm(y, (Di,), g("norm.weight"), 1e-5)
        return y @ g("out_proj.weight").T

    @torch.no_grad()
    def hidden(self, ids):
        h = self.p["backbone.embedding.weight"][ids]
        for i in range(self.L):
            n = self.p[f"backbone.layers.{i}.norm.weight"]
            h = h + self._mixer(i, F.rms_norm(h, (h.shape[-1],), n, 1e-5))
        return F.rms_norm(h, (h.shape[-1],), self.p["backbone.norm_f.weight"], 1e-5)

    def logits(self, h):
        return h @ self.p.get("lm_head.weight", self.p["backbone.embedding.weight"]).T


# ------------------------------------------------------------------------------ eval
def wikitext_nll(m, ids, batch, dev):
    win = torch.from_numpy(ids[: len(ids) // SEQ * SEQ].astype(np.int64)).view(-1, SEQ)
    out = []
    for s in range(0, len(win), batch):
        x = win[s:s + batch].to(dev)
        h = m.hidden(x)
        for b in range(len(x)):                 # one sequence at a time keeps logits at ~0.4 GB
            out.append(F.cross_entropy(m.logits(h[b, :-1]), x[b, 1:]).item())
    return out


def lambada_correct(m, lam, batch, dev):
    cl, tl = lam["ctx_len"], lam["tgt_len"]
    co, to = np.concatenate([[0], np.cumsum(cl)]), np.concatenate([[0], np.cumsum(tl)])
    seqs = [np.concatenate([lam["ctx"][co[i]:co[i + 1]], lam["tgt"][to[i]:to[i + 1]]]) for i in range(len(cl))]
    order = np.argsort([len(s) for s in seqs])
    ok = np.zeros(len(seqs), dtype=np.int64)
    for s in range(0, len(order), batch):
        idx = order[s:s + batch]
        Lmax = max(len(seqs[i]) for i in idx)
        x = torch.zeros(len(idx), Lmax, dtype=torch.long)   # right padding: causal model ignores it
        for r, i in enumerate(idx):
            x[r, :len(seqs[i])] = torch.from_numpy(seqs[i].astype(np.int64))
        h = m.hidden(x.to(dev))
        for r, i in enumerate(idx):
            a, n = cl[i], tl[i]
            pred = m.logits(h[r, a - 1:a + n - 1]).argmax(-1).cpu().numpy()
            ok[i] = int(np.array_equal(pred, seqs[i][a:a + n]))
    return ok.tolist()


def run(args):
    dev = "cuda"
    out = args.out or OUT
    res = json.load(open(out)) if os.path.exists(out) else {}
    test = np.load(os.path.join(DATA, "wikitext2_test.npy"))
    train = np.load(os.path.join(DATA, "wikitext2_train.npy"))
    lam = dict(np.load(os.path.join(DATA, "lambada.npz")))
    for name in args.models:
        todo = [v for v in args.variants if v not in res.get(name, {})]
        if not todo:
            continue
        m = Mamba2LM(os.path.join(DATA, f"mamba2-{name}"), dev)
        if any(V[v].get("int8") for v in todo):     # static scales from 8 windows of WikiText-2 train
            m.calib = True
            m.hidden(torch.from_numpy(train[: 8 * SEQ].astype(np.int64)).view(8, SEQ).to(dev))
            m.calib = None
        for v in todo:
            m.variant, m.sat = v, 0
            t0 = time.time()
            nll = wikitext_nll(m, test, args.batch, dev)
            sat_wt = m.sat
            ok = lambada_correct(m, lam, args.lambada_batch, dev)
            r = {"wikitext2_ppl": math.exp(float(np.mean(nll))), "lambada_acc": float(np.mean(ok)),
                 "sat_events": sat_wt + m.sat, "seconds": time.time() - t0,
                 "wikitext2_window_nll": nll, "lambada_correct": ok}
            res.setdefault(name, {})[v] = r
            json.dump(res, open(out, "w"))
            print(f"{name:5s} {v:12s} ppl {r['wikitext2_ppl']:8.3f}  lambada {100 * r['lambada_acc']:5.1f}%"
                  f"  sat {r['sat_events']:>10,}  {r['seconds']:7.0f}s", flush=True)
        del m
        torch.cuda.empty_cache()


def vectors(args, T=1024, N=16):
    """Real lane stimulus for the board bench: one channel of the Mamba-2 head with the longest
    memory (largest mean CPoT k on the 1-2^-k branch), its 16 states with the largest mean |B|,
    on the first T tokens of WikiText-2 test. Writes results/real_vectors_<model>.npz."""
    from models.golden_model_bitexact import encode_cpot
    name = args.models[-1]
    m = Mamba2LM(os.path.join(DATA, f"mamba2-{name}"), "cuda")
    train = np.load(os.path.join(DATA, "wikitext2_train.npy"))
    m.calib = True
    m.hidden(torch.from_numpy(train[: 8 * SEQ].astype(np.int64)).view(8, SEQ).cuda())
    m.calib, m.capture = None, {}
    m.hidden(torch.from_numpy(np.load(os.path.join(DATA, "wikitext2_test.npy"))[:T].astype(np.int64))[None].cuda())
    best = None
    for i, cap in m.capture.items():
        mm, kk = encode_cpot(cap["abar"][0].double().cpu().numpy())         # (T, H)
        score = np.where(mm == 1, kk, 0).mean(0)
        h = int(score.argmax())
        if best is None or score[h] > best[0]:
            best = (float(score[h]), i, h)
    _, i, h = best
    cap = m.capture[i]
    x = cap["x"][0, :, h].cpu().numpy()                                     # (T, P)
    p = int(np.abs(x).mean(0).argmax())
    b, c = cap["b"][0].cpu().numpy(), cap["c"][0].cpu().numpy()             # (T, 128), shared by heads
    n = np.sort(np.argsort(-np.abs(b).mean(0))[:N])
    abar = cap["abar"][0, :, h].double().cpu().numpy()
    out = os.path.join(HERE, "results", f"real_vectors_{name}.npz")
    np.savez(out, x=x[:, p].astype(np.int64), b=b[:, n].astype(np.int64), c=c[:, n].astype(np.int64),
             j=cap["j"][0, :, h].cpu().numpy().astype(np.int64), abar=abar,
             layer=i, head=h, channel=p, states=n, mean_k=best[0])
    print(f"{name}: layer {i} head {h} channel {p} states {n.tolist()} mean k {best[0]:.2f} -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prep", "run", "vectors"])
    ap.add_argument("--models", nargs="+", default=MODELS)
    ap.add_argument("--variants", nargs="+", default=VARIANTS, choices=VARIANTS)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lambada-batch", type=int, default=64)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    {"prep": prep, "run": run, "vectors": vectors}[a.cmd](*([] if a.cmd == "prep" else [a]))
