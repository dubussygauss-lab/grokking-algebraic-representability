#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
GPU-saturating, VECTORISED encoding ablation for
  "Algebraic Representability as the Limiting Regime of Grokking".

Real training only. No analytic solution is ever injected: every embedding /
weight is randomly initialised and moved solely by AdamW gradient descent.
This is the DYNAMICS layer -- it measures whether GD actually finds the
zero-loss solution that the rank barrier guarantees exists.

Speed idea
----------
The per-run problem (H~128, p^2~9409) is far too small to occupy an A100 on its
own; the bottleneck is kernel-launch overhead across 585 tiny serial runs. So we
stack, for a FIXED activation degree k, ALL (task, seed) replicas into one
batched network with a leading replica dimension R and train them simultaneously
with per-replica losses. One batched loop per k => 5 GPU-bound loops total.

Replica r has its own embeddings e1_r,e2_r, weights W_r,v_r, target f_r, and its
own train/test split. Losses are independent across replicas (parameters carry a
leading R axis, no cross-replica coupling), so summing them and calling one
backward() gives each replica exactly the gradient it would get alone.

Run
---
  python grokking_encoding_ablation_gpu.py --mode learned_random  --steps 40000 --out results/
  python grokking_encoding_ablation_gpu.py --mode learned_rootinit --steps 20000 --out results/
  python grokking_encoding_ablation_gpu.py --mode fixed            --steps 5000  --out results/
  # cap replicas per forward if VRAM-limited (default: all task*seed at once):
  python grokking_encoding_ablation_gpu.py --mode learned_random --replica_chunk 60
"""

import argparse, json, math, os, time
import numpy as np
import torch

# --------------------------------------------------------------------------- #
#  Tasks (self-contained copy)
# --------------------------------------------------------------------------- #
def linear_tasks(max_sum=7):
    out = []
    for s in range(1, max_sum + 1):
        for m in range(0, s + 1):
            out.append((f"{m}a+{s-m}b", m, s - m))
    return out

NONLINEAR = ["ab", "a2+b", "a+b2", "a2+b2"]

def task_values(name, p, m=None, n=None):
    a = np.arange(p)[:, None]; b = np.arange(p)[None, :]
    if   name == "ab":    f = a * b
    elif name == "a2+b":  f = a * a + b
    elif name == "a+b2":  f = a + b * b
    elif name == "a2+b2": f = a * a + b * b
    else:                 f = m * a + n * b
    return (f % p).astype(np.int64)

def all_tasks(max_sum):
    return [(nm, m, n) for (nm, m, n) in linear_tasks(max_sum)] + \
           [(nm, None, None) for nm in NONLINEAR]

# --------------------------------------------------------------------------- #
#  Theory: SVD rank barrier (instant, no training)
# --------------------------------------------------------------------------- #
def theory_report(p, ks, max_sum):
    print("SVD rank barrier (predict representable == rank(T) <= k+1):\n")
    for k in ks:
        print(f"k={k}:")
        for (nm, m, n) in all_tasks(max_sum):
            f = task_values(nm, p, m, n)
            T = np.exp(2j * np.pi * f / p)
            s = np.linalg.svd(T, compute_uv=False)
            rk = int((s > 1e-9 * s[0]).sum())
            d2 = float((s[k + 1:] ** 2).sum() / (s ** 2).sum())
            tag = "REP " if rk <= k + 1 else "fail"
            print(f"    {nm:8s} rank={rk:3d} {tag} delta^2={d2:.4f}")
        print()

# --------------------------------------------------------------------------- #
#  Vectorised batched network + trainer for one fixed k
# --------------------------------------------------------------------------- #
def build_replicas(tasks, seeds):
    """Return list of (task_name, m, n, seed) — one entry per replica."""
    reps = []
    for (nm, m, n) in tasks:
        for s in range(seeds):
            reps.append((nm, m, n, s))
    return reps

def init_batched_params(reps, p, k, H, mode, device):
    """
    Build leading-R parameter tensors. Every value is random (or the roots-of-
    unity buffer for fixed/rootinit); NOTHING is set to an analytic solution.
    """
    R = len(reps)
    w = np.exp(2j * np.pi / p)
    roots = torch.tensor([w ** a for a in range(p)], dtype=torch.cfloat)

    W = torch.empty(R, 2, H, dtype=torch.cfloat)
    v = torch.empty(R, H, dtype=torch.cfloat)
    e1 = torch.empty(R, p, dtype=torch.cfloat)
    e2 = torch.empty(R, p, dtype=torch.cfloat)

    for r, (nm, m, n, seed) in enumerate(reps):
        g = torch.Generator().manual_seed(seed)          # reproducible per seed
        def cg(shape, std):
            return torch.complex(torch.randn(shape, generator=g) * std / math.sqrt(2),
                                 torch.randn(shape, generator=g) * std / math.sqrt(2))
        W[r] = cg((2, H), 1.0)
        v[r] = cg((H,), 1.0)                              # ~O(1)
        if mode == "fixed" or mode == "learned_rootinit":
            e1[r] = roots.clone(); e2[r] = roots.clone()
        elif mode == "learned_random":
            th1 = torch.rand(p, generator=g) * 2 * math.pi
            th2 = torch.rand(p, generator=g) * 2 * math.pi
            e1[r] = torch.polar(torch.ones(p), th1).to(torch.cfloat)
            e2[r] = torch.polar(torch.ones(p), th2).to(torch.cfloat)
        else:
            raise ValueError(mode)

    W = torch.nn.Parameter(W.to(device)); v = torch.nn.Parameter(v.to(device))
    params = [W, v]
    if mode == "fixed":
        e1 = e1.to(device); e2 = e2.to(device)           # buffers, no grad
    else:
        e1 = torch.nn.Parameter(e1.to(device)); e2 = torch.nn.Parameter(e2.to(device))
        params += [e1, e2]
    return W, v, e1, e2, params

def make_data(reps, p, train_frac, device):
    """Per-replica targets, splits, masks. Same split rule as the scalar script."""
    R = len(reps)
    P2 = p * p
    A, B = torch.meshgrid(torch.arange(p), torch.arange(p), indexing="ij")
    a_all = A.reshape(-1).to(device)                      # (P2,)
    b_all = B.reshape(-1).to(device)
    N = int(round(train_frac * P2)); M = P2 - N

    f_flat = torch.empty(R, P2, dtype=torch.long, device=device)
    target = torch.empty(R, P2, dtype=torch.cfloat, device=device)
    train_idx = torch.empty(R, N, dtype=torch.long, device=device)
    test_idx = torch.empty(R, M, dtype=torch.long, device=device)
    for r, (nm, m, n, seed) in enumerate(reps):
        f = torch.tensor(task_values(nm, p, m, n).reshape(-1), device=device)
        f_flat[r] = f
        target[r] = torch.exp(2j * math.pi * f / p).to(torch.cfloat)
        perm = torch.randperm(P2, generator=torch.Generator().manual_seed(1000 + seed))
        train_idx[r] = perm[:N].to(device)
        test_idx[r] = perm[N:].to(device)

    train_mask = torch.zeros(R, P2, dtype=torch.bool, device=device)
    train_mask.scatter_(1, train_idx, True)
    test_mask = ~train_mask
    return (a_all, b_all, f_flat, target, train_idx, test_idx,
            train_mask, test_mask, N, M)

def batched_forward(e1, e2, W, v, a_idx, b_idx, k):
    """
    e1,e2: (R,p) ; W:(R,2,H) ; v:(R,H) ; a_idx,b_idx: (R,L) -> y:(R,L).
    y_r(a,b) = sum_j v_rj ( W_r0j e1_r(a) + W_r1j e2_r(b) )^k
    """
    x1 = torch.gather(e1, 1, a_idx)                       # (R,L)
    x2 = torch.gather(e2, 1, b_idx)                       # (R,L)
    z = x1.unsqueeze(-1) * W[:, 0].unsqueeze(1) + \
        x2.unsqueeze(-1) * W[:, 1].unsqueeze(1)           # (R,L,H)
    y = (z ** k * v.unsqueeze(1)).sum(-1)                 # (R,L)
    return y

@torch.no_grad()
def batched_accuracy(e1, e2, W, v, a_all, b_all, f_flat,
                     train_mask, test_mask, k, p, eval_chunk):
    """Full-grid accuracy per replica, chunked over pairs to bound VRAM."""
    R, P2 = f_flat.shape
    correct = torch.empty(R, P2, dtype=torch.bool, device=f_flat.device)
    for s in range(0, P2, eval_chunk):
        e = min(s + eval_chunk, P2)
        aa = a_all[s:e].unsqueeze(0).expand(R, -1)        # (R,chunk)
        bb = b_all[s:e].unsqueeze(0).expand(R, -1)
        y = batched_forward(e1, e2, W, v, aa, bb, k)      # (R,chunk)
        pred = (torch.round(torch.angle(y) * p / (2 * math.pi)).long()) % p
        correct[:, s:e] = (pred == f_flat[:, s:e])
    cf = correct.float()
    tr = (cf * train_mask).sum(1) / train_mask.sum(1)
    te = (cf * test_mask).sum(1) / test_mask.sum(1)
    return tr, te                                         # (R,), (R,)

def train_k(reps, p, k, H, mode, train_frac, steps, lr, wd, clip,
            acc_thr, device, log_every, eval_chunk):
    """Train all replicas for one k. Returns per-replica result dicts."""
    R = len(reps)
    W, v, e1, e2, params = init_batched_params(reps, p, k, H, mode, device)
    (a_all, b_all, f_flat, target, train_idx, test_idx,
     train_mask, test_mask, N, M) = make_data(reps, p, train_frac, device)

    train_a = a_all[train_idx]                            # (R,N)
    train_b = b_all[train_idx]
    train_tgt = torch.gather(target, 1, train_idx)        # (R,N)

    opt = torch.optim.AdamW(params, lr=lr, weight_decay=wd)

    first_train = [None] * R; first_test = [None] * R
    best_train = torch.zeros(R, device=device); best_test = torch.zeros(R, device=device)
    last = (0.0, None, None)

    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        y = batched_forward(e1, e2, W, v, train_a, train_b, k)   # (R,N)
        per = (y - train_tgt).abs().pow(2).mean(1)               # (R,)
        loss = per.sum()                                         # independent replicas
        loss.backward()
        if clip is not None:
            torch.nn.utils.clip_grad_norm_(params, clip)
        opt.step()

        if step % log_every == 0 or step == steps - 1:
            tr, te = batched_accuracy(e1, e2, W, v, a_all, b_all, f_flat,
                                      train_mask, test_mask, k, p, eval_chunk)
            best_train = torch.maximum(best_train, tr)
            best_test = torch.maximum(best_test, te)
            for r in range(R):
                if first_train[r] is None and tr[r].item() > acc_thr:
                    first_train[r] = step
                if first_test[r] is None and te[r].item() > acc_thr:
                    first_test[r] = step
            last = (per.mean().item(), tr, te)
            n_inst = int(((tr > acc_thr) & (te > acc_thr)).sum().item())
            n_mem = int(((tr > acc_thr) & (te <= acc_thr)).sum().item())
            print(f"  k={k} mode={mode:16s} step {step:6d}  "
                  f"loss {per.mean().item():.4f}  "
                  f"solved(tr&te>99%) {n_inst:3d}/{R}  mem {n_mem:3d}  "
                  f"[{time.strftime('%H:%M:%S')}]", flush=True)

    _, tr, te = last
    rows = []
    for r, (nm, m, n, seed) in enumerate(reps):
        ft, fe = first_train[r], first_test[r]
        if ft is None:
            verdict = "FAIL"
        elif fe is not None and (fe - ft) < 200:
            verdict = "INST"
        elif fe is not None and (fe - ft) > 500:
            verdict = "GROK"
        elif fe is not None:
            verdict = "GROK?"
        else:
            verdict = "MEM"
        rows.append({
            "task": nm, "k": k, "seed": seed, "mode": mode, "verdict": verdict,
            "first_train": ft, "first_test": fe,
            "gap": (None if ft is None or fe is None else fe - ft),
            "final_train_acc": float(tr[r].item()), "final_test_acc": float(te[r].item()),
            "best_train_acc": float(best_train[r].item()),
            "best_test_acc": float(best_test[r].item()),
        })
    return rows

# --------------------------------------------------------------------------- #
def phase_table(rows, ks, max_sum):
    from collections import Counter
    tasks = [nm for (nm, _, _) in all_tasks(max_sum)]
    print("\nPhase diagram (majority verdict over seeds):")
    for k in ks:
        cells = []
        for t in tasks:
            vs = [r["verdict"] for r in rows if r["k"] == k and r["task"] == t]
            cells.append(f"{(Counter(vs).most_common(1)[0][0] if vs else '-'):>6s}")
        print(f"  k={k} | " + " ".join(cells))

def make_phase_figure(all_rows, ks, max_sum, out):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from collections import Counter
    tasks = [nm for (nm, _, _) in all_tasks(max_sum)]
    cmap = {"INST": 0, "GROK": 1, "GROK?": 1, "MEM": 2, "FAIL": 3}
    colors = ["#2b7bba", "#33a02c", "#ff7f00", "#c9302c"]
    modes = list(all_rows.keys())
    fig, axes = plt.subplots(len(modes), 1, figsize=(14, 3.2 * len(modes)), squeeze=False)
    for mi, md in enumerate(modes):
        grid = np.full((len(ks), len(tasks)), 3)
        for ki, k in enumerate(ks):
            for ti, t in enumerate(tasks):
                vs = [r["verdict"] for r in all_rows[md] if r["k"] == k and r["task"] == t]
                if vs:
                    grid[ki, ti] = cmap[Counter(vs).most_common(1)[0][0]]
        ax = axes[mi][0]
        ax.imshow(grid, aspect="auto",
                  cmap=matplotlib.colors.ListedColormap(colors), vmin=0, vmax=3)
        ax.set_yticks(range(len(ks))); ax.set_yticklabels([f"k={k}" for k in ks])
        ax.set_xticks(range(len(tasks)))
        ax.set_xticklabels(tasks, rotation=90, fontsize=6)
        ax.set_title(f"{md}  (blue=INST green=GROK orange=MEM red=FAIL)")
    fig.tight_layout()
    path = os.path.join(out, "phase_diagram.png"); fig.savefig(path, dpi=150)
    print("wrote", path)

# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="learned_random",
                    choices=["theory", "fixed", "learned_random",
                             "learned_rootinit", "all"])
    ap.add_argument("--p", type=int, default=97)
    ap.add_argument("--ks", type=int, nargs="+", default=[2, 3, 4, 5, 6])
    ap.add_argument("--H", type=int, default=128)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--max_sum", type=int, default=7)
    ap.add_argument("--train_frac", type=float, default=0.4)
    ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--clip", type=float, default=1.0)          # <=0 disables
    ap.add_argument("--acc_thr", type=float, default=0.99)
    ap.add_argument("--log_every", type=int, default=100)
    ap.add_argument("--eval_chunk", type=int, default=9409)     # pairs per eval chunk
    ap.add_argument("--replica_chunk", type=int, default=0,     # 0 == all task*seed at once
                    help="max replicas per batched forward (VRAM cap)")
    ap.add_argument("--tasks", nargs="+", default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--tf32", action="store_true", help="enable TF32 matmul (faster)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    clip = None if (args.clip is not None and args.clip <= 0) else args.clip
    if args.tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    print(f"device={args.device} p={args.p} ks={args.ks} H={args.H} seeds={args.seeds} "
          f"steps={args.steps} mode={args.mode}\n")

    if args.mode in ("theory", "all"):
        theory_report(args.p, args.ks, args.max_sum)

    modes = (["fixed", "learned_random", "learned_rootinit"] if args.mode == "all"
             else ([] if args.mode == "theory" else [args.mode]))

    tasks = all_tasks(args.max_sum)
    if args.tasks is not None:
        tasks = [t for t in tasks if t[0] in args.tasks]

    all_rows = {}
    for md in modes:
        t0 = time.time()
        rows = []
        for k in args.ks:
            reps = build_replicas(tasks, args.seeds)
            chunk = args.replica_chunk or len(reps)
            for s in range(0, len(reps), chunk):
                sub = reps[s:s + chunk]
                rows += train_k(sub, args.p, k, args.H, md, args.train_frac,
                                args.steps, args.lr, args.wd, clip, args.acc_thr,
                                args.device, args.log_every, args.eval_chunk)
                if args.device == "cuda":
                    torch.cuda.empty_cache()
        print(f"[{md}] {len(rows)} runs in {time.time()-t0:.1f}s")
        phase_table(rows, args.ks, args.max_sum)
        all_rows[md] = rows
        if args.out:
            os.makedirs(args.out, exist_ok=True)
            json.dump(rows, open(os.path.join(args.out, f"{md}.json"), "w"), indent=2)

    if args.out and all_rows:
        try:
            make_phase_figure(all_rows, args.ks, args.max_sum, args.out)
        except Exception as e:
            print("plot skipped:", e)

if __name__ == "__main__":
    main()
