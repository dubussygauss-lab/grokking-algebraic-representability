"""
ALL-IN-ONE OPTIMIZED EXPERIMENT (Colab A100)
=============================================

Combines three experiments in one script, optimized for speed:

  EXP 1: Algebraic confirmation (holomorphic monomial NN, sigma(z)=z^k)
         - tests whether representability prediction (m+n=k) matches reality
         - BATCHED over seeds (3 seeds run as one batched forward pass)
         - EARLY STOP for FAIL cells (no need to run 4000 steps if stuck at 1%)
         - shorter N_STEPS (1500 enough to classify)

  EXP 1b: MISS follow-up
         - any cell predicted INST but observed FAIL gets re-run with
           LONGER training (8000 steps) + gradient clipping
         - distinguishes "optimization difficulty" from "true non-representability"

  EXP 2: ReLU baseline
         - same tasks, standard ReLU NN, to show CONTINUOUS grokking spectrum
           (contrast with holomorphic binary behavior)

Expected total runtime on A100: ~30-40 min.

USAGE:
  1. Runtime > Change runtime type > A100 GPU
  2. Paste whole script in one cell, run.
  3. Results print at the end + saved to JSON.
"""

import torch
import torch.nn as nn
import numpy as np
import json
import time
from collections import Counter

# ============================================================
# Config
# ============================================================
P          = 97
HIDDEN     = 128
TRAIN_FRAC = 0.4
SEEDS      = [0, 1, 2]
K_VALUES   = [2, 3, 4, 5, 6]

# Exp1 (fast classification pass)
N_STEPS_FAST   = 1500
LOG_EVERY      = 50
EARLY_STOP_WIN = 400     # if train_acc < 0.02 for this many steps, declare FAIL early

# Exp1b (MISS follow-up, longer)
N_STEPS_LONG   = 8000

# Exp2 (ReLU baseline)
N_STEPS_RELU   = 8000
HIDDEN_RELU    = 256
WD_RELU        = 1.0

LR = 1e-3
WD = 0.01
INIT_SCALE = 1.0

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")
if device.type == 'cuda':
    print(f"GPU: {torch.cuda.get_device_name(0)}")


# ============================================================
# Task construction (same family as before)
# ============================================================
def build_tasks():
    linear_tasks = {}
    sums = set()
    for k in K_VALUES:
        sums.update([k - 1, k, k + 1])
    for s in sorted(sums):
        if s < 1:
            continue
        for m in range(s + 1):
            n = s - m
            if m == 0 and n == 0:
                continue
            name = f"{m}a+{n}b"
            if name not in linear_tasks:
                linear_tasks[name] = (
                    (lambda M, N: lambda a, b, p: (M*a + N*b) % p)(m, n),
                    {'type': 'linear', 'm': m, 'n': n, 'sum': s},
                )
    nonlinear = {
        'a*b':    (lambda a, b, p: (a*b) % p,      {'type': 'mul'}),
        'a^2+b':  (lambda a, b, p: (a*a + b) % p,  {'type': 'sq'}),
        'a+b^2':  (lambda a, b, p: (a + b*b) % p,  {'type': 'sq'}),
        'a^2+b^2':(lambda a, b, p: (a*a + b*b) % p,{'type': 'sq'}),
    }
    all_t = {}
    all_t.update(linear_tasks)
    all_t.update(nonlinear)
    return all_t

TASKS = build_tasks()
print(f"\nTasks: {len(TASKS)} | (k,task) cells: {len(K_VALUES)*len(TASKS)} "
      f"| total logical runs: {len(K_VALUES)*len(TASKS)*len(SEEDS)}")


def predict_algebraic(k, meta):
    if meta['type'] == 'linear':
        return 'INST' if meta['sum'] == k else 'FAIL'
    return 'FAIL'


# ============================================================
# Data (complex, for holomorphic net)
# ============================================================
def make_data_complex(task_fn, p=P):
    a, b = np.meshgrid(np.arange(p), np.arange(p), indexing='ij')
    a = a.flatten(); b = b.flatten()
    c = task_fn(a, b, p)
    omega = np.exp(2j * np.pi / p)
    x = np.stack([omega**a, omega**b], axis=1).astype(np.complex64)
    y = (omega**c).astype(np.complex64)
    return (torch.from_numpy(x).to(device),
            torch.from_numpy(y).to(device),
            torch.from_numpy(c.astype(np.int64)).to(device))


# ============================================================
# BATCHED holomorphic model: S seeds in parallel
# Parameters carry a leading "seed" batch dimension.
# ============================================================
class BatchedHolo(nn.Module):
    """Runs `n_seed` independent networks in parallel via batched matmul."""
    def __init__(self, k, n_seed, in_dim=2, hidden=HIDDEN, init=INIT_SCALE, seeds=None):
        super().__init__()
        self.k = k
        self.n_seed = n_seed
        s1 = init / np.sqrt(in_dim)
        s2 = init / np.sqrt(hidden)
        # init each seed's weights with its own RNG for reproducibility
        W1r = torch.zeros(n_seed, in_dim, hidden)
        W1i = torch.zeros(n_seed, in_dim, hidden)
        W2r = torch.zeros(n_seed, hidden, 1)
        W2i = torch.zeros(n_seed, hidden, 1)
        for si in range(n_seed):
            g = torch.Generator().manual_seed(seeds[si] if seeds else si)
            W1r[si] = torch.randn(in_dim, hidden, generator=g) * s1
            W1i[si] = torch.randn(in_dim, hidden, generator=g) * s1
            W2r[si] = torch.randn(hidden, 1, generator=g) * s2
            W2i[si] = torch.randn(hidden, 1, generator=g) * s2
        self.W1r = nn.Parameter(W1r); self.W1i = nn.Parameter(W1i)
        self.W2r = nn.Parameter(W2r); self.W2i = nn.Parameter(W2i)

    def forward(self, x):
        # x: (N, in_dim) complex  -> broadcast over seed dim
        W1 = torch.complex(self.W1r, self.W1i)   # (S, in_dim, hidden)
        W2 = torch.complex(self.W2r, self.W2i)   # (S, hidden, 1)
        # x: (N, in_dim) -> (1, N, in_dim)
        xb = x.unsqueeze(0)
        h = torch.matmul(xb, W1)                  # (S, N, hidden)
        out = h
        for _ in range(self.k - 1):
            out = out * h
        y = torch.matmul(out, W2).squeeze(-1)     # (S, N)
        return y


def predict_class(y_hat, p=P):
    return (torch.round(torch.angle(y_hat) * p / (2 * np.pi)) % p).long()

def complex_mse_per_seed(y_hat, y):
    # y_hat: (S, N) complex, y: (N,) complex
    d = y_hat - y.unsqueeze(0)
    return (d.real**2 + d.imag**2).mean(dim=1)   # (S,)


def run_holo_batched(k, task_name, n_steps, seeds=SEEDS):
    """Run all seeds in parallel. Returns per-seed trajectories."""
    task_fn, _ = TASKS[task_name]
    X, Y, C = make_data_complex(task_fn)
    N = X.shape[0]

    # train/test split (same split across seeds for comparability)
    g = torch.Generator(device='cpu').manual_seed(123)
    perm = torch.randperm(N, generator=g).to(device)
    n_train = int(N * TRAIN_FRAC)
    tr, te = perm[:n_train], perm[n_train:]
    X_tr, Y_tr, C_tr = X[tr], Y[tr], C[tr]
    X_te, Y_te, C_te = X[te], Y[te], C[te]

    model = BatchedHolo(k=k, n_seed=len(seeds), seeds=seeds).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)

    S = len(seeds)
    logs = {si: {'step': [], 'tr_acc': [], 'te_acc': [], 'tr_loss': []} for si in range(S)}
    low_streak = np.zeros(S, dtype=int)
    done_early = np.zeros(S, dtype=bool)

    for step in range(n_steps + 1):
        if step % LOG_EVERY == 0:
            with torch.no_grad():
                yh_tr = model(X_tr)          # (S, Ntr)
                yh_te = model(X_te)
                tr_loss = complex_mse_per_seed(yh_tr, Y_tr).cpu().numpy()
                pr_tr = predict_class(yh_tr)  # (S, Ntr)
                pr_te = predict_class(yh_te)
                tr_acc = (pr_tr == C_tr.unsqueeze(0)).float().mean(dim=1).cpu().numpy()
                te_acc = (pr_te == C_te.unsqueeze(0)).float().mean(dim=1).cpu().numpy()
            for si in range(S):
                logs[si]['step'].append(step)
                logs[si]['tr_acc'].append(float(tr_acc[si]))
                logs[si]['te_acc'].append(float(te_acc[si]))
                logs[si]['tr_loss'].append(float(tr_loss[si]))
                # early-stop bookkeeping
                if tr_acc[si] < 0.02:
                    low_streak[si] += LOG_EVERY
                else:
                    low_streak[si] = 0
            if (low_streak >= EARLY_STOP_WIN).all() and step >= EARLY_STOP_WIN:
                # all seeds clearly stuck -> stop
                break

        if step == n_steps:
            break
        opt.zero_grad()
        yh = model(X_tr)
        loss = complex_mse_per_seed(yh, Y_tr).sum()  # sum over seeds (independent)
        if not torch.isfinite(loss):
            break
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
        opt.step()

    return logs


def classify(log):
    tr = np.array(log['tr_acc']); te = np.array(log['te_acc'])
    st = np.array(log['step'])
    if len(tr) == 0:
        return 'FAIL'
    ftr, fte = tr[-1], te[-1]
    trh = np.where(tr > 0.99)[0]; teh = np.where(te > 0.99)[0]
    if len(trh) == 0:
        return 'FAIL'
    if len(teh) == 0:
        return 'PART' if fte > 0.5 else 'MEM'
    gap = st[teh[0]] - st[trh[0]]
    if gap < 200: return 'INST'
    if gap > 500: return 'GROK'
    return 'PART'


# ============================================================
# EXP 1: fast classification pass
# ============================================================
def run_exp1():
    print("\n" + "="*70)
    print("EXP 1: holomorphic monomial NN, fast classification pass")
    print("="*70)
    results = {}
    t0 = time.time()
    cells = [(k, t) for k in K_VALUES for t in TASKS]
    for idx, (k, task_name) in enumerate(cells):
        _, meta = TASKS[task_name]
        pred = predict_algebraic(k, meta)
        logs = run_holo_batched(k, task_name, N_STEPS_FAST)
        behaviors = [classify(logs[si]) for si in range(len(SEEDS))]
        results[(k, task_name)] = {
            'pred': pred,
            'behaviors': behaviors,
            'logs': logs,
        }
        elapsed = time.time() - t0
        eta = elapsed / (idx+1) * (len(cells) - idx - 1)
        match = sum(1 for b in behaviors if b == pred)
        flag = 'OK' if match == len(SEEDS) else ('PARTIAL' if match > 0 else 'MISS')
        if flag != 'OK' or (idx+1) % 15 == 0:
            print(f"[{idx+1:3d}/{len(cells)}] k={k} {task_name:8s} "
                  f"pred={pred:4s} got={behaviors} {flag:7s} "
                  f"| {elapsed:4.0f}s eta {eta:4.0f}s", flush=True)
    return results


# ============================================================
# EXP 1b: MISS follow-up (longer training)
# ============================================================
def run_exp1b(exp1_results):
    print("\n" + "="*70)
    print("EXP 1b: MISS follow-up (predicted INST but observed FAIL)")
    print("="*70)
    miss_cells = []
    for (k, task_name), r in exp1_results.items():
        if r['pred'] == 'INST':
            for si, b in enumerate(r['behaviors']):
                if b != 'INST':
                    miss_cells.append((k, task_name))
                    break
    if not miss_cells:
        print("No MISS cells. All INST predictions matched on the fast pass.")
        return {}
    print(f"Found {len(miss_cells)} MISS cells. Re-running with "
          f"{N_STEPS_LONG} steps + grad clip...")
    followup = {}
    t0 = time.time()
    for idx, (k, task_name) in enumerate(miss_cells):
        logs = run_holo_batched(k, task_name, N_STEPS_LONG)
        behaviors = [classify(logs[si]) for si in range(len(SEEDS))]
        # also record best training loss reached per seed
        best_tr_loss = [min(logs[si]['tr_loss']) if logs[si]['tr_loss'] else None
                        for si in range(len(SEEDS))]
        followup[(k, task_name)] = {
            'behaviors_long': behaviors,
            'best_tr_loss': best_tr_loss,
        }
        verdict = ('OPTIMIZATION (now INST after longer training)'
                   if any(b == 'INST' for b in behaviors)
                   else 'STILL FAIL (representability or hard landscape)')
        print(f"[{idx+1}/{len(miss_cells)}] k={k} {task_name:8s} "
              f"-> {behaviors} | best_tr_loss={[f'{l:.3f}' if l else 'NA' for l in best_tr_loss]} "
              f"| {verdict}", flush=True)
    return followup


# ============================================================
# EXP 2: ReLU baseline
# ============================================================
def make_data_real(task_fn, p=P):
    a, b = np.meshgrid(np.arange(p), np.arange(p), indexing='ij')
    a = a.flatten(); b = b.flatten()
    c = task_fn(a, b, p)
    a_oh = np.eye(p)[a]; b_oh = np.eye(p)[b]
    x = np.concatenate([a_oh, b_oh], axis=1).astype(np.float32)
    return torch.from_numpy(x).to(device), torch.from_numpy(c.astype(np.int64)).to(device)


class ReLUNet(nn.Module):
    def __init__(self, p=P, hidden=HIDDEN_RELU):
        super().__init__()
        self.fc1 = nn.Linear(2*p, hidden)
        self.fc2 = nn.Linear(hidden, p)
    def forward(self, x):
        return self.fc2(torch.relu(self.fc1(x)))


def run_relu_one(task_name, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    task_fn, _ = TASKS[task_name]
    X, C = make_data_real(task_fn)
    N = X.shape[0]
    g = torch.Generator(device='cpu').manual_seed(123)
    perm = torch.randperm(N, generator=g).to(device)
    n_train = int(N * TRAIN_FRAC)
    X_tr, C_tr = X[perm[:n_train]], C[perm[:n_train]]
    X_te, C_te = X[perm[n_train:]], C[perm[n_train:]]
    model = ReLUNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD_RELU)
    crit = nn.CrossEntropyLoss()
    log = {'step': [], 'tr_acc': [], 'te_acc': []}
    for s in range(N_STEPS_RELU + 1):
        if s % 100 == 0:
            with torch.no_grad():
                tr_acc = (model(X_tr).argmax(-1) == C_tr).float().mean().item()
                te_acc = (model(X_te).argmax(-1) == C_te).float().mean().item()
            log['step'].append(s); log['tr_acc'].append(tr_acc); log['te_acc'].append(te_acc)
        if s == N_STEPS_RELU: break
        opt.zero_grad()
        loss = crit(model(X_tr), C_tr)
        loss.backward(); opt.step()
    return log


def relu_classify(log):
    tr = np.array(log['tr_acc']); te = np.array(log['te_acc']); st = np.array(log['step'])
    trh = np.where(tr > 0.99)[0]; teh = np.where(te > 0.99)[0]
    if len(trh) == 0: return 'FAIL', -1
    if len(teh) == 0:
        return ('PART', -1) if te[-1] > 0.5 else ('MEM', -1)
    gap = st[teh[0]] - st[trh[0]]
    if gap < 200: return 'INST', gap
    if gap > 500: return 'GROK', gap
    return 'PART', gap


def run_exp2():
    print("\n" + "="*70)
    print("EXP 2: ReLU baseline (expect CONTINUOUS grokking gap spectrum)")
    print("="*70)
    # subsample tasks to keep time down: representable-ish + a few nonlinear
    chosen = list(TASKS.keys())
    results = {}
    t0 = time.time()
    total = len(chosen) * len(SEEDS)
    done = 0
    for task_name in chosen:
        results[task_name] = []
        for seed in SEEDS:
            log = run_relu_one(task_name, seed)
            beh, gap = relu_classify(log)
            results[task_name].append({'seed': seed, 'behavior': beh, 'gap': gap})
            done += 1
        gaps = [r['gap'] for r in results[task_name] if r['gap'] >= 0]
        modes = Counter(r['behavior'] for r in results[task_name]).most_common(1)[0][0]
        elapsed = time.time() - t0
        print(f"  {task_name:8s} mode={modes:5s} "
              f"gaps={gaps if gaps else 'none'} | {elapsed:4.0f}s", flush=True)
    return results


# ============================================================
# Summaries
# ============================================================
def summarize_exp1(results, followup):
    print("\n" + "="*78)
    print("PHASE DIAGRAM: predicted vs observed (fast pass)")
    print("="*78)
    n_match_run = 0; n_total_run = 0
    cm = Counter()
    for (k, task_name), r in results.items():
        for b in r['behaviors']:
            cm[(r['pred'], b)] += 1
            n_total_run += 1
            if b == r['pred']:
                n_match_run += 1
    print(f"\nPer-run agreement (fast pass): {n_match_run}/{n_total_run} "
          f"= {100*n_match_run/n_total_run:.1f}%")
    print("\nConfusion (pred -> observed):")
    obs_labels = sorted({o for _, o in cm})
    pred_labels = sorted({p for p, _ in cm})
    hdr = f"{'pred\\obs':10s}" + "".join(f"{o:>8s}" for o in obs_labels)
    print(hdr)
    for p in pred_labels:
        print(f"{p:10s}" + "".join(f"{cm[(p,o)]:8d}" for o in obs_labels))

    # INST success rate by k (only over representable cells)
    print("\nINST success rate among REPRESENTABLE cells, by k:")
    for k in K_VALUES:
        cells = [(kk, t) for (kk, t), r in results.items()
                 if kk == k and r['pred'] == 'INST']
        if not cells:
            print(f"  k={k}: (no representable cells in task set)")
            continue
        tot = 0; inst = 0
        for cell in cells:
            for b in results[cell]['behaviors']:
                tot += 1
                if b == 'INST': inst += 1
        print(f"  k={k}: {inst}/{tot} = {100*inst/tot:.0f}% INST")

    if followup:
        print("\nMISS follow-up verdicts:")
        n_opt = 0; n_still = 0
        for cell, fu in followup.items():
            if any(b == 'INST' for b in fu['behaviors_long']):
                n_opt += 1
            else:
                n_still += 1
        print(f"  Became INST after longer training (OPTIMIZATION): {n_opt}")
        print(f"  Still FAIL after longer training (HARD): {n_still}")
        print("\n  Interpretation:")
        if n_still == 0:
            print("  -> All MISS were optimization difficulty. Main claim = CLEAN BINARY.")
        elif n_opt == 0:
            print("  -> All MISS stayed FAIL. Suggests a genuine trainability barrier")
            print("     even within the representable regime. Main claim = BINARY + GAP.")
        else:
            print("  -> Mixed. Some optimization, some hard. Report both.")


def summarize_exp2(results):
    print("\n" + "="*70)
    print("ReLU BASELINE summary")
    print("="*70)
    all_b = []; all_gaps = []
    for runs in results.values():
        for r in runs:
            all_b.append(r['behavior'])
            if r['gap'] >= 0: all_gaps.append(r['gap'])
    c = Counter(all_b); tot = len(all_b)
    print("Behavior tally:")
    for b in ['INST', 'GROK', 'MEM', 'PART', 'FAIL']:
        print(f"  {b:5s}: {c.get(b,0):3d}/{tot} ({100*c.get(b,0)/tot:.0f}%)")
    if all_gaps:
        g = np.array(all_gaps)
        print(f"\nGrokking gap distribution (n={len(g)}):")
        print(f"  min={g.min()} max={g.max()} median={np.median(g):.0f} mean={g.mean():.0f}")
        print(f"  -> spread of gaps (vs holomorphic binary) is the key contrast")


# ============================================================
# RUN ALL
# ============================================================
t_start = time.time()

exp1 = run_exp1()
followup = run_exp1b(exp1)
exp2 = run_exp2()

summarize_exp1(exp1, followup)
summarize_exp2(exp2)

# Save compact results
def compact_exp1(results):
    out = {}
    for (k, t), r in results.items():
        out[f"k{int(k)}__{t}"] = {'pred': r['pred'], 'behaviors': list(r['behaviors'])}
    return out

def clean_followup(fu_dict):
    out = {}
    for (k, t), fu in fu_dict.items():
        out[f"k{int(k)}__{t}"] = {
            'behaviors_long': list(fu['behaviors_long']),
            'best_tr_loss': [float(l) if l is not None else None
                             for l in fu['best_tr_loss']],
        }
    return out

save = {
    'exp1': compact_exp1(exp1),
    'followup': clean_followup(followup),
    'exp2': {t: [{'seed': int(r['seed']), 'behavior': r['behavior'],
                  'gap': int(r['gap'])} for r in runs]
             for t, runs in exp2.items()},
}
with open('all_results.json', 'w') as f:
    json.dump(save, f, indent=2)

# Save full logs for plotting
full = {}
for (k, t), r in exp1.items():
    full[f"k{k}__{t}"] = r['logs']
with open('exp1_logs.json', 'w') as f:
    json.dump(full, f)

print(f"\n{'='*70}")
print(f"TOTAL RUNTIME: {time.time()-t_start:.0f}s")
print("Saved: all_results.json, exp1_logs.json")
print("="*70)