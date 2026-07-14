"""
BOTTLENECK SWEEP: Is expressivity a necessary condition for grokking,
independent of the roots-of-unity encoding?

This addresses the strongest reviewer attack on the holomorphic+RoU result:
"your binary behavior comes from pre-giving the Fourier representation via
RoU encoding." Here we use STANDARD one-hot input (no pre-given
representation) and limit expressivity ARCHITECTURALLY via a linear
bottleneck of width d. If grokking depends on expressivity, there should be
a critical d below which grokking disappears and above which it returns.

Architecture:
  one-hot input (2p) --Linear--> bottleneck (d) --Linear--> hidden --ReLU--> out (p)
  The first two linear layers compose to a rank-<=d map, so d caps the
  expressivity of the feature extractor. (No nonlinearity at the bottleneck,
  so d is a genuine rank constraint, not just a narrow ReLU layer.)

Sweep d in {1,2,4,8,16,32,64,128} on modular addition, standard grokking
recipe (wd=1.0, 50k steps), 3 seeds. Record the grokking gap vs d.

Decision:
  - If there is a clean threshold (gap is huge/undefined for small d, then
    drops to a finite grokking gap above some d*) -> expressivity is
    necessary for grokking, demonstrated WITHOUT RoU. Aggressive path is on.
  - If grokking gap is roughly independent of d (or no clean threshold)
    -> expressivity is not the clean control variable -> safe path.

A100: ~36 min (24 runs x ~90s). T4: ~70 min.
"""
import torch
import torch.nn as nn
import numpy as np
import json, time
from collections import defaultdict

P = 97
HIDDEN = 256
TRAIN_FRAC = 0.4
SEEDS = [0, 1, 2]
N_STEPS = 50000
LOG_EVERY = 250
LR = 1e-3
WD = 1.0
D_VALUES = [1, 2, 4, 8, 16, 32, 64, 128]

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")
if device.type == 'cuda':
    print(f"GPU: {torch.cuda.get_device_name(0)}")

# ---- modular addition data, one-hot ----
def make_data(p=P):
    a, b = np.meshgrid(np.arange(p), np.arange(p), indexing='ij')
    a, b = a.flatten(), b.flatten()
    c = (a + b) % p
    I = np.eye(p, dtype=np.float32)
    x = np.concatenate([I[a], I[b]], axis=1)           # (N, 2p)
    return (torch.from_numpy(x).to(device),
            torch.from_numpy(c.astype(np.int64)).to(device))

X, C = make_data()
N = X.shape[0]
g = torch.Generator(device='cpu').manual_seed(123)
perm = torch.randperm(N, generator=g).to(device)
ntr = int(N * TRAIN_FRAC)
tri, tei = perm[:ntr], perm[ntr:]
Xtr, Ctr = X[tri], C[tri]
Xte, Cte = X[tei], C[tei]
print(f"train={ntr}, test={N-ntr}\n")

# ---- bottlenecked ReLU classifier ----
class BottleneckNet(nn.Module):
    """one-hot (2p) -> linear bottleneck (d) -> linear (hidden) -> ReLU -> (p).
    The two stacked linear layers cap the feature-map rank at d."""
    def __init__(self, d, p=P, hidden=HIDDEN):
        super().__init__()
        self.down = nn.Linear(2*p, d, bias=False)   # rank-<=d projection
        self.up   = nn.Linear(d, hidden)            # expand to hidden
        self.out  = nn.Linear(hidden, p)
    def forward(self, x):
        z = self.down(x)                # (N, d)  -- expressivity capped here
        h = torch.relu(self.up(z))      # (N, hidden)
        return self.out(h)              # (N, p)

def run(d, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    model = BottleneckNet(d).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    crit = nn.CrossEntropyLoss()
    log = {'step': [], 'tr': [], 'te': []}
    for s in range(N_STEPS + 1):
        if s % LOG_EVERY == 0:
            with torch.no_grad():
                tra = (model(Xtr).argmax(-1) == Ctr).float().mean().item()
                tea = (model(Xte).argmax(-1) == Cte).float().mean().item()
            log['step'].append(s); log['tr'].append(tra); log['te'].append(tea)
        if s == N_STEPS: break
        opt.zero_grad()
        loss = crit(model(Xtr), Ctr)
        if not torch.isfinite(loss): break
        loss.backward(); opt.step()
    return log

def analyze(log):
    tr = np.array(log['tr']); te = np.array(log['te']); st = np.array(log['step'])
    trh = np.where(tr > 0.99)[0]; teh = np.where(te > 0.99)[0]
    r = {'final_tr': float(tr[-1]), 'final_te': float(te[-1]),
         'max_te': float(te.max())}
    r['train_solved'] = int(st[trh[0]]) if len(trh) else None
    r['test_solved']  = int(st[teh[0]]) if len(teh) else None
    if r['train_solved'] is not None and r['test_solved'] is not None:
        r['gap'] = r['test_solved'] - r['train_solved']
    else:
        r['gap'] = None
    # verdict
    if r['train_solved'] is None:
        r['verdict'] = 'FAIL'        # can't even fit train (expressivity too low)
    elif r['test_solved'] is None:
        r['verdict'] = 'MEM'         # memorizes, never generalizes in budget
    elif r['gap'] > 2000:
        r['verdict'] = 'GROK'
    else:
        r['verdict'] = 'fast'
    return r

# ---- run sweep ----
results = defaultdict(list)
logs = {}
t0 = time.time()
print(f"Sweeping d in {D_VALUES}, {len(SEEDS)} seeds, {N_STEPS} steps, wd={WD}\n")
for d in D_VALUES:
    for seed in SEEDS:
        log = run(d, seed)
        r = analyze(log)
        results[d].append(r)
        logs[f"d{d}_s{seed}"] = log
        gap_str = f"gap={r['gap']}" if r['gap'] is not None else "no_gap"
        print(f"d={d:4d} s{seed} -> {r['verdict']:5s} {gap_str:14s} "
              f"tr_solved@{r['train_solved']} te_solved@{r['test_solved']} "
              f"max_te={r['max_te']:.2f} | {time.time()-t0:.0f}s", flush=True)

# ---- save ----
save = {str(d): results[d] for d in D_VALUES}
with open('bottleneck_results.json', 'w') as f:
    json.dump(save, f, indent=2)
with open('bottleneck_logs.json', 'w') as f:
    json.dump(logs, f)

# ---- summary ----
print("\n" + "="*72)
print("BOTTLENECK SWEEP SUMMARY: grokking gap vs expressivity dimension d")
print("="*72)
print(f"{'d':>5s} | {'verdicts':24s} | {'median_gap':>10s} | trend")
print("-"*72)
from collections import Counter
prev = None
for d in D_VALUES:
    rs = results[d]
    verds = [r['verdict'] for r in rs]
    gaps = [r['gap'] for r in rs if r['gap'] is not None]
    mode = Counter(verds).most_common(1)[0][0]
    med = int(np.median(gaps)) if gaps else None
    med_str = str(med) if med is not None else "--"
    print(f"{d:5d} | {str(verds):24s} | {med_str:>10s} | {mode}")

print("\n--- DECISION ---")
# does grokking appear/disappear across d?
small_d = results[D_VALUES[0]]      # smallest d
large_d = results[D_VALUES[-1]]     # largest d
small_groks = sum(1 for r in small_d if r['verdict'] == 'GROK')
large_groks = sum(1 for r in large_d if r['verdict'] == 'GROK')
small_fails = sum(1 for r in small_d if r['verdict'] in ('FAIL', 'MEM'))

# find threshold: smallest d at which majority GROK
threshold = None
for d in D_VALUES:
    verds = [r['verdict'] for r in results[d]]
    if Counter(verds).most_common(1)[0][0] == 'GROK':
        threshold = d
        break

if threshold is not None and small_groks == 0:
    print(f"THRESHOLD FOUND at d*={threshold}:")
    print(f"  small d (={D_VALUES[0]}): {[r['verdict'] for r in small_d]} (no grok)")
    print(f"  large d (={D_VALUES[-1]}): {[r['verdict'] for r in large_d]}")
    print("  -> Expressivity IS necessary for grokking, shown with one-hot")
    print("     input (no RoU). The 'pre-given representation' attack is")
    print("     neutralized. AGGRESSIVE PATH IS ON: write the full paper")
    print("     around 'expressivity is necessary for grokking'.")
elif small_groks > 0 and large_groks > 0:
    print("NO THRESHOLD: grokking occurs even at the smallest d.")
    print("  -> Expressivity (as capped by this bottleneck) is NOT the clean")
    print("     control variable for grokking. The grokking gap may depend on")
    print("     d quantitatively, but there is no on/off transition.")
    print("  -> Lean toward the SAFE path, OR investigate whether the gap")
    print("     SCALES with d (a weaker but still publishable relationship).")
else:
    print("MIXED / UNCLEAR: inspect the table above and the gap-vs-d trend.")
    print("  Check whether the gap grows or shrinks with d, and whether small")
    print("  d gives FAIL/MEM (capacity too low) vs GROK.")

print("\n(Plot gap vs d from bottleneck_logs.json for the paper figure.)")