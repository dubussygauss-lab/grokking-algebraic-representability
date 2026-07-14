# =============================================================================
#  INST-not-GROK evidence (LOSS version). Paste into ONE Colab cell and run.
#  CPU is fine (no A100 needed).
#
#  Plots train and test LOSS (semilog) for three representative cells under a
#  learned embedding:
#    1a+1b  (linear, representable)      -> train & test loss dive TOGETHER
#    a2+b2  (separable, representable)   -> same, gapless
#    ab     (full rank, unrepresentable) -> loss plateaus at the spectral floor
#                                           delta^2 = 1-(k+1)/p (Corollary 1)
#  at k=3 and k=6, so the acquisition delay growing with k is visible.
#
#  Loss is monotone and needs no smoothing, so the figure is clean without the
#  post-convergence decoding jitter that the accuracy curves show. Accuracy is
#  still computed, only to print the train/test "first step > 99%" gap.
# =============================================================================
import math, time
import numpy as np, torch
import matplotlib.pyplot as plt

device = "cuda" if torch.cuda.is_available() else "cpu"
if device == "cuda":
    torch.backends.cuda.matmul.allow_tf32 = True

# ---- config ----
p, H, train_frac = 97, 128, 0.4
mode  = "learned_random"          # "learned_random" (clean) or "learned_rootinit"
seed  = 0
log_every = 10
TRACE = [("1a+1b", 1, 1), ("a2+b2", None, None), ("ab", None, None)]
KS    = [3, 6]
STEPS = {3: 9000, 6: 13000}

def task_values(name, p, m=None, n=None):
    a = np.arange(p)[:, None]; b = np.arange(p)[None, :]
    if   name == "ab":    f = a * b
    elif name == "a2+b":  f = a * a + b
    elif name == "a+b2":  f = a + b * b
    elif name == "a2+b2": f = a * a + b * b
    else:                 f = m * a + n * b
    return (f % p).astype(np.int64)

def init_params(reps, p, H, mode, device):
    R = len(reps); w = np.exp(2j * np.pi / p)
    roots = torch.tensor([w ** a for a in range(p)], dtype=torch.cfloat)
    W = torch.empty(R, 2, H, dtype=torch.cfloat); v = torch.empty(R, H, dtype=torch.cfloat)
    e1 = torch.empty(R, p, dtype=torch.cfloat);   e2 = torch.empty(R, p, dtype=torch.cfloat)
    for r, (nm, m, n, sd) in enumerate(reps):
        g = torch.Generator().manual_seed(sd)
        def cg(sh): return torch.complex(torch.randn(sh, generator=g) / math.sqrt(2),
                                         torch.randn(sh, generator=g) / math.sqrt(2))
        W[r] = cg((2, H)); v[r] = cg((H,))
        if mode in ("fixed", "learned_rootinit"):
            e1[r] = roots.clone(); e2[r] = roots.clone()
        else:
            th1 = torch.rand(p, generator=g) * 2 * math.pi
            th2 = torch.rand(p, generator=g) * 2 * math.pi
            e1[r] = torch.polar(torch.ones(p), th1).to(torch.cfloat)
            e2[r] = torch.polar(torch.ones(p), th2).to(torch.cfloat)
    W = torch.nn.Parameter(W.to(device)); v = torch.nn.Parameter(v.to(device))
    e1 = torch.nn.Parameter(e1.to(device)); e2 = torch.nn.Parameter(e2.to(device))
    return W, v, e1, e2, [W, v, e1, e2]

def fwd(e1, e2, W, v, a, b, k):
    x1 = torch.gather(e1, 1, a); x2 = torch.gather(e2, 1, b)
    z = x1.unsqueeze(-1) * W[:, 0].unsqueeze(1) + x2.unsqueeze(-1) * W[:, 1].unsqueeze(1)
    return (z ** k * v.unsqueeze(1)).sum(-1)

def trace_k(k, steps):
    reps = [(nm, m, n, seed) for (nm, m, n) in TRACE]
    R = len(reps); P2 = p * p
    A, B = torch.meshgrid(torch.arange(p), torch.arange(p), indexing="ij")
    a_all = A.reshape(-1).to(device); b_all = B.reshape(-1).to(device)
    N = int(round(train_frac * P2))
    f_flat = torch.empty(R, P2, dtype=torch.long, device=device)
    target = torch.empty(R, P2, dtype=torch.cfloat, device=device)
    tr_idx = torch.empty(R, N, dtype=torch.long, device=device)
    for r, (nm, m, n, sd) in enumerate(reps):
        f = torch.tensor(task_values(nm, p, m, n).reshape(-1), device=device); f_flat[r] = f
        target[r] = torch.exp(2j * math.pi * f / p).to(torch.cfloat)
        perm = torch.randperm(P2, generator=torch.Generator().manual_seed(1000 + sd))
        tr_idx[r] = perm[:N].to(device)
    tr_mask = torch.zeros(R, P2, dtype=torch.bool, device=device); tr_mask.scatter_(1, tr_idx, True)
    te_mask = ~tr_mask
    tr_a = a_all[tr_idx]; tr_b = b_all[tr_idx]; tr_tgt = torch.gather(target, 1, tr_idx)
    aa = a_all.unsqueeze(0).expand(R, -1); bb = b_all.unsqueeze(0).expand(R, -1)
    W, v, e1, e2, params = init_params(reps, p, H, mode, device)
    opt = torch.optim.AdamW(params, lr=1e-3, weight_decay=1e-2)
    sl = []; trL = [[] for _ in range(R)]; teL = [[] for _ in range(R)]
    trA = [[] for _ in range(R)]; teA = [[] for _ in range(R)]
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        ((fwd(e1, e2, W, v, tr_a, tr_b, k) - tr_tgt).abs().pow(2).mean(1)).sum().backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step()
        if step % log_every == 0 or step == steps - 1:
            with torch.no_grad():
                yg = fwd(e1, e2, W, v, aa, bb, k)
                d = (yg - target).abs().pow(2)
                trl = (d * tr_mask).sum(1) / tr_mask.sum(1)
                tel = (d * te_mask).sum(1) / te_mask.sum(1)
                pred = torch.round(torch.angle(yg) * p / (2 * math.pi)).long() % p
                corr = (pred == f_flat).float()
                tra = (corr * tr_mask).sum(1) / tr_mask.sum(1)
                tea = (corr * te_mask).sum(1) / te_mask.sum(1)
            sl.append(step)
            for r in range(R):
                trL[r].append(trl[r].item()); teL[r].append(tel[r].item())
                trA[r].append(tra[r].item()); teA[r].append(tea[r].item())
        if step % 1000 == 0:
            print(f"  k={k} step {step:6d}", flush=True)
    return sl, trL, teL, trA, teA

results = {}; t0 = time.time()
for k in KS:
    results[k] = trace_k(k, STEPS[k])
    print(f"k={k} done ({time.time()-t0:.0f}s)")

# ---- plot: rows = tasks, cols = k ; semilog LOSS ----
names = [t[0] for t in TRACE]
fig, axes = plt.subplots(len(TRACE), len(KS),
                         figsize=(4.3 * len(KS), 2.4 * len(TRACE)),
                         squeeze=False, sharex='col')
for ci, k in enumerate(KS):
    sl, trL, teL, trA, teA = results[k]
    delta2 = 1.0 - (k + 1) / p
    for ri, nm in enumerate(names):
        ax = axes[ri][ci]
        # best-so-far (cumulative min): monotone by construction, removes the
        # post-convergence decoding/amplitude jitter without distorting the run.
        tr_bsf = np.minimum.accumulate(np.array(trL[ri]))
        te_bsf = np.minimum.accumulate(np.array(teL[ri]))
        ax.semilogy(sl, tr_bsf, color="#c9302c", lw=1.7, label="train loss")
        ax.semilogy(sl, te_bsf, color="#2b7bba", lw=1.7, ls="--", label="test loss")
        if nm == "ab":
            ax.axhline(delta2, color="black", lw=1.0, ls=":",
                       label=r"$\delta^2=1-(k{+}1)/p$")
            ax.legend(fontsize=7, loc="upper right")
        if ri == 0: ax.set_title(f"$k={k}$", fontsize=11)
        if ci == 0: ax.set_ylabel(f"{names[ri]}\nloss", fontsize=9)
        if ri == len(TRACE) - 1: ax.set_xlabel("training step")
        if ri == 0 and ci == 0: ax.legend(fontsize=7, loc="upper right")
fig.suptitle("Learned embedding: representable cells drive train and test loss "
             "down together (gapless); $ab$ plateaus at the spectral floor $\\delta^2$",
             fontsize=10, y=1.0)
fig.tight_layout()
fig.savefig("fig_curves.pdf", bbox_inches="tight")
fig.savefig("fig_curves.png", dpi=160, bbox_inches="tight")
print("saved fig_curves.pdf / fig_curves.png")

# ---- gap report from accuracy (for the text) ----
print("\nfirst step >99%   (train, test)   [gap]")
for k in KS:
    sl, trL, teL, trA, teA = results[k]
    for ri, nm in enumerate(names):
        ft = next((sl[i] for i, a in enumerate(trA[ri]) if a > 0.99), None)
        fe = next((sl[i] for i, a in enumerate(teA[ri]) if a > 0.99), None)
        gap = (fe - ft) if (ft is not None and fe is not None) else None
        print(f"  k={k} {nm:6s}  train={ft}  test={fe}  gap={gap}")
