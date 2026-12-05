"""Gate-minimum sweep on a small OLMo-2-style character model.

Trains many copies of one small transformer that differ only in the gate function of the MLP,
    MLP(h) = W_down ( f(W_gate h) * (W_up h) ),
and records, through training: held-out loss, alignment of the static weights between neighbouring layers,
open/closed cell statistics, and how much the loss depends on open and on closed cells.

GATE FAMILIES.  "c" is the depth multiplier: the standard SiLU minimum is -0.2785 at x = -1.2785.
  standard        f(x) = silu(x) = x*sigmoid(x)                                    (c = 1 in every family below)
  zero            f(x) = silu(x) for x >= 0, 0 for x < 0                           (closed cells output nothing)
  depth   (kind 0)  x < 0: c*silu(x)                 minimum -0.2785*c at -1.2785.   HAS A CORNER AT ZERO unless c = 1.
  stretch (kind 1)  x < 0: x*sigmoid(x/c)            minimum -0.2785*c at -1.2785*c. Slope matches at zero. Open side untouched.
  beta    (kind 2)  all x: x*sigmoid(x/c)            Swish with beta = 1/c. Smooth everywhere. Open side changes shape too.
  blend   (kind 3)  x < 0: silu(x)*(1+(c-1)*(1-exp(-x^2)))   smooth at zero, open side untouched, minimum stays near -1.3 to -1.6.
                    Its depth is NOT exactly 0.2785*c, so the true minimum of every gate is computed numerically
                    and written to the results as gate_min_value / gate_min_at.

REQUIRES: numpy and jax (uses a GPU automatically if jax was installed with GPU support).

RUN, for example:
    python gate_minimum_sweep.py --out results.jsonl
    python gate_minimum_sweep.py --families stretch,blend --depths 0.5,0.7,1.4,2 --seeds 1,2,3 --steps 8000 --out small.jsonl
Defaults give 17 gates x 5 seeds = 85 models trained side by side.  On one CPU core the earlier runs took about
0.08 s per model per step, so on CPU cut the sweep down or use --group N to train N models at a time.
Results are appended to the output file at every checkpoint, so a stopped run still leaves usable data.

STOPS AND RESTARTS: the full training state (weights, optimizer state, batch-sampler state, step) is saved to
<out>.state.pkl every --save-every steps and at every checkpoint.  If the machine goes down, rerun the SAME command
and it continues from the last save; result rows written after that save are removed first, so nothing is duplicated.
At most --save-every steps are lost.  The resume file is roughly 5 MB per model at the default size (about 400 MB for
85 models).  On a GPU the resumed run will not be bit-identical to an uninterrupted one, which does not matter here.

STATUS: the model, training step and per-layer measurements are carried over from the script that produced the
earlier results.  The beta and blend gates, full held-out loss, learning-rate schedule option, grouping, command-line
options, resuming and the end-of-run summary are new and were NOT run before this file was handed over.
"""
import argparse, json, math, os, pickle, sys, time, urllib.request
import numpy as np
import jax, jax.numpy as jnp

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="tinyshakespeare.txt", help="text file; downloaded if missing")
ap.add_argument("--out", default="gate_sweep_results.jsonl")
ap.add_argument("--overwrite", action="store_true", help="start over even if --out exists")
ap.add_argument("--state", default=None, help="where the resume file is kept (default: <out>.state.pkl). Put it on disk that survives the machine going down.")
ap.add_argument("--save-every", type=int, default=200, help="save the resume file every N training steps (and at every checkpoint)")
ap.add_argument("--fresh", action="store_true", help="ignore and delete an existing resume file (needs --overwrite if --out exists)")
ap.add_argument("--families", default="depth,stretch,blend", help="any of depth,stretch,beta,blend")
ap.add_argument("--depths", default="0.5,0.7,1.4,2,4", help="depth multipliers (1 is always run once as 'standard')")
ap.add_argument("--no-zero", action="store_true", help="skip the gate whose closed cells output nothing")
ap.add_argument("--seeds", default="1,2,3,4,5")
ap.add_argument("--steps", type=int, default=12000)
ap.add_argument("--every", type=int, default=500, help="checkpoint spacing after step 1000")
ap.add_argument("--group", type=int, default=0, help="how many models to train side by side; 0 = all at once")
ap.add_argument("--width", type=int, default=64)
ap.add_argument("--layers", type=int, default=6)
ap.add_argument("--hidden-mult", type=int, default=4)
ap.add_argument("--heads", type=int, default=4)
ap.add_argument("--context", type=int, default=48)
ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--lr", type=float, default=3e-3)
ap.add_argument("--wd", type=float, default=0.1)
ap.add_argument("--warmup", type=int, default=100)
ap.add_argument("--schedule", choices=["constant", "cosine"], default="constant", help="cosine decays the learning rate to 10%% by the last step")
ap.add_argument("--ud-scale", type=float, default=0.3, help="starting size of up/down weights relative to OLMo-2's (does not change the function at step 0)")
ap.add_argument("--gate-scale", type=float, default=1.0, help="starting size of gate weights relative to OLMo-2's (changes how big gate numbers start)")
ap.add_argument("--eval-seqs", type=int, default=48, help="sequences in the fixed batch used for the per-layer measurements")
ap.add_argument("--full-eval-chunk", type=int, default=64, help="sequences per chunk when computing loss on the whole held-out split")
args = ap.parse_args()

D, L, HEADS, T, B = args.width, args.layers, args.heads, args.context, args.batch
H = args.hidden_mult * D; DH = D // HEADS; STEPS, WARM = args.steps, max(1, args.warmup)
assert D % HEADS == 0, "width must be divisible by heads"
KINDS = {"depth": 0, "stretch": 1, "beta": 2, "blend": 3}
SILU_MIN_AT = -1.2784645

STATE = args.state or args.out + ".state.pkl"
if args.fresh:
    if os.path.exists(args.out) and not args.overwrite:
        sys.exit(f"--fresh would discard {args.out}. Add --overwrite to confirm, or pick another --out.")
    if os.path.exists(STATE): os.remove(STATE)
RESUME = os.path.exists(STATE)
if not RESUME and os.path.exists(args.out) and not args.overwrite:
    sys.exit(f"{args.out} already exists and there is no resume file ({STATE}). Pick another --out or pass --overwrite.")
if not os.path.exists(args.data):
    url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
    print(f"downloading {url} -> {args.data}", flush=True)
    try:
        urllib.request.urlretrieve(url, args.data)
    except Exception as e:
        sys.exit(f"could not download the text ({e}). Put any plain-text file at --data and rerun.")

text = open(args.data, encoding="utf-8").read(); chars = sorted(set(text)); V = len(chars); stoi = {ch: i for i, ch in enumerate(chars)}
data = np.array([stoi[ch] for ch in text], dtype=np.int32)
split = int(0.9 * len(data)); train, val = data[:split], data[split:]
rng_eval = np.random.default_rng(0); ei = rng_eval.integers(0, len(val) - T - 1, args.eval_seqs)
EX = jnp.array(np.stack([val[i:i + T] for i in ei])); EY = jnp.array(np.stack([val[i + 1:i + T + 1] for i in ei]))   # fixed batch for measurements
nv = (len(val) - 1) // T; CH = min(args.full_eval_chunk, nv); NCH = nv // CH                                        # whole held-out split, in chunks
VX = jnp.array(val[:NCH * CH * T].reshape(NCH, CH, T)); VY = jnp.array(val[1:NCH * CH * T + 1].reshape(NCH, CH, T))
DECAYED = ("wq", "wk", "wv", "wo", "wg", "wu", "wd", "unemb")
tree_map = jax.tree_util.tree_map


def init(seed):
    k = jax.random.split(jax.random.PRNGKey(seed), 10); s = 0.9 / np.sqrt(D)      # per-neuron weight size about 0.9, as in OLMo-2 at step 0
    n = lambda key, shape, std: std * jax.random.truncated_normal(key, -3, 3, shape)
    return {"emb": n(k[0], (V, D), 0.02), "pos": n(k[1], (T, D), 0.02),
            "wq": n(k[2], (L, D, D), s), "wk": n(k[3], (L, D, D), s), "wv": n(k[4], (L, D, D), s), "wo": n(k[5], (L, D, D), s),
            "wg": n(k[6], (L, H, D), s * args.gate_scale), "wu": n(k[7], (L, H, D), s * args.ud_scale), "wd": n(k[8], (L, D, H), s * args.ud_scale),
            "g1": jnp.ones((L, D)), "g2": jnp.ones((L, D)), "gf": jnp.ones((D,)), "unemb": n(k[9], (V, D), s)}


def rms(x, g=None):
    y = x * jax.lax.rsqrt(jnp.mean(x * x, -1, keepdims=True) + 1e-6)
    return y if g is None else y * g


def silu(x):
    return x * jax.nn.sigmoid(x)


def gate(x, c, kind):
    """c: depth multiplier, kind: 0 depth, 1 stretch, 2 beta, 3 blend (see the top of the file)."""
    sw = x * jax.nn.sigmoid(x / jnp.maximum(c, 1e-6))                                    # x*sigmoid(x/c)
    blend = silu(x) * (1.0 + (c - 1.0) * (1.0 - jnp.exp(-x * x)))
    neg = jnp.where(kind < 0.5, c * silu(x), jnp.where(kind < 2.5, sw, blend))           # what each family does for x < 0
    two_sided = jnp.where(x >= 0, silu(x), neg)
    return jnp.where((kind > 1.5) & (kind < 2.5), sw, two_sided)                         # beta uses x*sigmoid(x/c) for all x


MASK = jnp.tril(jnp.ones((T, T), bool))


def forward(p, c, kind, x, silence=0, keep=False):
    """x: (n, T) tokens.  silence: 0 nothing, 1 zero the closed cells, 2 zero the open cells (every layer)."""
    h = p["emb"][x] + p["pos"][None]; kept = []
    for l in range(L):
        q = rms((h @ p["wq"][l].T).reshape(-1, T, HEADS, DH)); k = rms((h @ p["wk"][l].T).reshape(-1, T, HEADS, DH))
        v = (h @ p["wv"][l].T).reshape(-1, T, HEADS, DH)
        att = jnp.einsum("nthd,nshd->nhts", q, k) / np.sqrt(DH)
        att = jax.nn.softmax(jnp.where(MASK[None, None], att, -1e9), -1)
        a = jnp.einsum("nhts,nshd->nthd", att, v).reshape(-1, T, D) @ p["wo"][l].T
        h = h + rms(a, p["g1"][l])
        g = h @ p["wg"][l].T; u = h @ p["wu"][l].T; act = gate(g, c, kind) * u
        if silence == 1: act = jnp.where(g < 0, 0.0, act)
        if silence == 2: act = jnp.where(g >= 0, 0.0, act)
        out = act @ p["wd"][l].T
        if keep: kept.append((h, g, u, out))
        h = h + rms(out, p["g2"][l])
    return rms(h, p["gf"]) @ p["unemb"].T, kept


def loss_fn(p, c, kind, x, y, silence=0):
    logits, _ = forward(p, c, kind, x, silence)
    return -jnp.mean(jnp.take_along_axis(jax.nn.log_softmax(logits), y[..., None], -1))


def train_step(p, m, v, c, kind, lr, wd, x, y, t, lr_scale):
    loss, gr = jax.value_and_grad(loss_fn)(p, c, kind, x, y)
    b1, b2 = 0.9, 0.95; lr_t = lr * lr_scale
    m = {k: b1 * m[k] + (1 - b1) * gr[k] for k in p}; v = {k: b2 * v[k] + (1 - b2) * gr[k] ** 2 for k in p}
    new = {}
    for k in p:
        upd = (m[k] / (1 - b1 ** t)) / (jnp.sqrt(v[k] / (1 - b2 ** t)) + 1e-8)
        new[k] = p[k] - lr_t * upd - (lr_t * wd * p[k] if k in DECAYED else 0.0)      # AdamW: decoupled weight decay on the weight matrices only
    return new, m, v, loss


def measure(p, c, kind):
    """Everything measured on the fixed held-out batch, per layer."""
    _, kept = forward(p, c, kind, EX, keep=True); rows = []; Ps = []; Tus = []; Ts = []
    slope = jax.vmap(jax.vmap(jax.grad(lambda z: gate(z, c, kind))))
    cosf = lambda a, b: jnp.sum(a * b) / (jnp.linalg.norm(a) * jnp.linalg.norm(b) + 1e-12)
    for l in range(L):
        h, g, u, out = [z.reshape(-1, z.shape[-1]) for z in kept[l]]
        a = gate(g, c, kind); act = a * u; op = g >= 0; cl = ~op; nop = jnp.sum(op); ncl = jnp.sum(cl); e = act * act
        w_open = jnp.where(op, act, 0.0) @ p["wd"][l].T; w_closed = jnp.where(cl, act, 0.0) @ p["wd"][l].T; tot = jnp.sum(out * out)
        wu, wdn = p["wu"][l], p["wd"][l]; P = wdn @ wu
        mo = jnp.mean(jnp.where(op, a, 0.0), 0); mc = jnp.mean(jnp.where(cl, a, 0.0), 0)
        To = wdn @ (mo[:, None] * wu); Tc = wdn @ (mc[:, None] * wu); Tu = To + Tc
        Tg = wdn @ (jnp.mean(slope(g) * u, 0)[:, None] * p["wg"][l]); Tfull = Tu + Tg      # average input-to-output map of the MLP on these tokens
        rows.append({
            "input_rms": jnp.sqrt(jnp.mean(h * h)), "output_rms": jnp.sqrt(jnp.mean(out * out)), "norm_gain": jnp.sqrt(jnp.mean(p["g2"][l] ** 2)),
            "gate_mean": jnp.mean(g), "gate_std": jnp.std(g), "up_std": jnp.std(u),
            "closed_cell_share": jnp.mean(cl), "deep_closed_share": jnp.mean(g < SILU_MIN_AT), "share_abs_gate_below_0p1": jnp.mean(jnp.abs(a) < 0.1),
            "mean_abs_gate_open": jnp.sum(jnp.where(op, jnp.abs(a), 0.0)) / nop, "mean_abs_gate_closed": jnp.sum(jnp.where(cl, jnp.abs(a), 0.0)) / ncl,
            "mean_abs_act_open": jnp.sum(jnp.where(op, jnp.abs(act), 0.0)) / nop, "mean_abs_act_closed": jnp.sum(jnp.where(cl, jnp.abs(act), 0.0)) / ncl,
            "energy_per_open_cell": jnp.sum(jnp.where(op, e, 0.0)) / nop, "energy_per_closed_cell": jnp.sum(jnp.where(cl, e, 0.0)) / ncl,
            "closed_energy_share": jnp.sum(jnp.where(cl, e, 0.0)) / jnp.sum(e),
            "write_open_rms": jnp.sqrt(jnp.mean(w_open * w_open)), "write_closed_rms": jnp.sqrt(jnp.mean(w_closed * w_closed)),
            "write_open_energy_share": jnp.sum(w_open * w_open) / tot, "write_closed_energy_share": jnp.sum(w_closed * w_closed) / tot,
            "cos_P_T": cosf(P, Tfull), "norm_Tgate_over_Tup": jnp.linalg.norm(Tg) / (jnp.linalg.norm(Tu) + 1e-12), "cos_P_Tup": cosf(P, Tu),
            "cos_P_Topen": cosf(P, To), "cos_P_Tclosed": cosf(P, Tc),
            "norm_Tclosed_over_Topen": jnp.linalg.norm(Tc) / (jnp.linalg.norm(To) + 1e-12), "norm_P": jnp.linalg.norm(P),
            "share_neurons_negative_mean_gate": jnp.mean((mo + mc) < 0),
            "gate_weight_size": jnp.median(jnp.linalg.norm(p["wg"][l], axis=1)), "up_weight_size": jnp.median(jnp.linalg.norm(wu, axis=1)),
            "down_weight_size": jnp.median(jnp.linalg.norm(wdn, axis=0))})
        Ps.append(P); Tus.append(Tu); Ts.append(Tfull)
    stack = {k: jnp.stack([r[k] for r in rows]) for k in rows[0]}
    losses = jnp.stack([loss_fn(p, c, kind, EX, EY, s) for s in (0, 1, 2)])
    return stack, jnp.stack(Ps), jnp.stack(Tus), jnp.stack(Ts), losses


def overlap(Ua, Ub, k):
    """Mean singular value of Ua[:, :k]^T Ub[:, :k]: 1 = same k-dimensional space, small = unrelated."""
    return float(np.linalg.svd(Ua[:, :k].T @ Ub[:, :k], compute_uv=False).mean())


def gate_minimum(c, kind):
    """Numerically locate the lowest point of a gate on x <= 0."""
    if c == 0: return 0.0, None
    xs = jnp.linspace(-60.0, 0.0, 600001); f = np.asarray(gate(xs, float(c), float(kind))); i = int(np.argmin(f))
    return float(f[i]), float(xs[i])


def lr_scale_at(t):
    warm = min(1.0, t / WARM)
    if args.schedule == "cosine" and t > WARM and STEPS > WARM:
        return warm * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (t - WARM) / (STEPS - WARM))))
    return warm


vstep = jax.jit(jax.vmap(train_step, in_axes=(0, 0, 0, 0, 0, 0, 0, 0, 0, None, None)))
vmeasure = jax.jit(jax.vmap(measure))
vloss = jax.jit(jax.vmap(lambda p, c, k, x, y: loss_fn(p, c, k, x, y), in_axes=(0, 0, 0, None, None)))
EARLY = [25, 50, 100, 150, 200, 300, 400, 600, 800, 1000]
CHECKS = sorted(set([0, STEPS] + [s for s in EARLY if s <= STEPS] + list(range(args.every, STEPS + 1, args.every))))


def record(step, params, C, KIND, models, train_avg, P_START, fout, t0):
    st, Ps, Tus, Ts, losses = vmeasure(params, C, KIND); st = {k: np.asarray(v) for k, v in st.items()}; losses = np.asarray(losses)
    Ps, Tus, Ts = [np.asarray(z, dtype=np.float64) for z in (Ps, Tus, Ts)]
    full = np.zeros(len(models))
    for j in range(NCH): full += np.asarray(vloss(params, C, KIND, VX[j], VY[j]))
    full /= NCH
    fro = lambda a, b: float(np.sum(a * b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))
    for i, m in enumerate(models):
        dec = [np.linalg.svd(Ps[i, l]) for l in range(L)]; Us = [d[0] for d in dec]; Vs = [d[2].T for d in dec]; sv = [d[1] for d in dec]
        if step == 0: P_START[i] = Ps[i].copy()
        row = {"name": m["name"], "family": m["family"], "c": m["c"], "kind": m["kind"], "gate_min_value": m["gate_min_value"], "gate_min_at": m["gate_min_at"],
               "seed": m["seed"], "step": step, "width": D, "layers": L, "lr": args.lr, "wd": args.wd, "ud_scale": args.ud_scale, "gate_scale": args.gate_scale,
               "schedule": args.schedule, "train_loss_avg_since_last_checkpoint": float(train_avg[i]) if np.isfinite(train_avg[i]) else None,
               "val_loss_full": float(full[i]), "val_loss": float(losses[i, 0]),
               "val_loss_closed_silenced": float(losses[i, 1]), "val_loss_open_silenced": float(losses[i, 2]),
               "cos_P_vs_start": [fro(Ps[i, l], P_START[i][l]) for l in range(L)],
               "top5_share_of_P_squared_size": [float(np.sum(s[:5] ** 2) / np.sum(s ** 2)) for s in sv],
               "effective_rank_P": [float(np.exp(-np.sum((s * s / np.sum(s * s)) * np.log(s * s / np.sum(s * s) + 1e-30)))) for s in sv],
               "layers": {k: [float(x) for x in v[i]] for k, v in st.items()}}
        for k in (5, 10):
            if k >= D: continue
            row[f"adjacent_overlap_P_top{k}_left"] = [overlap(Us[l], Us[l + 1], k) for l in range(L - 1)]
            row[f"adjacent_overlap_P_top{k}_right"] = [overlap(Vs[l], Vs[l + 1], k) for l in range(L - 1)]
            for nm, mats in (("Tup", Tus), ("T", Ts)):
                U = [np.linalg.svd(mats[i, l])[0] for l in range(L)]
                row[f"adjacent_overlap_{nm}_top{k}_left"] = [overlap(U[l], U[l + 1], k) for l in range(L - 1)]
                if nm == "T": row[f"within_layer_overlap_P_T_top{k}_left"] = [overlap(Us[l], U[l], k) for l in range(L)]
        fout.write(json.dumps(row) + "\n")
    fout.flush()
    bad = int(np.sum(~np.isfinite(full)))
    print(f"step {step:6d}  {time.time() - t0:8.1f}s  held-out loss: min {np.nanmin(full):.4f}  mean {np.nanmean(full):.4f}  max {np.nanmax(full):.4f}"
          + (f"   WARNING: {bad} model(s) have a non-finite loss" if bad else ""), flush=True)


def save_state(st):
    """Write the resume file atomically: a crash mid-write leaves the previous file intact."""
    tmp = STATE + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(st, f, protocol=4); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, STATE)


def filter_results(models, keep_upto):
    """Drop rows for these models written after the last saved state (and any half-written line), so resuming never duplicates rows."""
    if not os.path.exists(args.out): return
    keys = {(m["name"], m["seed"]) for m in models}; kept = []; dropped = 0
    with open(args.out) as f:
        for line in f:
            try:
                r = json.loads(line)
            except ValueError:
                dropped += 1; continue
            if (r.get("name"), r.get("seed")) in keys and r.get("step", -1) > keep_upto:
                dropped += 1; continue
            kept.append(line if line.endswith("\n") else line + "\n")
    if dropped:
        tmp = args.out + ".tmp"
        with open(tmp, "w") as f: f.writelines(kept)
        os.replace(tmp, args.out)
        print(f"removed {dropped} result row(s) written after the last saved state", flush=True)


def run_group(models, gi, n_groups, rs=None):
    M = len(models); f32 = lambda key: jnp.array([float(m[key]) for m in models], jnp.float32)
    C, KIND = f32("c"), f32("kind"); LR = jnp.full((M,), args.lr, jnp.float32); WD = jnp.full((M,), args.wd, jnp.float32)
    brng = {m["seed"]: np.random.default_rng(1000 + m["seed"]) for m in models}      # same seed -> same starting weights and same batches, in every group
    if rs is None:
        params = tree_map(lambda *xs: jnp.stack(xs), *[init(m["seed"]) for m in models])
        mom = tree_map(jnp.zeros_like, params); vel = tree_map(jnp.zeros_like, params)
        P_START = {}; acc = np.zeros(M); n_acc = 0; start = 1
    else:
        params, mom, vel = [tree_map(jnp.asarray, rs[k]) for k in ("params", "mom", "vel")]
        for sd, bst in rs["brng"].items(): brng[sd].bit_generator.state = bst
        P_START = rs["P_START"]; acc = np.asarray(rs["acc"]); n_acc = rs["n_acc"]; start = rs["step"] + 1
    filter_results(models, -1 if rs is None else rs["step"])
    t0 = time.time()

    def save(t):
        save_state({"config": CFG_KEY, "group": gi, "step": t, "params": tree_map(np.asarray, params), "mom": tree_map(np.asarray, mom),
                    "vel": tree_map(np.asarray, vel), "brng": {sd: g.bit_generator.state for sd, g in brng.items()},
                    "P_START": P_START, "acc": acc, "n_acc": n_acc})

    print(f"\ngroup {gi + 1} of {n_groups}: {M} models" + ("" if rs is None else f", resuming after step {rs['step']}"), flush=True)
    with open(args.out, "a") as fout:
        if rs is None:
            record(0, params, C, KIND, models, np.full(M, np.nan), P_START, fout, t0); save(0)
        for t in range(start, STEPS + 1):
            cache = {}; xb = []; yb = []
            for m in models:
                if m["seed"] not in cache:
                    ix = brng[m["seed"]].integers(0, len(train) - T - 1, B)
                    cache[m["seed"]] = (np.stack([train[i:i + T] for i in ix]), np.stack([train[i + 1:i + T + 1] for i in ix]))
                xb.append(cache[m["seed"]][0]); yb.append(cache[m["seed"]][1])
            params, mom, vel, loss = vstep(params, mom, vel, C, KIND, LR, WD, jnp.array(np.stack(xb)), jnp.array(np.stack(yb)), float(t), float(lr_scale_at(t)))
            acc += np.asarray(loss); n_acc += 1
            if t in CHECKS:
                record(t, params, C, KIND, models, acc / max(1, n_acc), P_START, fout, t0); acc = np.zeros(M); n_acc = 0
            if t in CHECKS or t % args.save_every == 0:
                save(t)


def summarize(path):
    rows = [json.loads(l) for l in open(path)]; by = {}
    for r in rows: by.setdefault((r["name"], r["seed"]), []).append(r)
    for k in by: by[k].sort(key=lambda r: r["step"])
    names = list(dict.fromkeys(r["name"] for r in rows)); lay = lambda r, k: float(np.mean(r["layers"][k]))
    final = lambda rs: float(np.mean([r["val_loss_full"] for r in rs[-3:]]))            # average of the last 3 checkpoints
    std_final = {sd: final(rs) for (n, sd), rs in by.items() if n == "standard"}
    has5 = "adjacent_overlap_P_top5_left" in rows[0]
    print("\nSUMMARY (held-out loss = whole held-out split, averaged over the last 3 checkpoints; 'vs std' = same-seed difference from the standard gate)")
    print(f"{'gate':>14} {'minimum':>8} {'at':>7} {'seeds':>5} {'loss':>8} {'sd':>7} {'vs std':>8} {'lower in':>9} {'open gate':>10} {'spread':>8} {'static pk':>10} {'static end':>10} {'closed E':>9} {'sil closed':>10}")
    for n in names:
        runs = [(sd, rs) for (nn, sd), rs in by.items() if nn == n]; r0 = runs[0][1][0]
        fl = np.array([final(rs) for sd, rs in runs]); diff = [f - std_final[sd] for (sd, rs), f in zip(runs, fl) if sd in std_final]
        og = [100 * (lay(rs[-1], "mean_abs_gate_open") / max(lay(r, "mean_abs_gate_open") for r in rs) - 1) for sd, rs in runs]
        gs = [100 * (lay(rs[-1], "gate_std") / max(lay(r, "gate_std") for r in rs) - 1) for sd, rs in runs]
        pk = [max(np.mean(r["adjacent_overlap_P_top5_left"]) for r in rs) for sd, rs in runs] if has5 else [np.nan]
        en = [np.mean(rs[-1]["adjacent_overlap_P_top5_left"]) for sd, rs in runs] if has5 else [np.nan]
        ce = [100 * lay(rs[-1], "closed_energy_share") for sd, rs in runs]; sc = [rs[-1]["val_loss_closed_silenced"] - rs[-1]["val_loss"] for sd, rs in runs]
        at = "" if r0["gate_min_at"] is None else f"{r0['gate_min_at']:.2f}"
        print(f"{n:>14} {r0['gate_min_value']:8.3f} {at:>7} {len(runs):5d} {fl.mean():8.4f} {fl.std(ddof=1) if len(fl) > 1 else float('nan'):7.4f} "
              f"{np.mean(diff) if diff else float('nan'):+8.4f} {str(sum(d < 0 for d in diff)) + '/' + str(len(diff)):>9} "
              f"{np.mean(og):+9.0f}% {np.mean(gs):+7.0f}% {np.mean(pk):10.3f} {np.mean(en):10.3f} {np.mean(ce):8.1f}% {np.mean(sc):10.3f}")
    print("open gate / spread = change from each run's highest value to its last checkpoint.  static = overlap of the top 5 output directions of W_down W_up between neighbouring layers.")


families = [f.strip() for f in args.families.split(",") if f.strip()]
for f in families: assert f in KINDS, f"unknown family {f}"
depths = [float(x) for x in args.depths.split(",") if x.strip()]; seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
variants = [("standard", "standard", 0, 1.0)] + ([] if args.no_zero else [("zero", "zero", 0, 0.0)])
variants += [(f"{f}_x{d:g}", f, KINDS[f], d) for f in families for d in depths if d != 1.0 and d > 0]
models = []
for s in seeds:
    for name, fam, kind, c in variants:
        mv, mat = gate_minimum(c, kind)
        models.append({"name": name, "family": fam, "kind": kind, "c": c, "seed": s, "gate_min_value": mv, "gate_min_at": mat})
print(f"{len(variants)} gates x {len(seeds)} seeds = {len(models)} models, {STEPS} steps, {len(CHECKS)} checkpoints, held-out split: {NCH * CH} sequences of {T} characters")
for name, fam, kind, c in variants:
    mv, mat = gate_minimum(c, kind); print(f"  {name:>14}  minimum {mv:8.4f}" + ("" if mat is None else f" at x = {mat:7.3f}"))
G = args.group if args.group > 0 else len(models)
groups = [models[i:i + G] for i in range(0, len(models), G)]
CFG_KEY = {k: v for k, v in vars(args).items() if k not in ("out", "overwrite", "state", "save_every", "fresh")}   # settings that change the results
start_group, rs = 0, None
if RESUME:
    with open(STATE, "rb") as f: rs = pickle.load(f)
    diff = sorted(k for k in set(CFG_KEY) | set(rs["config"]) if CFG_KEY.get(k) != rs["config"].get(k))
    if diff:
        sys.exit("The resume file was made with different settings: " + ", ".join(f"{k} (saved {rs['config'].get(k)!r}, now {CFG_KEY.get(k)!r})" for k in diff)
                 + ".\nRerun with the original settings, or pass --fresh --overwrite to start over.")
    start_group = rs["group"]
    if rs["step"] >= STEPS: start_group += 1; rs = None
    print(f"resuming from {STATE}: group {start_group + 1} of {len(groups)}" + ("" if rs is None else f", after step {rs['step']}"), flush=True)
else:
    open(args.out, "w").close()
    json.dump({**vars(args), "vocab": V, "hidden": H, "checkpoints": CHECKS, "variants": [v[0] for v in variants]}, open(args.out + ".config.json", "w"), indent=1)

for gi in range(start_group, len(groups)):
    run_group(groups[gi], gi, len(groups), rs if gi == start_group else None)
print(f"\nall groups finished. The resume file {STATE} can be deleted.")
try:
    summarize(args.out)
except Exception as e:
    print(f"\n(the summary failed with: {e!r}. The results in {args.out} are complete and unaffected.)")
