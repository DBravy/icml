#!/usr/bin/env python3
"""FineWeb-Edu gate experiment, adapted from gate_minimum_sweep(1).py.

Defaults: standard SiLU, depth x1.4, stretch x2, stretch x1.4, depth x2; seeds 1,2,3.
Preserves the original post-sublayer RMSNorm, Q/K RMSNorm, learned positions,
untied embeddings, initialization and AdamW decay mask. Changes the tokenizer,
model size, context, precision, batch size, schedule and data/evaluation pipeline.

Quick start (see the accompanying guide for installation and interpretation):
  python fineweb_gate_sweep.py prepare --data-dir fineweb_tokens
  python fineweb_gate_sweep.py benchmark --data-dir fineweb_tokens
  python fineweb_gate_sweep.py train --data-dir fineweb_tokens --out fw_run
  python fineweb_gate_sweep.py summarize --out fw_run
  python fineweb_gate_sweep.py test --data-dir fineweb_tokens --out fw_run

Rerun the SAME train command to resume. Do not change --train-tokens to extend
a cosine run; that changes the schedule. Checkpoints are trusted Python pickle
files: load only checkpoints you created. No automatic GPU rental or spending.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import pickle
import signal
import sqlite3
import sys
import tempfile
import time
from types import SimpleNamespace

import numpy as np

VERSION = 1
VARIANTS = {
    "standard": {"family": "standard", "kind": 0, "c": 1.0},
    "depth_x1.4": {"family": "depth", "kind": 0, "c": 1.4},
    "stretch_x2": {"family": "stretch", "kind": 1, "c": 2.0},
    "stretch_x1.4": {"family": "stretch", "kind": 1, "c": 1.4},
    "depth_x2": {"family": "depth", "kind": 0, "c": 2.0},
}
DECAYED = ("wq", "wk", "wv", "wo", "wg", "wu", "wd", "unemb")
SILU_MIN_AT = -1.2784645427610738
SILU_MIN = -0.2784645427610738


def atomic_bytes(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_json(path, obj):
    atomic_bytes(path, (json.dumps(obj, indent=2, allow_nan=False) + "\n").encode())


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def csv_values(value, cast=str):
    items = [cast(v.strip()) for v in value.split(",") if v.strip()]
    if not items or len(items) != len(set(items)):
        raise ValueError("Lists must be nonempty and contain no duplicates.")
    return items


def document_identity(text, seed):
    # Whitespace-normalized exact deduplication, not near-duplicate removal.
    key = hashlib.sha256(" ".join(text.split()).encode("utf-8")).digest()
    split_key = hashlib.sha256(str(seed).encode() + key).digest()
    bucket = int.from_bytes(split_key[:8], "big") % 10000
    split = "val" if bucket < 100 else "test" if bucket < 200 else "train"
    return key, split


def peak_ram_mb():
    """Process high-water RSS, not GPU memory; unavailable on some platforms."""
    try:
        import resource
        value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return value / (1024 * 1024 if sys.platform == "darwin" else 1024)
    except (ImportError, AttributeError):
        return None


def stream_parquet(dataset, **kwargs):
    """Read small text-only batches without Arrow's large pre-buffered reads."""
    import pyarrow as pa
    import pyarrow.dataset as pads
    from datasets import load_dataset
    from datasets.packaged_modules.parquet.parquet import ParquetConfig
    if not hasattr(ParquetConfig, "fragment_scan_options"):
        raise RuntimeError('Low-memory preparation requires datasets>=4.2. Run: python -m pip install -U "datasets>=4.2" pyarrow')
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    return load_dataset(dataset, split="train", streaming=True, columns=["text"],
                        batch_size=128,
                        fragment_scan_options=pads.ParquetFragmentScanOptions(
                            pre_buffer=False, use_buffered_stream=True, buffer_size=65536),
                        **kwargs)


def prepare(args):
    import tiktoken
    dest = Path(args.data_dir)
    if dest.exists():
        raise ValueError(f"{dest} already exists. Reuse it for training, or choose a new data directory.")
    targets = {"train": args.corpus_tokens, "val": args.val_tokens, "test": args.test_tokens}
    if min(targets.values()) < 2:
        raise ValueError("Every requested data split needs at least two tokens.")
    if args.shuffle_buffer < 0:
        raise ValueError("--shuffle-buffer cannot be negative; use 0 to disable it.")
    enc = tiktoken.get_encoding("gpt2")
    if args.source_jsonl:
        source = Path(args.source_jsonl)
        provenance = {"local_jsonl": str(source.resolve()), "sha256": sha_file(source)}

        def local_rows():
            with source.open(encoding="utf-8") as f:
                for line in f:
                    if line.strip():
                        yield json.loads(line)
        rows = local_rows()
    else:
        from huggingface_hub import HfApi
        revision = HfApi().dataset_info(args.dataset, revision=args.revision).sha
        provenance = {"dataset": args.dataset, "subset": args.subset, "revision": revision}
        rows = stream_parquet(args.dataset, name=args.subset, revision=revision)
        if args.shuffle_buffer > 0:
            rows = rows.shuffle(seed=args.data_seed, buffer_size=args.shuffle_buffer)
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp = Path(tempfile.mkdtemp(prefix=dest.name + ".preparing-", dir=dest.parent))
    counts = {k: 0 for k in targets}
    docs = {k: 0 for k in targets}
    # Keep exact duplicate keys on disk rather than growing a Python set in RAM.
    seen_path = temp / "seen.sqlite"
    seen = sqlite3.connect(seen_path)
    seen.execute("PRAGMA journal_mode=WAL")
    seen.execute("PRAGMA synchronous=NORMAL")
    seen.execute("PRAGMA cache_size=-4096")  # approximately 4 MiB page cache
    seen.execute("PRAGMA mmap_size=0")
    seen.execute("CREATE TABLE seen (key BLOB PRIMARY KEY) WITHOUT ROWID")
    duplicates, scanned = 0, 0
    handles = {k: (temp / f"{k}.bin").open("wb") for k in targets}
    last_log = time.monotonic()
    print(f"Preparing GPT-2 tokens in {temp}; source: {provenance}", flush=True)
    print(f"Low-memory preparation: text-only batches of 128, no Parquet pre-buffering, "
          f"shuffle buffer={args.shuffle_buffer}, disk-backed exact deduplication.", flush=True)
    try:
        for row in rows:
            scanned += 1
            if scanned % 4096 == 0:
                seen.commit()
            text = row.get("text")
            if not isinstance(text, str) or not text.strip():
                continue
            key, split = document_identity(text, args.data_seed)
            if seen.execute("INSERT OR IGNORE INTO seen VALUES (?)", (key,)).rowcount == 0:
                duplicates += 1
                continue
            if counts[split] >= targets[split]:
                continue
            tokens = enc.encode_ordinary(text) + [enc.eot_token]
            # A document belongs to one split even if its last tokens are trimmed.
            tokens = tokens[:targets[split] - counts[split]]
            handles[split].write(np.asarray(tokens, dtype="<u2").tobytes())
            counts[split] += len(tokens)
            docs[split] += 1
            if time.monotonic() - last_log > 15:
                memory = peak_ram_mb()
                print(f"tokens={counts}, documents={docs}, duplicates skipped={duplicates}" +
                      (f", peak RAM={memory:.0f} MiB" if memory is not None else ""), flush=True)
                last_log = time.monotonic()
            if all(counts[k] >= targets[k] for k in targets):
                break
        if counts != targets:
            raise ValueError(f"Source exhausted before the requested quotas: {counts}, wanted {targets}.")
        for f in handles.values():
            f.flush()
            os.fsync(f.fileno())
            f.close()
        seen.commit()
        seen.close()
        seen = None
        for suffix in ("", "-wal", "-shm"):
            Path(str(seen_path) + suffix).unlink(missing_ok=True)
        manifest = {"format_version": VERSION, "provenance": provenance,
                    "tokenizer": "gpt2", "vocab_size": enc.n_vocab, "eot_token": enc.eot_token,
                    "dtype": "<u2", "tokens": counts, "documents": docs,
                    "documents_scanned": scanned, "duplicates_skipped": duplicates,
                    "split_method": "seeded SHA256 of whitespace-normalized document text; 98/1/1",
                    "deduplication": "whitespace-normalized exact; no near-deduplication",
                    "data_seed": args.data_seed, "shuffle_buffer": args.shuffle_buffer,
                    "preparation_reader": "text-only; batch=128; pre_buffer=False; buffered_stream=True",
                    "packing": "EOT-separated documents; attention can cross EOT within a block",
                    "sha256": {k: sha_file(temp / f"{k}.bin") for k in targets}}
        atomic_json(temp / "manifest.json", manifest)
        os.replace(temp, dest)
        print(f"Prepared {dest}: {counts}. GPU training does not download/tokenize data.", flush=True)
    except BaseException:
        for f in handles.values():
            f.close()
        if seen is not None:
            seen.close()
        print(f"Preparation incomplete; temporary files remain at {temp}. They cannot be used for training.",
              file=sys.stderr, flush=True)
        raise


def read_manifest(data_dir, verify=True):
    root = Path(data_dir)
    meta = json.loads((root / "manifest.json").read_text())
    if meta["format_version"] != VERSION:
        raise ValueError("Unsupported dataset manifest version.")
    for split, n in meta["tokens"].items():
        path = root / f"{split}.bin"
        if path.stat().st_size != n * np.dtype(meta["dtype"]).itemsize:
            raise ValueError(f"Wrong file size: {path}")
        if verify and sha_file(path) != meta["sha256"][split]:
            raise ValueError(f"Data checksum mismatch: {path}")
    return meta


def open_split(data_dir, meta, split):
    return np.memmap(Path(data_dir) / f"{split}.bin", mode="r", dtype=meta["dtype"])


class BlockStream:
    """Seeded block permutation without replacement within each epoch.

    Position is derived from optimizer step, so resume and paired gates consume
    exactly the same batches without a mutable sampler state in the checkpoint.
    """
    def __init__(self, tokens, context, seed):
        self.tokens, self.context, self.seed = tokens, context, seed
        self.n = (len(tokens) - 1) // context
        if self.n < 1:
            raise ValueError("Training split is shorter than one context plus its target.")
        self.epoch, self.permutation = None, None

    def batch(self, step, sequences):
        pos, remaining, parts = step * sequences, sequences, []
        while remaining:
            epoch, offset = divmod(pos, self.n)
            if self.epoch != epoch:
                rng = np.random.default_rng(np.random.SeedSequence([1000 + self.seed, epoch]))
                self.permutation = rng.permutation(self.n)
                self.epoch = epoch
            take = min(remaining, self.n - offset)
            parts.append(self.permutation[offset:offset + take].copy())
            pos += take
            remaining -= take
        ix = np.concatenate(parts)[:, None] * self.context + np.arange(self.context + 1)[None]
        batch = np.asarray(self.tokens[ix], dtype=np.int32)
        return batch[:, :-1].copy(), batch[:, 1:].copy()


def load_jax(allow_cpu=False):
    global jax, jnp
    import jax
    import jax.numpy as jnp
    gpu = any(d.platform == "gpu" for d in jax.devices())
    if not gpu and not allow_cpu:
        raise RuntimeError("No JAX GPU found. Check your CUDA JAX install. Use --allow-cpu only for small checks.")
    return gpu


def rms(x, g=None):
    x = x.astype(jnp.float32)
    y = x * jax.lax.rsqrt(jnp.mean(x * x, -1, keepdims=True) + 1e-6)
    return y if g is None else y * g


def gate(x, c, kind):
    # Same depth/stretch definitions as the supplied script. Static specialization
    # avoids evaluating the unused blend/beta families on every training pass.
    base = x * jax.nn.sigmoid(x)
    negative = c * base if kind == 0 else x * jax.nn.sigmoid(x / c)
    return jnp.where(x >= 0, base, negative)


def initialize(cfg, seed):
    D, L, T, V = cfg["width"], cfg["layers"], cfg["context"], cfg["vocab_size"]
    H = D * cfg["hidden_mult"]
    k = jax.random.split(jax.random.PRNGKey(seed), 10)
    s = 0.9 / np.sqrt(D)
    n = lambda key, shape, std: std * jax.random.truncated_normal(key, -3, 3, shape)
    return {"emb": n(k[0], (V, D), 0.02), "pos": n(k[1], (T, D), 0.02),
            "wq": n(k[2], (L, D, D), s), "wk": n(k[3], (L, D, D), s),
            "wv": n(k[4], (L, D, D), s), "wo": n(k[5], (L, D, D), s),
            "wg": n(k[6], (L, H, D), s * cfg["gate_scale"]),
            "wu": n(k[7], (L, H, D), s * cfg["ud_scale"]),
            "wd": n(k[8], (L, D, H), s * cfg["ud_scale"]),
            "g1": jnp.ones((L, D)), "g2": jnp.ones((L, D)), "gf": jnp.ones((D,)),
            "unemb": n(k[9], (V, D), s)}


def make_engine(cfg, name):
    D, L, T, HEADS = cfg["width"], cfg["layers"], cfg["context"], cfg["heads"]
    DH = D // HEADS
    c, kind = VARIANTS[name]["c"], VARIANTS[name]["kind"]
    dtype = jnp.bfloat16 if cfg["precision"] == "bf16" else jnp.float32
    tree = jax.tree_util.tree_map

    def mm(a, b):
        return jnp.matmul(a.astype(dtype), b.astype(dtype), preferred_element_type=jnp.float32)

    def forward(p, x, silence=0, keep=False):
        h = p["emb"][x] + p["pos"][None]
        kept = []
        for l in range(L):
            q = rms(mm(h, p["wq"][l].T).reshape(-1, T, HEADS, DH))
            k = rms(mm(h, p["wk"][l].T).reshape(-1, T, HEADS, DH))
            v = mm(h, p["wv"][l].T).reshape(-1, T, HEADS, DH)
            a = jax.nn.dot_product_attention(q.astype(dtype), k.astype(dtype), v.astype(dtype),
                                             is_causal=True, implementation=cfg["attention"])
            a = mm(a.reshape(-1, T, D), p["wo"][l].T)
            h = h + rms(a, p["g1"][l])
            g, u = mm(h, p["wg"][l].T), mm(h, p["wu"][l].T)
            act = gate(g, c, kind) * u
            if silence == 1:
                act = jnp.where(g < 0, 0.0, act)
            if silence == 2:
                act = jnp.where(g >= 0, 0.0, act)
            out = mm(act, p["wd"][l].T)
            if keep:
                kept.append((h, g, u, out))
            h = h + rms(out, p["g2"][l])
        return rms(h, p["gf"]), kept

    def loss_fn(p, x, y, silence=0):
        h, _ = forward(p, x, silence)
        n, chunk = y.size, cfg["loss_chunk"]
        pad = (-n) % chunk
        hs = jnp.pad(h.reshape(-1, D), ((0, pad), (0, 0))).reshape(-1, chunk, D)
        ys = jnp.pad(y.reshape(-1), (0, pad)).reshape(-1, chunk)
        masks = (jnp.arange(n + pad) < n).reshape(-1, chunk)

        @jax.checkpoint
        def chunk_loss(hh, yy, mask):
            logits = mm(hh, p["unemb"].T)
            nll = jax.nn.logsumexp(logits, axis=-1) - jnp.take_along_axis(logits, yy[:, None], -1)[:, 0]
            return jnp.sum(jnp.where(mask, nll, 0.0))

        def body(total, inputs):
            return total + chunk_loss(*inputs), None
        total, _ = jax.lax.scan(body, jnp.float32(0), (hs, ys, masks))
        return total / n

    def step(p, m, v, xb, yb, t, lr):
        # Accumulate complete microbatch gradients in FP32, update AdamW once.
        def micro(carry, inputs):
            loss_total, gr_total = carry
            value, grad = jax.value_and_grad(loss_fn)(p, *inputs)
            return (loss_total + value, tree(jnp.add, gr_total, grad)), None
        (loss, gr), _ = jax.lax.scan(micro, (jnp.float32(0), tree(jnp.zeros_like, p)), (xb, yb))
        gr = tree(lambda g: g / cfg["accum"], gr)
        loss = loss / cfg["accum"]
        gnorm = jnp.sqrt(sum(jnp.sum(g * g) for g in gr.values()))
        if cfg["clip"] > 0:
            gr = tree(lambda g: g * jnp.minimum(1., cfg["clip"] / (gnorm + 1e-6)), gr)
        b1, b2 = 0.9, 0.95
        m = tree(lambda a, g: b1 * a + (1 - b1) * g, m, gr)
        v = tree(lambda a, g: b2 * a + (1 - b2) * g * g, v, gr)
        new = {}
        for key in p:
            upd = (m[key] / (1 - b1 ** t)) / (jnp.sqrt(v[key] / (1 - b2 ** t)) + 1e-8)
            new[key] = p[key] - lr * upd - (lr * cfg["wd"] * p[key] if key in DECAYED else 0.)
        return new, m, v, loss, gnorm

    def measure(p, EX, EY):
        # Low-cost per-layer diagnostics; matrix SVDs are a separate opt-in path.
        _, kept = forward(p, EX, keep=True)
        rows, Ps, Tus, Ts = [], [], [], []
        slope = jax.vmap(jax.vmap(jax.grad(lambda z: gate(z, c, kind))))
        cosf = lambda a, b: jnp.sum(a * b) / (jnp.linalg.norm(a) * jnp.linalg.norm(b) + 1e-12)
        for l in range(L):
            h, g, u, out = [z.reshape(-1, z.shape[-1]) for z in kept[l]]
            a = gate(g, c, kind)
            act = a * u
            op, cl = g >= 0, g < 0
            nop, ncl = jnp.maximum(jnp.sum(op), 1), jnp.maximum(jnp.sum(cl), 1)
            e = act * act
            # FP32 diagnostic projections, as opposed to BF16 training matmuls.
            w_open = jnp.where(op, act, 0.) @ p["wd"][l].T
            w_closed = jnp.where(cl, act, 0.) @ p["wd"][l].T
            tot = jnp.sum(out * out) + 1e-12
            wu, wdn = p["wu"][l], p["wd"][l]
            P = wdn @ wu
            mo = jnp.mean(jnp.where(op, a, 0.), 0)
            mc = jnp.mean(jnp.where(cl, a, 0.), 0)
            To, Tc = wdn @ (mo[:, None] * wu), wdn @ (mc[:, None] * wu)
            Tu = To + Tc
            Tg = wdn @ (jnp.mean(slope(g) * u, 0)[:, None] * p["wg"][l])
            Tfull = Tu + Tg
            rows.append({
                "input_rms": jnp.sqrt(jnp.mean(h * h)), "output_rms": jnp.sqrt(jnp.mean(out * out)),
                "norm_gain": jnp.sqrt(jnp.mean(p["g2"][l] ** 2)),
                "gate_mean": jnp.mean(g), "gate_std": jnp.std(g), "up_std": jnp.std(u),
                "closed_cell_share": jnp.mean(cl), "deep_closed_share": jnp.mean(g < SILU_MIN_AT),
                "share_below_own_gate_minimum": jnp.mean(g < (SILU_MIN_AT * c if kind == 1 else SILU_MIN_AT)),
                "share_abs_gate_below_0p1": jnp.mean(jnp.abs(a) < .1),
                "mean_abs_gate_open": jnp.sum(jnp.where(op, jnp.abs(a), 0.)) / nop,
                "mean_abs_gate_closed": jnp.sum(jnp.where(cl, jnp.abs(a), 0.)) / ncl,
                "mean_abs_act_open": jnp.sum(jnp.where(op, jnp.abs(act), 0.)) / nop,
                "mean_abs_act_closed": jnp.sum(jnp.where(cl, jnp.abs(act), 0.)) / ncl,
                "energy_per_open_cell": jnp.sum(jnp.where(op, e, 0.)) / nop,
                "energy_per_closed_cell": jnp.sum(jnp.where(cl, e, 0.)) / ncl,
                "closed_energy_share": jnp.sum(jnp.where(cl, e, 0.)) / (jnp.sum(e) + 1e-12),
                "write_open_rms": jnp.sqrt(jnp.mean(w_open * w_open)),
                "write_closed_rms": jnp.sqrt(jnp.mean(w_closed * w_closed)),
                "write_open_energy_share": jnp.sum(w_open * w_open) / tot,
                "write_closed_energy_share": jnp.sum(w_closed * w_closed) / tot,
                "cos_P_T": cosf(P, Tfull), "norm_Tgate_over_Tup": jnp.linalg.norm(Tg) / (jnp.linalg.norm(Tu) + 1e-12),
                "cos_P_Tup": cosf(P, Tu), "cos_P_Topen": cosf(P, To), "cos_P_Tclosed": cosf(P, Tc),
                "norm_Tclosed_over_Topen": jnp.linalg.norm(Tc) / (jnp.linalg.norm(To) + 1e-12),
                "norm_P": jnp.linalg.norm(P), "share_neurons_negative_mean_gate": jnp.mean((mo + mc) < 0),
                "gate_weight_size": jnp.median(jnp.linalg.norm(p["wg"][l], axis=1)),
                "up_weight_size": jnp.median(jnp.linalg.norm(wu, axis=1)),
                "down_weight_size": jnp.median(jnp.linalg.norm(wdn, axis=0))})
            Ps.append(P)
            Tus.append(Tu)
            Ts.append(Tfull)
        stats = {k: jnp.stack([r[k] for r in rows]) for k in rows[0]}
        losses = jnp.stack([loss_fn(p, EX, EY, s) for s in (0, 1, 2)])
        return stats, jnp.stack(Ps), jnp.stack(Tus), jnp.stack(Ts), losses

    return SimpleNamespace(step=jax.jit(step, donate_argnums=(0, 1, 2)),
                           loss=jax.jit(loss_fn), measure=jax.jit(measure), forward=forward,
                           raw_loss=loss_fn)


def spectral_metrics(Ps, Tus, Ts, initial):
    def cosine(a, b):
        return float(np.sum(a * b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))
    def overlap(a, b, k):
        return float(np.linalg.svd(a[:, :k].T @ b[:, :k], compute_uv=False).mean())
    dec = [np.linalg.svd(p) for p in Ps]
    U, V, sv = [d[0] for d in dec], [d[2].T for d in dec], [d[1] for d in dec]
    weights = [s*s / (np.sum(s*s) + 1e-30) for s in sv]
    result = {"cos_P_vs_start": [cosine(a, b) for a, b in zip(Ps, initial)],
              "top5_share_of_P_squared_size": [float(w[:5].sum()) for w in weights],
              "effective_rank_P": [float(np.exp(-np.sum(w * np.log(w + 1e-30)))) for w in weights]}
    other = {"Tup": [np.linalg.svd(t)[0] for t in Tus], "T": [np.linalg.svd(t)[0] for t in Ts]}
    for k in (5, 10):
        if k >= Ps.shape[-1]:
            continue
        result[f"adjacent_overlap_P_top{k}_left"] = [overlap(a, b, k) for a, b in zip(U, U[1:])]
        result[f"adjacent_overlap_P_top{k}_right"] = [overlap(a, b, k) for a, b in zip(V, V[1:])]
        for name, us in other.items():
            result[f"adjacent_overlap_{name}_top{k}_left"] = [overlap(a, b, k) for a, b in zip(us, us[1:])]
            if name == "T":
                result[f"within_layer_overlap_P_T_top{k}_left"] = [overlap(a, b, k) for a, b in zip(U, us)]
    return result


def evaluate(engine, p, tokens, cfg, max_tokens=None):
    T, B = cfg["context"], cfg["eval_batch"]
    nblocks = (len(tokens) - 1) // T
    if max_tokens is not None:
        nblocks = min(nblocks, max_tokens // T)
    if nblocks < 1:
        raise ValueError("Evaluation data/token limit is shorter than one context.")
    total, counted = 0., 0
    for start in range(0, nblocks, B):
        n = min(B, nblocks - start)
        ix = np.arange(start, start + n)[:, None] * T + np.arange(T + 1)[None]
        block = np.asarray(tokens[ix], dtype=np.int32)
        total += float(engine.loss(p, jnp.array(block[:, :-1]), jnp.array(block[:, 1:]))) * n * T
        counted += n * T
    return total / counted, counted


def learning_rate(cfg, step):
    tokens = step * cfg["tokens_per_step"]
    warm = cfg["warmup_tokens"]
    factor = min(1., tokens / max(warm, 1))
    if cfg["schedule"] == "cosine" and tokens > warm:
        span = cfg["actual_train_tokens"] - warm
        progress = min(1., (tokens - warm) / max(1, span))
        factor = cfg["min_lr_ratio"] + (1 - cfg["min_lr_ratio"]) * .5 * (1 + math.cos(math.pi * progress))
    return cfg["lr"] * factor


def build_config(args, meta, gpu):
    names, seeds = csv_values(args.conditions), csv_values(args.seeds, int)
    if any(n not in VARIANTS for n in names):
        raise ValueError(f"Conditions must be chosen from {list(VARIANTS)}")
    if any(s < 0 or s >= 2**32 for s in seeds):
        raise ValueError("Seeds must be integers in [0, 2**32).")
    keys = ("width", "layers", "hidden_mult", "heads", "context", "micro_batch", "accum", "lr", "wd",
            "warmup_tokens", "schedule", "min_lr_ratio", "ud_scale", "gate_scale", "clip", "train_tokens",
            "eval_every", "eval_tokens", "eval_batch", "diag_every", "diag_seqs", "spectral_every", "loss_chunk")
    cfg = {k: getattr(args, k) for k in keys}
    for k in ("width", "layers", "hidden_mult", "heads", "context", "micro_batch", "accum", "train_tokens",
              "eval_every", "eval_tokens", "eval_batch", "diag_seqs", "loss_chunk"):
        if cfg[k] <= 0:
            raise ValueError(f"--{k.replace('_', '-')} must be positive.")
    if cfg["width"] % cfg["heads"]:
        raise ValueError("Width must be divisible by heads.")
    if cfg["eval_tokens"] < cfg["context"]:
        raise ValueError("--eval-tokens must be at least one context.")
    if min(cfg["diag_every"], cfg["spectral_every"], cfg["warmup_tokens"], cfg["clip"], cfg["wd"]) < 0:
        raise ValueError("Diagnostic intervals, warmup, clipping and weight decay cannot be negative.")
    if not 0 <= cfg["min_lr_ratio"] <= 1 or cfg["lr"] <= 0:
        raise ValueError("Invalid learning rate or minimum ratio.")
    cfg["precision"] = ("bf16" if gpu else "fp32") if args.precision == "auto" else args.precision
    cfg["attention"] = ("cudnn" if gpu and cfg["precision"] == "bf16" else "xla") if args.attention == "auto" else args.attention
    if cfg["attention"] == "cudnn" and (not gpu or cfg["precision"] != "bf16"):
        raise ValueError("This script's cuDNN path requires an NVIDIA GPU and BF16. Use --attention xla otherwise.")
    cfg["tokens_per_step"] = cfg["context"] * cfg["micro_batch"] * cfg["accum"]
    cfg["steps"] = math.ceil(cfg["train_tokens"] / cfg["tokens_per_step"])
    cfg["actual_train_tokens"] = cfg["steps"] * cfg["tokens_per_step"]
    if cfg["warmup_tokens"] >= cfg["actual_train_tokens"]:
        raise ValueError("Warmup must be shorter than the training horizon.")
    cfg.update({"format_version": VERSION, "conditions": names, "seeds": seeds,
                "vocab_size": meta["vocab_size"], "data_manifest": meta,
                "data_fingerprint": digest(meta), "source_sha256": sha_file(__file__),
                "jax_version": jax.__version__, "numpy_version": np.__version__})
    return cfg


def checkpoint_name(out, name, seed):
    return Path(out) / "checkpoints" / f"{name}_seed{seed}.pkl"


def write_results(out, name, seed, rows):
    path = Path(out) / "metrics" / f"{name}_seed{seed}.jsonl"
    payload = "".join(json.dumps(r, allow_nan=False) + "\n" for r in rows).encode()
    atomic_bytes(path, payload)
    combined = b"".join(p.read_bytes() for p in sorted((Path(out) / "metrics").glob("*.jsonl")))
    atomic_bytes(Path(out) / "results.jsonl", combined)


def save_checkpoint(out, cfg, name, seed, p, m, v, state):
    host = jax.tree_util.tree_map(np.asarray, {"params": p, "mom": m, "vel": v})
    payload = {**state, **host, "config_hash": digest(cfg), "name": name, "seed": seed}
    atomic_bytes(checkpoint_name(out, name, seed), pickle.dumps(payload, protocol=4))
    # Checkpoint commits first; its rows are authoritative if a crash splits these writes.
    write_results(out, name, seed, state["rows"])


def load_checkpoint(path, cfg):
    with open(path, "rb") as f:
        state = pickle.load(f)
    if state["config_hash"] != digest(cfg):
        raise ValueError(f"Checkpoint/configuration mismatch: {path}")
    return state


def initial_maps(p):
    return np.asarray(p["wd"]) @ np.asarray(p["wu"])


def record(engine, p, cfg, name, seed, state, val, train_data, final=False):
    step = state["step"]
    loss, n = evaluate(engine, p, val, cfg, None if final else cfg["eval_tokens"])
    trloss, trn = evaluate(engine, p, train_data, cfg, min(cfg["eval_tokens"], 65536))
    variant = VARIANTS[name]
    row = {"name": name, **variant, "seed": seed, "step": step,
           "tokens_seen": step * cfg["tokens_per_step"], "width": cfg["width"], "n_layers": cfg["layers"],
           "context": cfg["context"], "lr": cfg["lr"], "lr_current": learning_rate(cfg, max(1, step)),
           "wd": cfg["wd"], "ud_scale": cfg["ud_scale"], "gate_scale": cfg["gate_scale"],
           "schedule": cfg["schedule"], "precision": cfg["precision"], "attention": cfg["attention"],
           "gate_min_value": SILU_MIN * variant["c"],
           "gate_min_at": SILU_MIN_AT * (variant["c"] if variant["kind"] == 1 else 1),
           "train_loss_avg_since_last_checkpoint": state["loss_sum"] / state["loss_count"] if state["loss_count"] else None,
           "train_probe_loss": trloss, "train_probe_tokens": trn,
           "val_loss": loss, "val_tokens": n, "val_loss_full": loss if n == (len(val)-1)//cfg["context"]*cfg["context"] else None,
           "val_perplexity": math.exp(min(loss, 700)), "final": final,
           "train_seconds": state["train_seconds"], "compile_seconds": state["compile_seconds"],
           "tokens_per_second_training": step * cfg["tokens_per_step"] / state["train_seconds"] if state["train_seconds"] else None,
           "last_grad_norm": state.get("last_grad_norm"), "layers": {}}
    diag = cfg["diag_every"] > 0 and (step == 0 or final or step % cfg["diag_every"] == 0)
    spectral = cfg["spectral_every"] > 0 and (step == 0 or final or step % cfg["spectral_every"] == 0)
    if diag or spectral:
        T = cfg["context"]
        nb = min(cfg["diag_seqs"], (len(val)-1)//T)
        block = np.asarray(val[:nb*T+1], dtype=np.int32)
        x, y = jnp.array(block[:-1].reshape(nb, T)), jnp.array(block[1:].reshape(nb, T))
        st, Ps, Tus, Ts, losses = jax.device_get(engine.measure(p, x, y))
        row["layers"] = {k: [float(t) for t in v] for k, v in st.items()}
        row.update({"diag_loss": float(losses[0]), "val_loss_closed_silenced": float(losses[1]),
                    "val_loss_open_silenced": float(losses[2]), "diag_tokens": nb*T,
                    "closed_silencing_loss_delta": float(losses[1]-losses[0]),
                    "open_silencing_loss_delta": float(losses[2]-losses[0])})
        if spectral:
            row.update(spectral_metrics(np.asarray(Ps, np.float64), np.asarray(Tus, np.float64),
                                        np.asarray(Ts, np.float64), state["initial_maps"]))
    if not math.isfinite(loss) or not math.isfinite(trloss):
        raise FloatingPointError(f"Non-finite evaluation loss in {name}, seed {seed}, step {step}.")
    state["rows"].append(row)
    state["loss_sum"], state["loss_count"] = 0., 0
    print(f"{name:12s} seed={seed} step={step:6d} tokens={row['tokens_seen']:,} "
          f"val={loss:.6f} train_probe={trloss:.6f}" + (" FINAL" if final else ""), flush=True)


def compile_step(engine, p, m, v, xb, yb, cfg):
    t0 = time.perf_counter()
    fn = engine.step.lower(p, m, v, xb, yb, jnp.int32(1), jnp.float32(cfg["lr"])).compile()
    return fn, time.perf_counter() - t0


def train(args):
    gpu = load_jax(args.allow_cpu)
    meta = read_manifest(args.data_dir)
    cfg = build_config(args, meta, gpu)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    config_path = out / "config.json"
    if config_path.exists():
        existing = json.loads(config_path.read_text())
        if cfg != existing:
            changed = [k for k in set(cfg) | set(existing) if cfg.get(k) != existing.get(k)]
            raise ValueError(f"Existing run settings differ: {changed}. Use the original command or a new --out.")
    else:
        if any(out.iterdir()):
            raise ValueError("Output directory is nonempty but has no config.json; choose a fresh directory.")
        atomic_json(config_path, cfg)
    train_data, val = open_split(args.data_dir, meta, "train"), open_split(args.data_dir, meta, "val")
    if min(len(train_data), len(val)) <= cfg["context"]:
        raise ValueError("Data splits must exceed context length.")
    print(f"Devices: {jax.devices()}; {cfg['precision']}, attention={cfg['attention']}", flush=True)
    total_runs = len(cfg["seeds"]) * len(cfg["conditions"])
    print(f"{total_runs} runs; {cfg['steps']:,} updates and {cfg['actual_train_tokens']:,} tokens/run; "
          f"{total_runs*cfg['actual_train_tokens']:,} tokens total. Rounded up to full optimizer steps.", flush=True)
    if cfg["actual_train_tokens"] > (len(train_data)-1)//cfg["context"]*cfg["context"]:
        print("NOTE: Each run will revisit the corpus with a new block permutation after each epoch.", flush=True)
    stop = {"requested": False}
    def request_stop(signum, frame):
        stop["requested"] = True
        print("Stop requested; saving after the current operation finishes.", flush=True)
    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    invocation_start, invocation_steps = time.monotonic(), 0
    deadline = invocation_start + args.max_hours*3600 if args.max_hours else float("inf")
    for seed in cfg["seeds"]:
        for name in cfg["conditions"]:
            path = checkpoint_name(out, name, seed)
            if path.exists():
                state = load_checkpoint(path, cfg)
                write_results(out, name, seed, state["rows"])
                if state["complete"]:
                    print(f"Skipping completed {name}, seed {seed}.", flush=True)
                    del state
                    continue
                p, m, v = [jax.tree_util.tree_map(jnp.asarray, state.pop(k)) for k in ("params", "mom", "vel")]
                print(f"Resuming {name}, seed {seed}, step {state['step']}.", flush=True)
            else:
                p = initialize(cfg, seed)
                m, v = [jax.tree_util.tree_map(jnp.zeros_like, p) for _ in range(2)]
                state = {"step": 0, "complete": False, "rows": [], "loss_sum": 0., "loss_count": 0,
                         "train_seconds": 0., "compile_seconds": 0., "initial_maps": initial_maps(p)}
                print(f"Starting {name}, seed {seed}, {sum(a.size for a in p.values()):,} parameters.", flush=True)
            engine = make_engine(cfg, name)
            if not state["rows"]:
                record(engine, p, cfg, name, seed, state, val, train_data)
                save_checkpoint(out, cfg, name, seed, p, m, v, state)
            if stop["requested"] or time.monotonic() >= deadline:
                save_checkpoint(out, cfg, name, seed, p, m, v, state)
                return
            stream = BlockStream(train_data, cfg["context"], seed)
            def get_batch(t):
                x, y = stream.batch(t, cfg["micro_batch"] * cfg["accum"])
                shape = (cfg["accum"], cfg["micro_batch"], cfg["context"])
                return jnp.array(x.reshape(shape)), jnp.array(y.reshape(shape))
            xb, yb = get_batch(state["step"])
            step_fn, seconds = compile_step(engine, p, m, v, xb, yb, cfg)
            state["compile_seconds"] += seconds
            print(f"Training step compiled in {seconds:.1f}s (compile does not update weights).", flush=True)
            for t in range(state["step"] + 1, cfg["steps"] + 1):
                started = time.perf_counter()
                if t != state["step"] + 1:  # state.step is updated below; explicit batch fetch follows instead
                    raise AssertionError("Unexpected optimizer step sequence")
                xb, yb = get_batch(t-1)
                p, m, v, value, grad_norm = step_fn(p, m, v, xb, yb, jnp.int32(t), jnp.float32(learning_rate(cfg, t)))
                value, grad_norm = float(value), float(grad_norm)
                state["train_seconds"] += time.perf_counter() - started
                if not math.isfinite(value) or not math.isfinite(grad_norm):
                    raise FloatingPointError(f"Non-finite training update: {name}, seed={seed}, step={t}. Last saved state retained.")
                state["step"] = t
                state["last_grad_norm"] = grad_norm
                state["loss_sum"] += value
                state["loss_count"] += 1
                invocation_steps += 1
                final = t == cfg["steps"]
                due = final or t % cfg["eval_every"] == 0 or (cfg["diag_every"] > 0 and t % cfg["diag_every"] == 0) or (cfg["spectral_every"] > 0 and t % cfg["spectral_every"] == 0)
                if due:
                    record(engine, p, cfg, name, seed, state, val, train_data, final)
                state["complete"] = final
                stopping = stop["requested"] or time.monotonic() >= deadline or (args.stop_after_steps and invocation_steps >= args.stop_after_steps)
                if due or t % args.save_every == 0 or stopping:
                    save_checkpoint(out, cfg, name, seed, p, m, v, state)
                if t % args.log_every == 0:
                    speed = t * cfg["tokens_per_step"] / state["train_seconds"]
                    print(f"  {name} s{seed}: {t}/{cfg['steps']} loss={value:.5f}, "
                          f"{speed:,.0f} train tokens/s, remaining this run ≈ "
                          f"{(cfg['steps']-t)*cfg['tokens_per_step']/speed/3600:.2f} train hours", flush=True)
                if stopping:
                    print("Saved. Rerun the identical training command to continue.", flush=True)
                    return
            del engine, step_fn, p, m, v, state
            jax.clear_caches()
            gc.collect()
    summarize(args)


def benchmark(args):
    gpu = load_jax(args.allow_cpu)
    meta = read_manifest(args.data_dir)
    cfg = build_config(args, meta, gpu)
    tokens = open_split(args.data_dir, meta, "train")
    print(f"Benchmarking disposable models on {jax.devices()}; no experiment checkpoints are written.", flush=True)
    rates = []
    for name in cfg["conditions"]:
        p = initialize(cfg, cfg["seeds"][0])
        m, v = [jax.tree_util.tree_map(jnp.zeros_like, p) for _ in range(2)]
        engine = make_engine(cfg, name)
        stream = BlockStream(tokens, cfg["context"], cfg["seeds"][0])
        def batch(t):
            x, y = stream.batch(t, cfg["micro_batch"]*cfg["accum"])
            shape = (cfg["accum"], cfg["micro_batch"], cfg["context"])
            return jnp.array(x.reshape(shape)), jnp.array(y.reshape(shape))
        x, y = batch(0)
        fn, compile_seconds = compile_step(engine, p, m, v, x, y, cfg)
        elapsed = 0.
        for t in range(1, args.benchmark_warmup + args.benchmark_steps + 1):
            start = time.perf_counter()
            x, y = batch(t-1)
            p, m, v, loss, norm = fn(p, m, v, x, y, jnp.int32(t), jnp.float32(learning_rate(cfg, t)))
            loss, norm = float(loss), float(norm)
            if not math.isfinite(loss) or not math.isfinite(norm):
                raise FloatingPointError("Benchmark produced non-finite values.")
            if t > args.benchmark_warmup:
                elapsed += time.perf_counter() - start
        rate = args.benchmark_steps * cfg["tokens_per_step"] / elapsed
        rates.append(rate)
        print(f"{name}: {rate:,.0f} tokens/s, compile={compile_seconds:.1f}s, "
              f"≈{cfg['actual_train_tokens']/rate/3600:.2f} train hours/run.", flush=True)
        del p, m, v, fn, engine
        jax.clear_caches()
        gc.collect()
    hours = len(cfg["seeds"]) * sum(cfg["actual_train_tokens"]/r/3600 for r in rates)
    print(f"All {len(rates)*len(cfg['seeds'])} runs: ≈{hours:.1f} training hours; "
          "add compilation, evaluation, diagnostics and checkpoint I/O. This is an estimate, not a time cap.", flush=True)


def summarize(args):
    root = Path(args.out)
    cfg = json.loads((root / "config.json").read_text())
    path = root / "results.jsonl"
    rows = [json.loads(l) for l in path.read_text().splitlines()] if path.exists() else []
    finals = {(r["name"], r["seed"]): r for r in rows if r["final"]}
    print("\nFINAL ENDPOINT validation loss (not a last-three-checkpoint average):", flush=True)
    summary = []
    for name in cfg["conditions"]:
        values = [r["val_loss"] for (n, s), r in finals.items() if n == name]
        pairs = [{"seed": s, "delta_nats": r["val_loss"] - finals[("standard", s)]["val_loss"]}
                 for (n, s), r in finals.items() if n == name and ("standard", s) in finals]
        diffs = np.array([p["delta_nats"] for p in pairs])
        row = {"name": name, "completed_seeds": len(values), "planned_seeds": len(cfg["seeds"]),
               "val_loss_mean": float(np.mean(values)) if values else None,
               "val_loss_sd": float(np.std(values, ddof=1)) if len(values)>1 else None,
               "paired_differences": pairs, "paired_delta_mean": float(diffs.mean()) if len(diffs) else None,
               "paired_delta_sd": float(diffs.std(ddof=1)) if len(diffs)>1 else None,
               "lower_in": int((diffs < 0).sum()), "pairs": len(pairs)}
        summary.append(row)
        print(json.dumps(row), flush=True)
    atomic_json(root / "summary.json", {"metric": "final validation cross-entropy, nats/token",
                                         "actual_tokens_per_run": cfg["actual_train_tokens"], "results": summary})


def final_test(args):
    gpu = load_jax(args.allow_cpu)
    root = Path(args.out)
    cfg = json.loads((root / "config.json").read_text())
    meta = read_manifest(args.data_dir)
    if digest(meta) != cfg["data_fingerprint"]:
        raise ValueError("Test data do not match the training data manifest.")
    if cfg["attention"] == "cudnn" and not gpu:
        raise ValueError("This run used cuDNN; evaluate on the same GPU backend.")
    if cfg["source_sha256"] != sha_file(__file__) or cfg["jax_version"] != jax.__version__:
        raise ValueError("Use the same script and JAX version as training for final evaluation.")
    result_path = root / "test_results.json"
    if result_path.exists():
        print(result_path.read_text())
        return
    for seed in cfg["seeds"]:
        for name in cfg["conditions"]:
            path = checkpoint_name(root, name, seed)
            if not path.exists() or not load_checkpoint(path, cfg)["complete"]:
                raise ValueError("Finish all planned runs before inspecting the test set.")
    tokens = open_split(args.data_dir, meta, "test")
    rows = []
    for seed in cfg["seeds"]:
        for name in cfg["conditions"]:
            state = load_checkpoint(checkpoint_name(root, name, seed), cfg)
            p = jax.tree_util.tree_map(jnp.asarray, state["params"])
            del state
            engine = make_engine(cfg, name)
            value, n = evaluate(engine, p, tokens, cfg)
            row = {"name": name, "seed": seed, "test_loss": value, "test_tokens": n,
                   "test_perplexity": math.exp(min(value, 700))}
            rows.append(row)
            print(json.dumps(row), flush=True)
            del p, engine
            jax.clear_caches()
            gc.collect()
    std = {r["seed"]: r["test_loss"] for r in rows if r["name"] == "standard"}
    for row in rows:
        row["delta_vs_standard"] = row["test_loss"] - std[row["seed"]] if row["seed"] in std else None
    atomic_json(result_path, {"config_hash": digest(cfg), "results": rows})


def parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare", help="Stream and tokenize on CPU; no JAX import or GPU use")
    p.add_argument("--data-dir", default="fineweb_tokens")
    p.add_argument("--dataset", default="HuggingFaceFW/fineweb-edu")
    p.add_argument("--subset", default="sample-10BT")
    p.add_argument("--revision", default="main", help="Resolved and recorded as an immutable commit SHA")
    p.add_argument("--source-jsonl", help="Alternative local UTF-8 JSONL, one document with a text field per line")
    p.add_argument("--corpus-tokens", type=int, default=300_000_000)
    p.add_argument("--val-tokens", type=int, default=2_000_000)
    p.add_argument("--test-tokens", type=int, default=2_000_000)
    p.add_argument("--data-seed", type=int, default=1729)
    p.add_argument("--shuffle-buffer", type=int, default=100,
                   help="Documents buffered for streaming shuffle; 0 disables, default 100 to limit RAM")
    for name in ("train", "benchmark"):
        p = sub.add_parser(name)
        p.add_argument("--data-dir", default="fineweb_tokens")
        p.add_argument("--conditions", default=",".join(VARIANTS))
        p.add_argument("--seeds", default="1,2,3")
        p.add_argument("--width", type=int, default=256)
        p.add_argument("--layers", type=int, default=6)
        p.add_argument("--hidden-mult", type=int, default=4)
        p.add_argument("--heads", type=int, default=4)
        p.add_argument("--context", type=int, default=512)
        p.add_argument("--micro-batch", type=int, default=4)
        p.add_argument("--accum", type=int, default=16, help="Gradient accumulation; default effective batch 64 sequences")
        p.add_argument("--train-tokens", type=int, default=200_000_000, help="PER RUN; rounded up to a full update")
        p.add_argument("--lr", type=float, default=1e-3)
        p.add_argument("--wd", type=float, default=.1)
        p.add_argument("--warmup-tokens", type=int, default=2_000_000)
        p.add_argument("--schedule", choices=("constant", "cosine"), default="cosine")
        p.add_argument("--min-lr-ratio", type=float, default=.1)
        p.add_argument("--ud-scale", type=float, default=.3)
        p.add_argument("--gate-scale", type=float, default=1.)
        p.add_argument("--clip", type=float, default=1., help="Global gradient norm clip; 0 disables")
        p.add_argument("--precision", choices=("auto", "bf16", "fp32"), default="auto")
        p.add_argument("--attention", choices=("auto", "cudnn", "xla"), default="auto")
        p.add_argument("--loss-chunk", type=int, default=256, help="Token chunk for memory-efficient output cross-entropy")
        p.add_argument("--eval-every", type=int, default=500, help="Optimizer steps; final evaluation always runs")
        p.add_argument("--eval-tokens", type=int, default=262144, help="Fixed validation prefix between final full evaluations")
        p.add_argument("--eval-batch", type=int, default=4)
        p.add_argument("--diag-every", type=int, default=2000, help="Activation/silencing diagnostics; 0 disables")
        p.add_argument("--diag-seqs", type=int, default=4)
        p.add_argument("--spectral-every", type=int, default=0, help="Full original SVD diagnostics; 0 disables")
        p.add_argument("--allow-cpu", action="store_true", help="For tiny local smoke tests only")
        if name == "train":
            p.add_argument("--out", default="fw_run")
            p.add_argument("--save-every", type=int, default=200)
            p.add_argument("--log-every", type=int, default=100)
            p.add_argument("--max-hours", type=float, default=0, help="Graceful invocation wall-time limit, 0 unlimited; current operation may overrun")
            p.add_argument("--stop-after-steps", type=int, default=0, help="Pause after this many additional updates across runs; horizon stays fixed")
        else:
            p.add_argument("--benchmark-steps", type=int, default=20)
            p.add_argument("--benchmark-warmup", type=int, default=3)
    p = sub.add_parser("summarize")
    p.add_argument("--out", default="fw_run")
    p = sub.add_parser("test", help="Evaluate reserved test set only after all runs finish")
    p.add_argument("--data-dir", default="fineweb_tokens")
    p.add_argument("--out", default="fw_run")
    p.add_argument("--allow-cpu", action="store_true")
    return ap


def main():
    args = parser().parse_args()
    if args.command == "train" and (args.save_every <= 0 or args.log_every <= 0 or args.max_hours < 0 or args.stop_after_steps < 0):
        raise ValueError("Save/log intervals must be positive; stopping limits cannot be negative.")
    if args.command == "benchmark" and (args.benchmark_steps < 1 or args.benchmark_warmup < 0):
        raise ValueError("Benchmark needs positive timed steps and nonnegative warmup.")
    {"prepare": prepare, "train": train, "benchmark": benchmark,
     "summarize": summarize, "test": final_test}[args.command](args)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, RuntimeError, FloatingPointError) as e:
        sys.exit(f"ERROR: {e}")
