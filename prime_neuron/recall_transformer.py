"""Small MLX decoder references for event-level recall.

Each record is a concatenation of learned key and per-field value embeddings.
The query uses the same key table and a learned field embedding in the payload
slots. Only its final logits receive supervision. All positions use causal
self-attention with fixed linear distance biases, RMSNorm and SwiGLU blocks.
"""

import argparse
import csv
from dataclasses import asdict, dataclass, replace
from functools import partial
import json
from pathlib import Path
from time import perf_counter

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten
import numpy as np

from .recall_data import K, F, V, BATCH, STEPS, SEEDS, training, validation


@dataclass(frozen=True)
class Config:
    name: str
    width: int
    value_dim: int
    slopes: tuple
    depth: int
    ff: int
    lr: float

    @property
    def key_dim(self):
        return self.width - F * self.value_dim

    @property
    def params(self):
        d = self.width
        embeddings = K * self.key_dim + (V + F) * F * self.value_dim
        per_layer = 4 * d * d + 3 * d * self.ff + 2 * d + len(self.slopes)
        return embeddings + self.depth * per_layer + d + d * V

    def forward_flops(self, t):
        """Estimate one sequence at full length, counting masked pairs.

        Charge 2 FLOPs per multiply-add, 1 per scalar op including exp
        and reciprocal square root. Charge the linear position bias once
        per head and key per sequence. Ignore indexing and comparisons.
        """
        d, f, h = self.width, self.ff, len(self.slopes)
        rmsnorm = 4 * d + 2
        residuals = 2 * d
        projections = 8 * d * d  # QKV and output
        mlp = 6 * d * f + 6 * f  # up, gate, down and SwiGLU
        attention = 4 * t * d + h * (6 * t - 1)  # QK, AV, scale, bias and softmax
        block = t * (2 * rmsnorm + residuals + projections + mlp + attention) + h * t
        return self.depth * block + rmsnorm + 2 * d * V


CONFIGS = (
    Config("transformer32", 32, 6, (0.0625, 0.125, 0.25, 0.5), 2, 64, 0.005),
    Config("transformer10", 10, 2, (0.25,), 1, 21, 0.01),
)
# Vary the fixed slope alone in the 1,191-parameter model. At slope zero
# its single-layer query logits are invariant to permutations of the records.
RECENCY_CONTROLS = (
    replace(CONFIGS[1], name="transformer10flat", slopes=(0.0,)),
    replace(CONFIGS[1], name="transformer10weak", slopes=(0.0625,)),
)
MILESTONES = (16, 64, 256, 1024, STEPS)


class Layer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.norm1 = nn.RMSNorm(cfg.width)
        self.qkv = nn.Linear(cfg.width, 3 * cfg.width, bias=False)
        self.out = nn.Linear(cfg.width, cfg.width, bias=False)
        self.norm2 = nn.RMSNorm(cfg.width)
        self.up = nn.Linear(cfg.width, 2 * cfg.ff, bias=False)
        self.down = nn.Linear(cfg.ff, cfg.width, bias=False)
        self.slopes = mx.array(cfg.slopes).reshape(1, -1, 1, 1)
        self.freeze(keys=["slopes"], recurse=False)

    def __call__(self, h):
        b, t, d = h.shape
        heads = self.slopes.shape[1]
        dim = d // heads
        qkv = self.qkv(self.norm1(h)).reshape(b, t, 3 * heads, dim)
        q, k, v = mx.split(qkv.transpose(0, 2, 1, 3), 3, axis=1)
        # Subtracting the query index adds a row constant with no effect on softmax.
        pos = mx.arange(t)
        mask = mx.where(pos[None, :] <= pos[:, None], self.slopes * pos, -mx.inf)
        attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=dim**-0.5, mask=mask)
        h = h + self.out(attn.transpose(0, 2, 1, 3).reshape(b, t, d))
        gate, val = mx.split(self.up(self.norm2(h)), 2, axis=-1)
        return h + self.down(nn.silu(gate) * val)


class Decoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        if cfg.params >= 1_000_000 or cfg.key_dim < 1 or cfg.width % len(cfg.slopes):
            raise ValueError("Invalid configuration")
        self.key_emb = nn.Embedding(K, cfg.key_dim)
        self.val_emb = [nn.Embedding(V, cfg.value_dim) for _ in range(F)]
        self.field = nn.Embedding(F, F * cfg.value_dim)
        for emb in [self.key_emb, *self.val_emb, self.field]:
            emb.weight = mx.random.normal(emb.weight.shape) * 0.25
        self.layers = [Layer(cfg) for _ in range(cfg.depth)]
        self.norm = nn.RMSNorm(cfg.width)
        self.classifier = nn.Linear(cfg.width, V, bias=False)
        check_size(self, cfg)

    def hidden(self, x):
        key = self.key_emb(x[:, :, 0])
        payload = mx.concatenate(
            [layer(x[:, :-1, 1 + i]) for i, layer in enumerate(self.val_emb)], axis=-1
        )
        query = self.field(x[:, -1:, 1])
        h = mx.concatenate((key, mx.concatenate((payload, query), axis=1)), axis=-1)
        for block in self.layers:
            h = block(h)
        return h

    def __call__(self, x):
        return self.classifier(self.norm(self.hidden(x)[:, -1]))


def check_size(model, cfg):
    actual = sum(p.size for _, p in tree_flatten(model.parameters()))
    if actual != cfg.params or actual >= 1_000_000:
        raise ValueError(f"Invalid parameter count {actual}")
    return actual


def make_step(model, cfg):
    warm = round(0.05 * STEPS)
    sched = optim.join_schedules(
        [
            optim.linear_schedule(0.05 * cfg.lr, cfg.lr, warm),
            optim.cosine_decay(cfg.lr, STEPS - warm - 1, end=0.1 * cfg.lr),
        ],
        [warm],
    )
    opt = optim.AdamW(sched, betas=[0.9, 0.95], weight_decay=0.03, bias_correction=True)
    opt.init(model.trainable_parameters())

    def loss(m, x, y):
        return nn.losses.cross_entropy(m(x), y, reduction="mean")

    grad = nn.value_and_grad(model, loss)
    state = [model.state, opt.state]

    @partial(mx.compile, inputs=state, outputs=state)
    def step(x, y):
        ce, g = grad(model, x, y)
        clipped, _ = optim.clip_grad_norm(g, 1.0)
        opt.update(model, clipped)
        return ce

    mx.eval(state)
    return step, state


def evaluate(model, x, y):
    correct = 0
    nll = 0.0
    for i in range(0, len(x), 256):
        logits = model(mx.array(x[i : i + 256]))
        target = mx.array(y[i : i + 256])
        wins = (mx.argmax(logits, axis=-1) == target).sum()
        ce = nn.losses.cross_entropy(logits, target, reduction="sum")
        mx.eval(wins, ce)
        correct += wins.item()
        nll += ce.item()
    return dict(n=len(x), correct=correct, accuracy=correct / len(x), nats=nll / len(x))


def fit(cfg, seed, out):
    x, y = training(seed)
    valid = validation(seed)
    mx.random.seed(seed)
    model = Decoder(cfg)
    step, state = make_step(model, cfg)
    elapsed = 0.0
    rows = []
    prev = 0
    for end in MILESTONES:
        tic = perf_counter()
        train_loss = 0.0
        for i in range(prev * BATCH, end * BATCH, BATCH):
            ce = step(mx.array(x[i : i + BATCH]), mx.array(y[i : i + BATCH]))
            mx.eval(ce, state)
            train_loss += ce.item()
        elapsed += perf_counter() - tic
        info = dict(
            model=cfg.name,
            seed=seed,
            params=cfg.params,
            step=end,
            examples=end * BATCH,
            train_flops=3 * end * BATCH * cfg.forward_flops(x.shape[1]),
            train_s=elapsed,
            interval_train_nats=train_loss / (end - prev),
        )
        scores = {
            split: evaluate(model, *samples)
            for split, samples in valid.items()
            if end == STEPS or split in ("standard", "held")
        }
        print(
            cfg.name,
            seed,
            end,
            round(elapsed, 2),
            {k: round(v["accuracy"], 3) for k, v in scores.items()},
            flush=True,
        )
        for split, score in scores.items():
            rows.append(dict(**info, split=split, **score))
        prev = end
    check_size(model, cfg)
    for layer in model.layers:
        np.testing.assert_array_equal(np.asarray(layer.slopes).ravel(), cfg.slopes)
    save_path = out / f"{cfg.name}-{seed}.safetensors"
    model.save_weights(str(save_path))
    replay = Decoder(cfg)
    replay.load_weights(str(save_path))
    for split, samples in valid.items():
        score = evaluate(replay, *samples)
        if (
            score["correct"] != scores[split]["correct"]
            or abs(score["nats"] - scores[split]["nats"]) > 1e-6
        ):
            raise ValueError("Replay mismatch")
    return rows


def run(out, pilot=False, recency_controls=False):
    configs = RECENCY_CONTROLS if recency_controls else CONFIGS
    out.mkdir(parents=True, exist_ok=False)
    seeds = [SEEDS[0]] if pilot else SEEDS
    meta = dict(
        seeds=seeds,
        device=mx.device_info()["device_name"],
        mlx=mx.__version__,
        configs=[
            dict(**asdict(c), params=c.params, forward_flops=c.forward_flops(9))
            for c in configs
        ],
        flops="Three times the dense forward estimate. Excludes loss, optimizer, clipping, validation and replay.",
        batch=BATCH,
        steps=STEPS,
    )
    (out / "config.json").write_text(json.dumps(meta, indent=2) + "\n")
    with (out / "metrics.csv").open("x", newline="") as stream:
        writer = None
        for seed in seeds:
            for cfg in configs:
                rows = fit(cfg, seed, out)
                if writer is None:
                    writer = csv.DictWriter(stream, rows[0].keys(), lineterminator="\n")
                    writer.writeheader()
                writer.writerows(rows)
                stream.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument(
        "--recency-controls",
        action="store_true",
        help="Run only the width-10 flat and weak recency controls.",
    )
    args = parser.parse_args()
    run(args.out, args.pilot, args.recency_controls)
