"""Definition of the FF2 search (docs/festlegungen_ff1_ff2.md), in one place.

Budgets are counted in units of U = 2**21 tokens, so that every rung boundary, every evaluation and
the learning-rate schedule fall on whole iterations for all four step sizes (2**18 ... 2**21 tokens
per optimizer step). B = 14310 U = 3.0010e10 tokens (the fixed value is 3e10).
"""

import json
import math
import os
import random

U = 2**21  # tokens per budget unit
TOKENS_PER_MICROBATCH = 32 * 2048  # batch_size * n_positions = 2**16

ETA = 3
N_CONFIGS = 81
RUNGS = [530, 1590, 4770, 14310]  # B/27, B/9, B/3, B in units; 530 * 27 = 14310
EVAL_EVERY = 106  # units between evaluations/checkpoints (rungs are multiples of it), ~8 min/GPU
WARMUP = 358  # 2.5 % of B
DECAY_END = 7155  # cosine decay until 50 % of B, constant min_lr afterwards (form of ARES)
MIN_LR_FACTOR = 1 / 60  # min_lr = lr / 60 (ARES: 6e-4 -> 1e-5)
SAMPLING_SEED = 20261013
# Objective of the search: validation loss with dropout switched off (eval_mode_loss patch). ARES
# measures its validation loss with dropout active; that value is recorded as well.
OBJECTIVE = "val_no_dropout"

GRAD_ACCUM_CHOICES = [4, 8, 16, 32]  # 2**18 ... 2**21 tokens per step at micro-batch 32 x 2048
DROPOUT_CHOICES = [round(0.05 * i, 2) for i in range(11)]
LR_RANGE = (1e-4, 3e-3)
WD_RANGE = (1e-3, 0.3)

# Fixed architecture and data (ARES code configuration)
FIXED_ARGS = {
    "val_size": 6,
    "batch_size": 32,
    "n_positions": 2048,
    "n_layer": 6,
    "n_head": 12,
    "n_embd": 768,
    "beta1": 0.9,
    "grad_clip": 1.0,
    "activation": "gelu",
    "dtype": "bfloat16",
    "wandb_log": "false",
}

CODE = {"lr": 6e-4, "weight_decay": 0.1, "dropout": 0.3, "grad_accum": 16, "beta2": 0.95,
        "constant_lr": False}
# Paper: constant 4e-4, weight decay 0.01, beta2 0.999. Step size and dropout as in the code. The
# paper does not mention a warmup; the anchor uses the same 2.5 % warmup as all other trials
# (PAPER_WARMUP=False would start at full learning rate).
PAPER = {"lr": 4e-4, "weight_decay": 0.01, "dropout": 0.3, "grad_accum": 16, "beta2": 0.999,
         "constant_lr": True}
PAPER_WARMUP = True


def _log_uniform(rng: random.Random, lo: float, hi: float) -> float:
    return float(f"{math.exp(rng.uniform(math.log(lo), math.log(hi))):.4g}")


def sample_configs() -> list[dict]:
    rng = random.Random(SAMPLING_SEED)
    configs = []
    for _ in range(N_CONFIGS):
        configs.append(
            {
                "lr": _log_uniform(rng, *LR_RANGE),
                "weight_decay": _log_uniform(rng, *WD_RANGE),
                "dropout": rng.choice(DROPOUT_CHOICES),
                "grad_accum": rng.choice(GRAD_ACCUM_CHOICES),
                "beta2": 0.95,
                "constant_lr": False,
            }
        )
    return configs


def initial_trials() -> list[dict]:
    """ASHA pool (81 random configurations) plus fixed runs that always go to B."""
    trials = []
    for cfg in sample_configs():
        trials.append({"kind": "asha", "params": cfg, "seed": 42, "data_seed": 0})
    trials.append({"kind": "code", "params": dict(CODE), "seed": 42, "data_seed": 0})
    trials.append({"kind": "code_seed", "params": dict(CODE), "seed": 43, "data_seed": 1})
    trials.append({"kind": "code_seed", "params": dict(CODE), "seed": 44, "data_seed": 2})
    trials.append({"kind": "paper", "params": dict(PAPER), "seed": 42, "data_seed": 0})
    for i, t in enumerate(trials):
        t["id"] = f"t{i:03d}"
    return trials


def iters_per_unit(grad_accum: int) -> int:
    tokens_per_step = grad_accum * TOKENS_PER_MICROBATCH
    assert U % tokens_per_step == 0
    return U // tokens_per_step


def train_args(trial: dict, data_fp: str, out_dir: str, target_units: int, resume: bool) -> list[str]:
    """Hydra overrides for ethos_train (single GPU via torchrun)."""
    p = trial["params"]
    f = iters_per_unit(p["grad_accum"])
    lr = p["lr"]
    if p["constant_lr"]:
        min_lr = lr
        warmup = WARMUP * f if PAPER_WARMUP else 0
    else:
        min_lr = float(f"{lr * MIN_LR_FACTOR:.6g}")
        warmup = WARMUP * f
    args = {
        **FIXED_ARGS,
        "data_fp": data_fp,
        "out_dir": out_dir,
        "dropout": p["dropout"],
        "lr": lr,
        "min_lr": min_lr,
        "weight_decay": p["weight_decay"],
        "beta2": p["beta2"],
        "gradient_accumulation_steps": p["grad_accum"],
        "warmup_iters": warmup,
        "lr_decay_iters": DECAY_END * f,
        "max_iters": target_units * f,
        "eval_interval": EVAL_EVERY * f,
        "log_interval": EVAL_EVERY * f,
        "seed": trial["seed"],
        "data_seed": trial["data_seed"],
        "resume": "true" if resume else "false",
        "resume_skip_data": "true",
        "eval_mode_loss": "true",
    }
    # sandbox tests only: replace architecture/data arguments by a tiny CPU setup
    args.update(json.loads(os.environ.get("HPO_TEST_ARGS", "{}")))
    return [f"{k}={v}" for k, v in args.items()]
