"""Benchmark ways to run Diaster's score-network gradient step faster.

One score step (``DiasterRewardModel._fit_scores``) runs a GRU over a prefix
(steps 0..c) and a suffix (steps c+1..T-1) of every episode in a batch, each
from a fresh hidden state, and fits U(prefix) + U(suffix) = G. Every variant
here computes that same loss; only the way it is executed changes.

Variants (``--variants``):
  torch-split    Two nn.GRU calls, as in src/drmdp/control/diaster.py.
  torch-stacked  Prefix and suffix stacked on the batch axis and run in one
                 nn.GRU call of length max(c+1, T-c-1). Same numbers, since a
                 GRU output at step t does not depend on later (padded) steps.
  torch-compile  torch-stacked under torch.compile.
  jax-split      JAX GRU with lax.scan, two scans, jitted with its gradient.
  jax-stacked    JAX GRU, prefix and suffix stacked into one scan.
  torch-multi    K independent runs (own weights, own batch) in one process,
                 a hand-written GRU using batched matmuls (``--runs K``).
  jax-multi      K independent runs with jax.vmap over parameters and data.

Examples:
  python bin/py/perf/gru_bench.py --device cpu --variants torch-split torch-stacked jax-stacked
  python bin/py/perf/gru_bench.py --device cuda --variants all --runs 1 4 16 32
  python bin/py/perf/gru_bench.py --check            # verify every variant matches torch-split
"""

import argparse
import json
import os
import platform
import time
from typing import Callable, Dict, List, Mapping, Sequence, Tuple

import numpy as np

# JAX reserves 75% of GPU memory at start-up by default, which starves PyTorch
# in this process and every other process on the GPU. Allocate on demand.
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

OBS_DIM, ACT_DIM = 17, 6
INPUT_DIM = OBS_DIM + ACT_DIM
HIDDEN = 256
SINGLE_VARIANTS = (
    "torch-split",
    "torch-stacked",
    "torch-compile",
    "jax-split",
    "jax-stacked",
)
MULTI_VARIANTS = ("torch-multi", "jax-multi")


# ---------------------------------------------------------------------------
# Shared data
# ---------------------------------------------------------------------------


def make_data(
    episodes: int, length: int, seed: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Random sequences (B, T, D), returns (B,) and a sequence of cut points."""
    rng = np.random.default_rng(seed)
    sequences = rng.normal(size=(episodes, length, INPUT_DIM)).astype(np.float32)
    returns = rng.normal(size=(episodes,)).astype(np.float32)
    cuts = rng.integers(0, length - 1, size=10_000)
    return sequences, returns, cuts


def init_params(seed: int) -> Dict[str, np.ndarray]:
    """GRU + head weights in PyTorch's nn.GRU layout (gates r, z, n)."""
    rng = np.random.default_rng(seed)
    bound = 1.0 / np.sqrt(HIDDEN)

    def uniform(*shape: int) -> np.ndarray:
        return rng.uniform(-bound, bound, size=shape).astype(np.float32)

    return {
        "w_ih": uniform(3 * HIDDEN, INPUT_DIM),
        "w_hh": uniform(3 * HIDDEN, HIDDEN),
        "b_ih": uniform(3 * HIDDEN),
        "b_hh": uniform(3 * HIDDEN),
        "head_w": uniform(2, HIDDEN),
        "head_b": uniform(2),
        "logvar_max": np.full((1,), 0.5, np.float32),
        "logvar_min": np.full((1,), -10.0, np.float32),
    }


# ---------------------------------------------------------------------------
# PyTorch
# ---------------------------------------------------------------------------


def _torch_modules(params: Mapping[str, np.ndarray], device: str):
    import torch
    from torch import nn

    gru = nn.GRU(INPUT_DIM, HIDDEN, batch_first=True).to(device)
    head = nn.Linear(HIDDEN, 2).to(device)
    with torch.no_grad():
        gru.weight_ih_l0.copy_(torch.from_numpy(params["w_ih"]))
        gru.weight_hh_l0.copy_(torch.from_numpy(params["w_hh"]))
        gru.bias_ih_l0.copy_(torch.from_numpy(params["b_ih"]))
        gru.bias_hh_l0.copy_(torch.from_numpy(params["b_hh"]))
        head.weight.copy_(torch.from_numpy(params["head_w"]))
        head.bias.copy_(torch.from_numpy(params["head_b"]))
    logvar_max = nn.Parameter(torch.from_numpy(params["logvar_max"]).to(device))
    logvar_min = nn.Parameter(torch.from_numpy(params["logvar_min"]).to(device))
    return gru, head, logvar_max, logvar_min


def _torch_head(outputs, head, logvar_max, logvar_min, noise):
    import torch
    import torch.nn.functional as F

    mean, logvar = torch.chunk(head(outputs), 2, dim=-1)
    logvar = logvar_max - F.softplus(logvar_max - logvar)
    logvar = logvar_min + F.softplus(logvar - logvar_min)
    return (mean + noise * torch.exp(0.5 * logvar)).squeeze(-1)


def torch_step_fn(
    variant: str, params: Mapping[str, np.ndarray], device: str
) -> Tuple[Callable[[int, object], float], Callable[[], Dict[str, np.ndarray]]]:
    """Return (step(cut, noise) -> loss, grads()) for a single-run torch variant."""
    import torch
    import torch.nn.functional as F

    gru, head, logvar_max, logvar_min = _torch_modules(params, device)
    parameters = (
        list(gru.parameters())
        + list(head.parameters())
        + [
            logvar_max,
            logvar_min,
        ]
    )
    optimizer = torch.optim.Adam(parameters, lr=3e-4)
    state = {}

    def loss_split(sequences, returns, cut, noise):
        prefix = gru(sequences[:, : cut + 1])[0]
        suffix = gru(sequences[:, cut + 1 :])[0]
        u_prefix = _torch_head(
            prefix[:, -1], head, logvar_max, logvar_min, noise[0][:, None]
        )
        u_suffix = _torch_head(
            suffix[:, -1], head, logvar_max, logvar_min, noise[1][:, None]
        )
        return F.mse_loss(u_prefix + u_suffix, returns)

    def loss_stacked(sequences, returns, cut, noise):
        episodes, length, _ = sequences.shape
        prefix_len, suffix_len = cut + 1, length - cut - 1
        width = max(prefix_len, suffix_len)
        stacked = sequences.new_zeros((2 * episodes, width, INPUT_DIM))
        stacked[:episodes, :prefix_len] = sequences[:, :prefix_len]
        stacked[episodes:, :suffix_len] = sequences[:, prefix_len:]
        outputs = gru(stacked)[0]
        u_prefix = _torch_head(
            outputs[:episodes, prefix_len - 1],
            head,
            logvar_max,
            logvar_min,
            noise[0][:, None],
        )
        u_suffix = _torch_head(
            outputs[episodes:, suffix_len - 1],
            head,
            logvar_max,
            logvar_min,
            noise[1][:, None],
        )
        return F.mse_loss(u_prefix + u_suffix, returns)

    loss_fn = loss_split if variant == "torch-split" else loss_stacked
    if variant == "torch-compile":
        loss_fn = torch.compile(loss_stacked, dynamic=True)

    def step(cut: int, data) -> float:
        sequences, returns, noise = data
        optimizer.zero_grad()
        loss = loss_fn(sequences, returns, cut, noise)
        loss.backward()
        state["grads"] = {
            "w_hh": gru.weight_hh_l0.grad.detach().cpu().numpy().copy(),
            "head_w": head.weight.grad.detach().cpu().numpy().copy(),
        }
        optimizer.step()
        return loss

    return step, lambda: state["grads"]


def _torch_sync(device: str) -> None:
    import torch

    if device.startswith("cuda"):
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def torch_multi_step_fn(runs: int, params: Mapping[str, np.ndarray], device: str):
    """K independent runs, one process. GRU written with batched matmuls."""
    import torch
    import torch.nn.functional as F

    def stack(name: str):
        tensor = torch.from_numpy(np.stack([params[name]] * runs)).to(device)
        return tensor.requires_grad_(True)

    weights = {name: stack(name) for name in params}
    optimizer = torch.optim.Adam(list(weights.values()), lr=3e-4)

    def gru_scan(inputs):
        # inputs (K, B, T, D) -> last-needed outputs gathered by caller
        runs_, batch, length, _ = inputs.shape
        gates_x = (
            torch.einsum("kbtd,kgd->kbtg", inputs, weights["w_ih"])
            + weights["b_ih"][:, None, None, :]
        )
        hidden = inputs.new_zeros((runs_, batch, HIDDEN))
        outputs = []
        for index in range(length):
            gates_h = torch.baddbmm(
                weights["b_hh"][:, None, :], hidden, weights["w_hh"].transpose(1, 2)
            )
            x_r, x_z, x_n = gates_x[:, :, index].chunk(3, dim=-1)
            h_r, h_z, h_n = gates_h.chunk(3, dim=-1)
            reset = torch.sigmoid(x_r + h_r)
            update = torch.sigmoid(x_z + h_z)
            candidate = torch.tanh(x_n + reset * h_n)
            hidden = (1 - update) * candidate + update * hidden
            outputs.append(hidden)
        return torch.stack(outputs, dim=2)

    def head(hidden, noise):
        out = (
            torch.einsum("kbh,koh->kbo", hidden, weights["head_w"])
            + weights["head_b"][:, None, :]
        )
        mean, logvar = out[..., 0], out[..., 1]
        lmax, lmin = weights["logvar_max"], weights["logvar_min"]
        logvar = lmax - F.softplus(lmax - logvar)
        logvar = lmin + F.softplus(logvar - lmin)
        return mean + noise * torch.exp(0.5 * logvar)

    def step(cut: int, data) -> float:
        sequences, returns, noise = data  # (K,B,T,D), (K,B), (2,K,B)
        runs_, episodes, length, _ = sequences.shape
        prefix_len, suffix_len = cut + 1, length - cut - 1
        width = max(prefix_len, suffix_len)
        stacked = sequences.new_zeros((runs_, 2 * episodes, width, INPUT_DIM))
        stacked[:, :episodes, :prefix_len] = sequences[:, :, :prefix_len]
        stacked[:, episodes:, :suffix_len] = sequences[:, :, prefix_len:]
        outputs = gru_scan(stacked)
        u_prefix = head(outputs[:, :episodes, prefix_len - 1], noise[0])
        u_suffix = head(outputs[:, episodes:, suffix_len - 1], noise[1])
        loss = F.mse_loss(u_prefix + u_suffix, returns, reduction="none").mean(1).sum()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        return loss

    return step


# ---------------------------------------------------------------------------
# JAX
# ---------------------------------------------------------------------------


def _jax_loss_fns():
    import jax
    import jax.numpy as jnp

    def gru(params, inputs):
        # inputs (B, T, D) -> outputs (B, T, H); nn.GRU equations
        gates_x = inputs @ params["w_ih"].T + params["b_ih"]

        def cell(hidden, gate_x):
            gate_h = hidden @ params["w_hh"].T + params["b_hh"]
            x_r, x_z, x_n = jnp.split(gate_x, 3, axis=-1)
            h_r, h_z, h_n = jnp.split(gate_h, 3, axis=-1)
            reset = jax.nn.sigmoid(x_r + h_r)
            update = jax.nn.sigmoid(x_z + h_z)
            candidate = jnp.tanh(x_n + reset * h_n)
            hidden = (1 - update) * candidate + update * hidden
            return hidden, hidden

        hidden0 = jnp.zeros((inputs.shape[0], HIDDEN), inputs.dtype)
        _, outputs = jax.lax.scan(cell, hidden0, jnp.swapaxes(gates_x, 0, 1))
        return jnp.swapaxes(outputs, 0, 1)

    def head(params, hidden, noise):
        out = hidden @ params["head_w"].T + params["head_b"]
        mean, logvar = out[..., 0], out[..., 1]
        lmax, lmin = params["logvar_max"], params["logvar_min"]
        logvar = lmax - jax.nn.softplus(lmax - logvar)
        logvar = lmin + jax.nn.softplus(logvar - lmin)
        return mean + noise * jnp.exp(0.5 * logvar)

    def loss_split(params, sequences, returns, cut, noise):
        # cut must be static for split shapes
        prefix = gru(params, sequences[:, : cut + 1])[:, -1]
        suffix = gru(params, sequences[:, cut + 1 :])[:, -1]
        total = head(params, prefix, noise[0]) + head(params, suffix, noise[1])
        return jnp.mean((total - returns) ** 2)

    def loss_stacked(params, sequences, returns, cut, noise):
        # Fixed shapes: both halves padded to the full length T. A dynamic
        # cut keeps one compiled program; lax.scan still runs T steps, so the
        # stacked width advantage is kept by masking, not by shorter scans.
        episodes, length, _ = sequences.shape
        positions = jnp.arange(length)
        prefix = jnp.where(positions[None, :, None] <= cut, sequences, 0.0)
        suffix = jnp.roll(sequences, -(cut + 1), axis=1)
        suffix = jnp.where(positions[None, :, None] < length - cut - 1, suffix, 0.0)
        outputs = gru(params, jnp.concatenate([prefix, suffix], axis=0))
        u_prefix = head(params, outputs[:episodes, cut], noise[0])
        u_suffix = head(params, outputs[episodes:, length - cut - 2], noise[1])
        return jnp.mean((u_prefix + u_suffix - returns) ** 2)

    return loss_split, loss_stacked


def _adam(lr: float = 3e-4, b1: float = 0.9, b2: float = 0.999, eps: float = 1e-8):
    import jax
    import jax.numpy as jnp

    def init(params):
        zeros = jax.tree_util.tree_map(jnp.zeros_like, params)
        return {"m": zeros, "v": zeros, "t": jnp.zeros((), jnp.float32)}

    def update(params, grads, state):
        count = state["t"] + 1
        first = jax.tree_util.tree_map(
            lambda moment, grad: b1 * moment + (1 - b1) * grad, state["m"], grads
        )
        second = jax.tree_util.tree_map(
            lambda moment, grad: b2 * moment + (1 - b2) * grad * grad,
            state["v"],
            grads,
        )
        scale = lr * jnp.sqrt(1 - b2**count) / (1 - b1**count)
        params = jax.tree_util.tree_map(
            lambda param, mean, var: param - scale * mean / (jnp.sqrt(var) + eps),
            params,
            first,
            second,
        )
        return params, {"m": first, "v": second, "t": count}

    return init, update


def jax_step_fn(variant: str, params: Mapping[str, np.ndarray]):
    import functools

    import jax
    import jax.numpy as jnp

    loss_split, loss_stacked = _jax_loss_fns()
    adam_init, adam_update = _adam()
    state = {"params": jax.tree_util.tree_map(jnp.asarray, dict(params))}
    state["opt"] = adam_init(state["params"])

    if variant == "jax-split":

        @functools.partial(jax.jit, static_argnums=(3,))
        def train(params_, opt, data, cut):
            sequences, returns, noise = data
            loss, grads = jax.value_and_grad(loss_split)(
                params_, sequences, returns, cut, noise
            )
            params_, opt = adam_update(params_, grads, opt)
            return params_, opt, loss, grads

    else:

        @jax.jit
        def train(params_, opt, data, cut):
            sequences, returns, noise = data
            loss, grads = jax.value_and_grad(loss_stacked)(
                params_, sequences, returns, cut, noise
            )
            params_, opt = adam_update(params_, grads, opt)
            return params_, opt, loss, grads

    def step(cut: int, data):
        state["params"], state["opt"], loss, grads = train(
            state["params"], state["opt"], data, cut
        )
        state["grads"] = grads
        return loss

    def grads():
        return {
            "w_hh": np.asarray(state["grads"]["w_hh"]),
            "head_w": np.asarray(state["grads"]["head_w"]),
        }

    return step, grads


def jax_multi_step_fn(runs: int, params: Mapping[str, np.ndarray]):
    import jax
    import jax.numpy as jnp

    _, loss_stacked = _jax_loss_fns()
    adam_init, adam_update = _adam()
    stacked = {
        name: jnp.asarray(np.stack([value] * runs)) for name, value in params.items()
    }
    state = {"params": stacked, "opt": jax.vmap(adam_init)(stacked)}

    def one(params_, opt, sequences, returns, noise, cut):
        loss, grads = jax.value_and_grad(loss_stacked)(
            params_, sequences, returns, cut, noise
        )
        params_, opt = adam_update(params_, grads, opt)
        return params_, opt, loss

    train = jax.jit(jax.vmap(one, in_axes=(0, 0, 0, 0, 1, None)))

    def step(cut: int, data):
        sequences, returns, noise = data
        state["params"], state["opt"], loss = train(
            state["params"], state["opt"], sequences, returns, noise, cut
        )
        return loss

    return step


# ---------------------------------------------------------------------------
# Timing
# ---------------------------------------------------------------------------


def _block(value) -> None:
    if hasattr(value, "block_until_ready"):
        value.block_until_ready()
    elif hasattr(value, "item"):
        value.item()


def _device_data(framework: str, device: str, sequences, returns, noise):
    if framework == "torch":
        import torch

        return tuple(
            torch.from_numpy(array).to(device) for array in (sequences, returns, noise)
        )
    import jax

    target = (
        jax.devices("gpu")[0] if device.startswith("cuda") else jax.devices("cpu")[0]
    )
    return tuple(jax.device_put(array, target) for array in (sequences, returns, noise))


def time_variant(
    variant: str,
    device: str,
    episodes: int,
    length: int,
    steps: int,
    warmup: int,
    runs: int = 1,
) -> Dict[str, object]:
    framework = variant.split("-")[0]
    sequences, returns, cuts = make_data(episodes, length, seed=0)
    params = init_params(seed=0)
    noise_rng = np.random.default_rng(1)
    if variant in MULTI_VARIANTS:
        sequences = np.stack([sequences] * runs)
        returns = np.stack([returns] * runs)
        noise = noise_rng.normal(size=(2, runs, episodes)).astype(np.float32)
        if framework == "torch":
            step = torch_multi_step_fn(runs, params, device)
        else:
            step = jax_multi_step_fn(runs, params)
    else:
        noise = noise_rng.normal(size=(2, episodes)).astype(np.float32)
        if framework == "torch":
            step, _ = torch_step_fn(variant, params, device)
        else:
            step, _ = jax_step_fn(variant, params)
    data = _device_data(framework, device, sequences, returns, noise)

    # jax-split recompiles for every distinct cut; give it a small cut set so
    # the timing shows the steady state (the real run would see up to T shapes).
    cut_pool = cuts if variant != "jax-split" else cuts[:8]
    for index in range(warmup):
        _block(step(int(cut_pool[index % len(cut_pool)]), data))
    if framework == "torch":
        _torch_sync(device)
    start = time.perf_counter()
    for index in range(steps):
        loss = step(int(cut_pool[(warmup + index) % len(cut_pool)]), data)
    _block(loss)
    if framework == "torch":
        _torch_sync(device)
    seconds = (time.perf_counter() - start) / steps
    return {
        "variant": variant,
        "device": device,
        "runs": runs,
        "episodes": episodes,
        "length": length,
        "step_s": round(seconds, 5),
        "step_s_per_run": round(seconds / runs, 5),
        "update_s_per_run": round(seconds / runs * length, 1),
        "torch_peak_mem_mb": _torch_peak_memory_mb(device),
    }


def _torch_peak_memory_mb(device: str) -> float:
    import torch

    if device.startswith("cuda") and torch.cuda.is_available():
        return round(torch.cuda.max_memory_allocated() / 2**20, 1)
    return 0.0


# ---------------------------------------------------------------------------
# Correctness
# ---------------------------------------------------------------------------


def check(device: str, episodes: int = 8, length: int = 64) -> List[Dict[str, object]]:
    """Every single-run variant must match torch-split's loss and gradients."""
    sequences, returns, cuts = make_data(episodes, length, seed=0)
    params = init_params(seed=0)
    noise = np.random.default_rng(1).normal(size=(2, episodes)).astype(np.float32)
    results = []
    reference = None
    for variant in SINGLE_VARIANTS:
        framework = variant.split("-")[0]
        try:
            if framework == "torch":
                step, grads = torch_step_fn(variant, params, device)
            else:
                step, grads = jax_step_fn(variant, params)
            data = _device_data(framework, device, sequences, returns, noise)
            cut = int(cuts[0])
            loss = float(
                np.asarray(
                    step(cut, data).detach().cpu()
                    if framework == "torch"
                    else step(cut, data)
                )
            )
            values = {"loss": np.asarray(loss), **grads()}
        except Exception as error:  # pragma: no cover - report and continue
            results.append({"variant": variant, "error": repr(error)[:200]})
            continue
        if reference is None:
            reference = values
        diff = max(
            float(np.max(np.abs(values[key] - reference[key])))
            / (float(np.max(np.abs(reference[key]))) + 1e-12)
            for key in values
        )
        results.append({"variant": variant, "max_rel_diff_vs_torch_split": diff})
    return results


# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--device", default="cpu", help="cpu, cuda or mps")
    parser.add_argument(
        "--variants", nargs="+", default=["torch-split", "torch-stacked"]
    )
    parser.add_argument("--runs", type=int, nargs="+", default=[1, 4, 16])
    parser.add_argument("--episodes", type=int, default=64)
    parser.add_argument("--length", type=int, default=1000)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument(
        "--threads", type=int, default=0, help="torch threads, 0 = default"
    )
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--out", default="", help="append JSON lines to this file")
    args = parser.parse_args()

    import torch

    if args.threads:
        torch.set_num_threads(args.threads)
    if args.device.startswith("cuda"):
        torch.backends.cudnn.benchmark = True

    header = {
        "host": platform.node(),
        "machine": platform.machine(),
        "torch": torch.__version__,
        "torch_threads": torch.get_num_threads(),
        "cuda": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }
    try:
        import jax

        header["jax"] = jax.__version__
        header["jax_devices"] = [str(item) for item in jax.devices()]
    except Exception as error:
        header["jax"] = repr(error)[:100]
    print(json.dumps(header), flush=True)

    if args.check:
        for row in check(args.device):
            print(json.dumps(row), flush=True)
        return

    variants: Sequence[str] = (
        SINGLE_VARIANTS + MULTI_VARIANTS if args.variants == ["all"] else args.variants
    )
    for variant in variants:
        for runs in sorted(args.runs) if variant in MULTI_VARIANTS else [1]:
            try:
                row = time_variant(
                    variant,
                    args.device,
                    args.episodes,
                    args.length,
                    args.steps,
                    args.warmup,
                    runs,
                )
                row["oom"] = False
            except Exception as error:
                row = {
                    "variant": variant,
                    "runs": runs,
                    "oom": is_out_of_memory(error),
                    "error": repr(error)[:300],
                }
            release_memory(args.device)
            row.update({"torch_threads": torch.get_num_threads(), "pid": os.getpid()})
            print(json.dumps(row), flush=True)
            if args.out:
                with open(args.out, "a", encoding="utf-8") as handle:
                    handle.write(json.dumps({**header, **row}) + "\n")
            if row["oom"]:
                # A larger K needs more memory still; move to the next variant.
                print(
                    json.dumps(
                        {
                            "variant": variant,
                            "stopped": f"out of memory at {runs} runs; "
                            "larger run counts skipped",
                        }
                    ),
                    flush=True,
                )
                break


def is_out_of_memory(error: Exception) -> bool:
    """True for PyTorch CUDA OOM and XLA RESOURCE_EXHAUSTED errors."""
    text = str(error).lower()
    return (
        type(error).__name__ == "OutOfMemoryError"
        or "out of memory" in text
        or "resource_exhausted" in text
        or "resource exhausted" in text
    )


def release_memory(device: str) -> None:
    """Free cached memory between measurements so one result cannot cause the next OOM."""
    import gc

    import torch

    gc.collect()
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    try:
        import jax

        jax.clear_caches()
    except Exception:  # noqa: BLE001 - JAX is optional
        pass


if __name__ == "__main__":
    main()
