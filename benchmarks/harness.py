"""One timing tool for every experiment (syllabus item 1): warm up without counting, time
`repeats` rounds of `iters` calls each, and report every round plus the median."""
import csv
import importlib
import platform
import random
import statistics
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

from benchmarks.ab.ab_stats import bootstrap_ci, percentile
from infra.os.topology import QUERY, parse_gpus

REGISTER = Path(__file__).parent / "results_register.csv"
COLUMNS = ["date", "item", "experiment", "predicted", "measured", "unit", "off_pct", "right", "why", "git_commit"]


def _gpu_round_ms(torch, fn, iters):
    """One round timed by the GPU itself (CUDA events). NOT YET CHECKED ON A GPU: first real
    use is syllabus item 3. The GPU runs work in the background, so a CPU stopwatch alone
    would stop before the GPU finished; the events mark the GPU's own start and end."""
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()  # wait for the GPU to really finish before reading the events
    return start.elapsed_time(end) / iters


def _run(cmd):
    return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout


def _version(module):
    """A library's version, or None if it isn't installed here (e.g. Triton on the Mac)."""
    try:
        return importlib.import_module(module).__version__
    except ImportError:
        return None


def _try(run, cmd):
    """A command's output, or None if the command is missing (no nvidia-smi on the Mac) or fails
    (e.g. not inside a git folder). A missing detail is recorded as unknown, never a crash."""
    try:
        return run(cmd)
    except (OSError, subprocess.CalledProcessError):
        return None


def environment(run=_run):
    """What a result was measured on (syllabus item 2): library versions, git commit, GPU driver
    and clocks. Two runs on different setups otherwise look like a speed-up or slow-down."""
    torch_cuda = importlib.import_module("torch").version.cuda if _version("torch") else None
    commit = _try(run, ["git", "rev-parse", "--short", "HEAD"])
    status = _try(run, ["git", "status", "--porcelain"])
    smi = _try(run, ["nvidia-smi", f"--query-gpu={QUERY}", "--format=csv,noheader,nounits"])
    return {
        "python": platform.python_version(), "torch": _version("torch"), "torch_cuda": torch_cuda,
        "triton": _version("triton"),
        "git_commit": commit.strip() if commit is not None else None,
        "git_dirty": status.strip() != "" if status is not None else None,  # uncommitted edits?
        "gpus": parse_gpus(smi) if smi is not None else None,
        "hostname": platform.node(), "when": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def bench(fn, warmup=5, repeats=10, iters=1, seed=0, clock=None, prediction=None):
    """Time fn(). Returns a dict; samples_ms holds the per-call time of each round.
    clock=None: GPU events if a GPU is present, else time.perf_counter (tests pass a fake).
    prediction: your guess written down BEFORE the run (syllabus item 5), kept with the result,
    e.g. {"median_ms": 4.0, "why": "half the memory traffic"}."""
    random.seed(seed)  # same seed -> same made-up inputs -> the same work is measured every run
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:  # e.g. a CPU-only CI job without PyTorch
        torch = None
    on_gpu = clock is None and torch is not None and torch.cuda.is_available()
    clock_name = "cuda_events" if on_gpu else "perf_counter" if clock is None else "custom"
    settings = {"warmup": warmup, "repeats": repeats, "iters": iters, "seed": seed, "clock": clock_name}
    clock = clock or time.perf_counter
    for _ in range(warmup):
        fn()
    if on_gpu:
        torch.cuda.synchronize()  # don't let unfinished warm-up work leak into round 1
    samples_ms = []
    for _ in range(repeats):
        if on_gpu:
            samples_ms.append(_gpu_round_ms(torch, fn, iters))
            continue
        start = clock()
        for _ in range(iters):
            fn()
        samples_ms.append((clock() - start) * 1000 / iters)
    median = statistics.median(samples_ms)
    lo, hi = min(samples_ms), max(samples_ms)
    guess_ms = (prediction or {}).get("median_ms")
    # how far the guess missed: negative = guessed too fast, positive = guessed too slow
    off_pct = (guess_ms - median) / median * 100 if guess_ms is not None else None
    return {
        "samples_ms": samples_ms, "median_ms": median, "min_ms": lo, "max_ms": hi,
        "p90_ms": percentile(samples_ms, 90),
        # below 100 rounds the nearest-rank p99 is just the slowest round, so leave it blank
        "p99_ms": percentile(samples_ms, 99) if len(samples_ms) >= 100 else None,
        "mean_ms": statistics.mean(samples_ms),  # for contrast only: one slow round drags it up
        # 95% ranges, only where a simulation showed them right ~95% of the time (item 12):
        # the median's from 6 rounds, p99's from 300 (it can't reach past the slowest round)
        "median_ci_ms": list(bootstrap_ci(samples_ms, 50)) if len(samples_ms) >= 6 else None,
        "p99_ci_ms": list(bootstrap_ci(samples_ms, 99)) if len(samples_ms) >= 300 else None,
        "spread_pct": (hi - lo) / median * 100,  # how far apart the rounds landed
        "settings": settings,  # so a saved result says how it was measured
        "env": environment(),  # ...and what it was measured on
        "prediction": prediction,  # ...and what we expected before measuring
        "prediction_off_pct": off_pct,
    }


def register(result, experiment, item=None, path=REGISTER):
    """Add one row to the results register (syllabus item 16): the guess, what was measured, and
    right ("yes") if the guess was within 10% of it. Call it only for runs worth keeping."""
    guess = (result.get("prediction") or {}).get("median_ms")
    if guess is None:
        raise ValueError("no prediction in this result: nothing to score (pass prediction= to bench())")
    measured, env = result["median_ms"], result.get("env") or {}
    off = (guess - measured) / measured * 100  # negative = guessed too fast, as in bench()
    path = Path(path)
    new_file = not path.exists()
    with path.open("a", newline="") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(COLUMNS)
        w.writerow([(env.get("when") or "")[:10], item or "", experiment, guess, round(measured, 3), "ms",
                    round(off, 1), "yes" if abs(off) <= 10 else "no", result["prediction"].get("why", ""),
                    env.get("git_commit") or ""])
