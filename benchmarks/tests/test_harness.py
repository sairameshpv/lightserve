"""Tests for benchmarks/harness.py on a fake stopwatch: each call to the timed function moves the
fake clock forward by a scripted amount, so we know exactly what bench() should report."""
import csv

import pytest

from benchmarks.harness import bench, environment, register


class FakeTimer:
    """A stopwatch where the i-th call to fn() 'takes' durations_ms[i] milliseconds."""

    def __init__(self, durations_ms):
        self.durations_ms = list(durations_ms)
        self.now_s = 0.0

    def fn(self):
        self.now_s += self.durations_ms.pop(0) / 1000

    def clock(self):
        return self.now_s


def test_warmup_calls_are_not_counted():
    t = FakeTimer([100, 100, 1, 2, 3])  # 2 slow warm-up calls, then 3 steady ones
    r = bench(t.fn, warmup=2, repeats=3, clock=t.clock)
    assert r["samples_ms"] == pytest.approx([1, 2, 3])
    assert r["median_ms"] == pytest.approx(2)


def test_reports_spread_not_just_median():
    t = FakeTimer([10, 8, 12, 9, 11])  # rounds disagree: fastest 8, slowest 12, middle 10
    r = bench(t.fn, warmup=0, repeats=5, clock=t.clock)
    assert r["min_ms"] == pytest.approx(8)
    assert r["max_ms"] == pytest.approx(12)
    assert r["p90_ms"] == pytest.approx(12)  # nearest rank: 90% of 5 rounds rounds up to the 5th
    assert r["spread_pct"] == pytest.approx(40)  # (12 - 8) / 10 = 40% of the median


@pytest.mark.parametrize("slow_rounds, mean, p99", [(1, 1.99, 1), (2, 2.98, 100)])
def test_mean_hides_the_tail_and_p99_needs_more_than_one_in_100(slow_rounds, mean, p99):
    t = FakeTimer([1] * (100 - slow_rounds) + [100] * slow_rounds)  # 100 rounds, a few 100x slower
    r = bench(t.fn, warmup=0, repeats=100, clock=t.clock)
    assert r["median_ms"] == pytest.approx(1)  # the typical round
    assert r["mean_ms"] == pytest.approx(mean)  # ~2-3 ms: a time no round actually took
    assert r["p99_ms"] == pytest.approx(p99)  # 1 slow round in 100 is still "beaten by 99%"


def test_p99_is_blank_below_100_rounds():
    t = FakeTimer([1] * 10)
    r = bench(t.fn, warmup=0, repeats=10, clock=t.clock)
    assert r["p99_ms"] is None  # with 10 rounds "p99" would just be the slowest round


@pytest.mark.parametrize("field, value_field, enough", [("median_ci_ms", "median_ms", 6),
                                                        ("p99_ci_ms", "p99_ms", 300)])
def test_ranges_only_when_there_are_enough_rounds_to_trust_them(field, value_field, enough):
    for n, expect_range in ((enough - 1, False), (enough, True)):  # item 12: coverage cut-offs
        t = FakeTimer([1 + i % 7 for i in range(n)])  # rounds of 1-7 ms
        r = bench(t.fn, warmup=0, repeats=n, clock=t.clock)
        if not expect_range:
            assert r[field] is None
            continue
        lo, hi = r[field]
        assert lo <= r[value_field] <= hi


def _draws_during_bench(seed, module):
    """Run bench on a fn that draws one random number per call; return all the draws."""
    draws = []
    bench(lambda: draws.append(float(module.rand(1)) if module.__name__ == "torch" else module.random()),
          warmup=2, repeats=3, seed=seed)
    return draws


def test_same_seed_gives_same_inputs_python():
    import random
    assert _draws_during_bench(7, random) == _draws_during_bench(7, random)
    assert _draws_during_bench(7, random) != _draws_during_bench(8, random)


def test_same_seed_gives_same_inputs_torch():
    torch = pytest.importorskip("torch")  # CI's benchmarks job may not install PyTorch
    assert _draws_during_bench(7, torch) == _draws_during_bench(7, torch)


def test_default_clock_on_a_machine_without_gpu_measures_real_time():
    import time
    r = bench(lambda: time.sleep(0.002), warmup=1, repeats=3)  # no clock given: real stopwatch
    assert 2 <= r["median_ms"] < 50  # sleep(2 ms) takes at least 2 ms; generous upper bound


def test_result_records_how_it_was_measured():
    t = FakeTimer([1] * 7)
    r = bench(t.fn, warmup=1, repeats=3, iters=2, seed=5, clock=t.clock)
    assert r["settings"] == {"warmup": 1, "repeats": 3, "iters": 2, "seed": 5, "clock": "custom"}


def test_result_records_what_it_ran_on():
    t = FakeTimer([1] * 2)
    r = bench(t.fn, warmup=1, repeats=1, clock=t.clock)
    assert r["env"]["python"] and "gpus" in r["env"]  # the machine's details ride along


def test_result_keeps_the_prediction_written_before_the_run():
    guess = {"median_ms": 4.0, "why": "half the memory traffic"}
    t = FakeTimer([1] * 4)
    with_guess = bench(t.fn, warmup=1, repeats=1, clock=t.clock, prediction=guess)
    without = bench(t.fn, warmup=1, repeats=1, clock=t.clock)
    assert with_guess["prediction"] == guess
    assert without["prediction"] is None  # no guess written down: easy to spot later


@pytest.mark.parametrize("guess, off_pct", [
    ({"median_ms": 4.0, "why": "fewer loads"}, -20),  # guessed 4 ms, got 5 ms: 20% too fast
    ({"why": "no number given"}, None),  # nothing to score
    (None, None),  # no guess at all
])
def test_result_says_how_far_off_the_prediction_was(guess, off_pct):
    t = FakeTimer([5] * 4)
    r = bench(t.fn, warmup=1, repeats=3, clock=t.clock, prediction=guess)
    assert r["prediction_off_pct"] == (pytest.approx(off_pct) if off_pct is not None else None)


def fake_run(cmd):
    """Stands in for running git / nvidia-smi: canned answers, so the test is the same everywhere."""
    if cmd[:2] == ["git", "rev-parse"]:
        return "abc1234\n"
    if cmd[:2] == ["git", "status"]:
        return ""  # nothing uncommitted
    if cmd[0] == "nvidia-smi":
        return "0, NVIDIA L40S, 00000000:8D:00.0, Enabled, 2520, 2520, 2520, 350.00, 350.00, 570.86\n"
    raise AssertionError(f"unexpected command {cmd}")


def test_environment_records_commit_and_gpu():
    env = environment(run=fake_run)
    assert env["git_commit"] == "abc1234" and env["git_dirty"] is False
    gpu = env["gpus"][0]
    assert gpu["driver"] == "570.86" and gpu["sm_clock_mhz"] == 2520
    assert {"python", "torch", "torch_cuda", "triton", "hostname", "when"} <= env.keys()


def missing_commands(cmd):
    """A machine with neither git nor nvidia-smi (e.g. the Mac has no nvidia-smi)."""
    raise FileNotFoundError(cmd[0])


def test_environment_without_git_or_gpu_says_unknown_instead_of_crashing():
    env = environment(run=missing_commands)
    assert env["git_commit"] is None and env["git_dirty"] is None and env["gpus"] is None
    assert env["python"]  # the parts that don't need those commands are still filled in


def fake_result(guess_ms, median_ms):
    """Just the bench() fields register() reads."""
    return {"median_ms": median_ms, "prediction": {"median_ms": guess_ms, "why": "a hunch"},
            "env": {"when": "2026-12-16T10:00:00+00:00", "git_commit": "abc1234"}}


def test_register_scores_each_guess_and_writes_the_header_once(tmp_path):
    path = tmp_path / "register.csv"
    register(fake_result(2.1, 2.52), "sleep 2 ms", item=5, path=path)  # 16.7% too fast: wrong
    register(fake_result(10.9, 10.0), "9% off", path=path)  # within 10%: right
    rows = list(csv.DictReader(path.open()))
    assert [r["right"] for r in rows] == ["no", "yes"]  # one header line, then two rows
    assert rows[0]["off_pct"] == "-16.7" and rows[0]["item"] == "5" and rows[0]["unit"] == "ms"
    assert rows[0]["date"] == "2026-12-16" and rows[0]["git_commit"] == "abc1234"
    assert rows[0]["why"] == "a hunch"


def test_register_refuses_a_result_without_a_prediction(tmp_path):
    with pytest.raises(ValueError, match="prediction"):
        register({"median_ms": 1.0, "prediction": None, "env": {}}, "no guess", path=tmp_path / "r.csv")
