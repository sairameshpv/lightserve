# Performance engineering syllabus for lightserve (500 items)

A practice list: each item is one small, real exercise in this repo, from "does my stopwatch work"
down to GPU instructions and back up to cost per million tokens. The habit loop for every item:
**predict → measure → explain the gap → change one thing → measure again**.

**Tags:** **[Mac]** = no GPU needed (good for a daily commit). **[GPU]** = needs a Nebius
session; batch several that share a setup, keep each session under 1 hour. **[Linux]** = any
Linux machine, no GPU needed (e.g. a cheap CPU VM); eBPF and most host tools don't run on the Mac.
Tick an item (`[x]`) in the same commit that does it, with a link to the result.

**Levels (section R):** **L1** Beginner: run the tool, read its output. **L2** Practitioner: find a
real bottleneck. **L3** Expert: write your own tools and fix what you find. **L4** Distinguished:
methods, fleet-wide design, teaching others, contributing upstream.

**Suggested order:** A → B → C → F (decode kernel) → I → J → G → D → H → L → the rest.
Section R (host and OS) runs alongside: start with 401–408 while doing A.
Good first items: 20 (probe fix, already diagnosed) and 136 (cost of the current decode path).

## Triton learning path (T1–T8, about 6–8 weeks, runs alongside the list)
Goal: write, explain and tune a kernel live, not just have kernels in the repo. On the Mac, run
kernels in `TRITON_INTERPRET=1` mode (slow, on the CPU) to check correctness; time them on a GPU.
- [ ] T1. [Mac] Official tutorials, typed out by hand: vector add, fused softmax, matmul.
- [ ] T2. [Mac] Rebuild `kernels/fused_rmsnorm_residual.py` from a blank file; diff against the original.
- [ ] T3. [Mac] Rebuild `kernels/tiled_matmul.py` from a blank file; explain every tile and pointer.
- [ ] T4. [Mac] Annotate `kernels/flash_attention.py` line by line; draw how one tile moves through memory.
- [ ] T5. [GPU] Time T2/T3 against the originals and against PyTorch; explain any difference.
- [ ] T6. [Mac] Write the paged decode attention kernel yourself (item 138), tests first (items 153–154).
- [ ] T7. [GPU] ncu on that kernel (items 59–63) and a short "% of ideal" report (item 143).
- [ ] T8. [Mac] Explain one kernel out loud in 10 minutes without notes (interview rehearsal).

## R. The host and operating system (401–500)
What the GPU-focused list misses: CPU, host memory, disks, containers, virtual machines,
languages and the Linux kernel, seen through perf, eBPF and bpftrace. Within each area, items go from basic to advanced (L1 → L4).

### Method and tools (401–415)
- [ ] 401. [Mac] L1 USE checklist (utilization, saturation, errors) for one serving node: CPU, RAM, disk, network, GPU.
- [ ] 402. [Linux] L1 The "60-second analysis" on an idle VM (uptime, dmesg, vmstat, mpstat, pidstat, iostat, free, sar): what each column means.
- [ ] 403. [GPU] L1 Same 60-second analysis during a lightserve load test; compare with idle.
- [ ] 404. [Mac] L1 Diagram of the layers one request crosses (app → Python → syscalls → kernel → driver → hardware) and which tool sees each.
- [ ] 405. [Linux] L1 `perf stat`: cycles, instructions, IPC (instructions per cycle), cache misses on a C loop and a Python loop.
- [ ] 406. [Linux] L1 `perf record` + flame graph of a CPU-bound Python script, with and without `python -X perf`.
- [ ] 407. [Linux] L1 Install bpftrace; one-liners: syscalls by process, files opened, new processes.
- [ ] 408. [Linux] L2 BCC tool tour (execsnoop, opensnoop, biolatency, runqlat, offcputime, tcplife): one sentence each on what it showed.
- [ ] 409. [Linux] L2 First bpftrace script: histogram of `read()` sizes for one process.
- [ ] 410. [Linux] L2 Tracepoints vs kprobes vs uprobes vs USDT: trace one of each; how stable each is across versions.
- [ ] 411. [Linux] L2 Overhead of tracing itself: cost per event of a bpftrace probe on a syscall-heavy benchmark.
- [ ] 412. [Linux] L3 A small libbpf/CO-RE tool in C: per-process run-queue wait histogram.
- [ ] 413. [GPU] L3 uprobe on `cuLaunchKernel`: kernel launches per decode step seen from the host; compare with nsys (item 166).
- [ ] 414. [Linux] L3 Read a rejection from the eBPF verifier, fix the program, explain the rule it broke.
- [ ] 415. [Mac] L4 One-page "which tool answers which question" guide for the repo.

### CPU (416–430)
- [ ] 416. [Linux] L1 Load average vs CPU busy %: a disk-bound and a CPU-bound load with the same load average.
- [ ] 417. [Linux] L1 `mpstat -P ALL`: find the one hot core under a single-threaded Python loop.
- [ ] 418. [GPU] L2 `runqlat` on the engine under load: how long engine threads wait for a CPU.
- [ ] 419. [GPU] L2 Off-CPU flame graph of the engine (locks, I/O, GPU waits) next to py-spy's on-CPU graph (item 70).
- [ ] 420. [GPU] L2 Voluntary vs forced context switches of the engine thread (`pidstat -w`); links item 73.
- [ ] 421. [Linux] L2 CPU caches: row- vs column-order array walk in C, cache misses with `perf stat`.
- [ ] 422. [Linux] L2 Branch mispredictions: sorted vs unsorted data loop.
- [ ] 423. [Linux] L2 Top-down analysis (`perf stat --topdown`): front-end- vs back-end-bound on two microbenchmarks.
- [ ] 424. [GPU] L2 Pin the engine thread and tokenizer threads to separate cores (`taskset`); p99 effect.
- [ ] 425. [GPU] L3 Interrupt time (`%soft`, `%irq`) at high request rates; bpftrace on irq tracepoints.
- [ ] 426. [Linux] L3 Hyperthreading on vs off for the fake-engine scheduler benchmark (item 302).
- [ ] 427. [Linux] L3 `turbostat`: frequency and sleep states (C-states) under load; wake-up cost on p99.
- [ ] 428. [Linux] L3 Scheduling classes (normal, `nice`, `SCHED_FIFO`) for the engine thread with a noisy neighbour.
- [ ] 429. [Linux] L3 Lock contention in Python threads: bpftrace on futex wait time per lock.
- [ ] 430. [Mac] L4 Write-up: where the host CPU time of one decode step goes, layer by layer, with evidence from 418–429.

### Memory (431–444)
- [ ] 431. [Linux] L1 `free`/`vmstat`: page cache vs used vs available; drop caches and watch a model read refill it.
- [ ] 432. [Linux] L1 RSS vs VSZ vs PSS of the engine (`smaps_rollup`): what "memory used" really means.
- [ ] 433. [Linux] L2 Page faults (minor vs major) while loading safetensors via mmap; links item 229.
- [ ] 434. [Linux] L2 Host memory bandwidth (STREAM) vs the datasheet: host twin of item 27.
- [ ] 435. [GPU] L2 Pinned vs pageable copy bandwidth host↔GPU; the cost of pinning itself.
- [ ] 436. [Linux] L2 Transparent huge pages always/madvise/never: page faults and TLB misses on a large array.
- [ ] 437. [GPU] L2 `numastat` for the engine; local vs remote memory access; links item 239.
- [ ] 438. [Linux] L2 Leak hunting: engine RSS over 10,000 requests; `memleak` (eBPF) on allocations.
- [ ] 439. [Linux] L3 glibc malloc vs jemalloc vs tcmalloc (`LD_PRELOAD`) for the front end: RSS and latency.
- [ ] 440. [Linux] L3 Memory pressure: PSI (pressure stall information) and latency while the kernel reclaims memory.
- [ ] 441. [Linux] L3 Provoke the OOM killer in a memory-limited container; read the `dmesg` report; `oom_score_adj`.
- [ ] 442. [Linux] L3 1 GB huge pages for the pinned staging buffer: does copy bandwidth change?
- [ ] 443. [Linux] L3 False sharing between two threads in C; find it with `perf c2c`.
- [ ] 444. [Mac] L4 Write-up: host memory budget for a serving node (staging, page cache, pinned pools, Python heap) and VM sizing.

### Disks and file systems (445–456)
- [ ] 445. [Linux] L1 `iostat -x` columns (await, %util, queue size) while reading one model shard.
- [ ] 446. [Linux] L1 `fio`: sequential vs random, 4 KB vs 1 MB, queue depth 1 vs 32 on the Nebius disk vs its spec.
- [ ] 447. [Linux] L2 `biolatency`/`biosnoop` during model load: latency of every disk I/O.
- [ ] 448. [Linux] L2 Page cache hit rate (`cachestat`): cold vs warm model load; links item 230.
- [ ] 449. [Linux] L2 Network disk vs local NVMe on Nebius: same fio, same model load.
- [ ] 450. [Linux] L2 Read-ahead size (`blockdev --setra`) and sequential model load time.
- [ ] 451. [Linux] L3 ext4 vs xfs for safetensors loads; fsync cost when writing a training checkpoint.
- [ ] 452. [Linux] L3 `ext4slower`/`xfsslower` during a checkpoint save: which file operations are slow.
- [ ] 453. [Linux] L3 Buffered vs direct I/O vs mmap vs io_uring for loading weights.
- [ ] 454. [GPU] L3 GPUDirect Storage idea (disk → GPU with no CPU copy), or why this VM can't; vs item 229.
- [ ] 455. [Linux] L3 I/O scheduler (none vs mq-deadline) on NVMe under mixed reads.
- [ ] 456. [Mac] L4 Write-up: cold-start budget (disk, page cache, parsing, host→GPU copy, warm-up) and the order to fix them.

### Containers (457–466)
- [ ] 457. [Linux] L1 A container = namespaces + cgroups: read the lightserve container's `cpu.max` and `memory.max`.
- [ ] 458. [Linux] L1 `docker stats` vs host tools for the same container.
- [ ] 459. [Linux] L2 CPU throttling: set a CPU limit, read `cpu.stat` throttled counts, p99 effect.
- [ ] 460. [Linux] L2 Run perf/bpftrace from the host on a process inside a container (PID namespaces, symbol paths).
- [ ] 461. [Linux] L2 Page cache inside a memory limit: why a container is OOM-killed while `free` looks fine.
- [ ] 462. [GPU] L2 Item 393 split by layer: CPU, syscalls, Docker bridge vs host network.
- [ ] 463. [Linux] L3 Bridge vs host networking latency, measured with bpftrace on TCP tracepoints.
- [ ] 464. [Linux] L3 Overlay file system cost: model load from overlayfs vs a bind mount.
- [ ] 465. [Linux] L3 Kubernetes requests/limits and the static CPU manager on kind: pinning effect (MLOps phase 3 link).
- [ ] 466. [Linux] L4 Profiling many containers at once: tag stacks by cgroup in a bpftrace/BCC profile.

### Virtual machines (467–474)
- [ ] 467. [Linux] L1 Identify the hypervisor and what a vCPU really is (`systemd-detect-virt`, `lscpu`, `dmesg`).
- [ ] 468. [Linux] L1 Steal time (`%st`) over one hour.
- [ ] 469. [Linux] L2 Clock sources (tsc vs kvm-clock) and the cost of reading the time; effect on the harness (item 1).
- [ ] 470. [Linux] L2 VM exits: cost of a cpuid/rdtsc-heavy loop in a guest; what a guest can and can't see.
- [ ] 471. [Linux] L2 Two VM sizes of the same family: are vCPUs hyperthread siblings?
- [ ] 472. [GPU] L3 GPU passthrough: PCIe link width/speed, host→GPU bandwidth vs the bare-metal spec, IOMMU effect.
- [ ] 473. [Linux] L3 Noisy neighbour (item 18) again, with steal time and last-level-cache misses over time.
- [ ] 474. [Mac] L4 Write-up: what virtualization costs a serving node, and when bare metal is worth paying for.

### Languages and runtimes (475–486)
- [ ] 475. [Linux] L1 Python names in `perf` (`-X perf`, `PYTHONPERFSUPPORT`) vs py-spy flame graphs.
- [ ] 476. [Linux] L1 One hot loop in Python, NumPy and C: time and IPC, and why they differ.
- [ ] 477. [Linux] L2 Python garbage-collector pauses while serving (`gc.callbacks`); `gc.freeze()` after load.
- [ ] 478. [Linux] L2 CPython USDT probes: function entry and GC start/stop with bpftrace.
- [ ] 479. [Linux] L2 Import time (`-X importtime`) of the engine.
- [ ] 480. [Linux] L2 `tracemalloc` vs RSS for the scheduler's request objects.
- [ ] 481. [Linux] L3 Rewrite one hot scheduler function in Rust (PyO3) or C: before/after, worth it?
- [ ] 482. [Linux] L3 Cython or mypyc on the scheduler module: speed-up vs effort.
- [ ] 483. [Linux] L3 PyTorch's C++ dispatch cost per op with `perf` (frame pointers).
- [ ] 484. [Linux] L3 Stack walking: frame pointers vs DWARF vs LBR; why frames go missing.
- [ ] 485. [Linux] L3 JIT code in profiles: perf map files for Node or Java.
- [ ] 486. [Mac] L4 Write-up: when to leave Python in a serving stack, with evidence and vLLM/SGLang's choices.

### Kernel internals (487–494)
- [ ] 487. [Linux] L2 Syscall cost (`getpid`/`read` loop); vDSO `clock_gettime` vs real syscalls.
- [ ] 488. [Linux] L2 `syscount`/`argdist` per request: item 74 redone with eBPF at lower overhead.
- [ ] 489. [Linux] L3 `epoll_wait` wake-ups per request in uvicorn; links item 389.
- [ ] 490. [Linux] L3 Kernel CPU profile (`perf record -a -g`): what the kernel does while serving.
- [ ] 491. [Linux] L3 NIC queues and interrupt spreading (RSS/RPS) at high request rates; item 392 with eBPF evidence.
- [ ] 492. [Linux] L3 NVIDIA driver `ioctl`s per decode step, traced by command with bpftrace.
- [ ] 493. [Linux] L4 A custom bpftrace tool for a lightserve question, documented like a man page, in the repo.
- [ ] 494. [Linux] L4 Read one kernel path end to end (`read()` → page cache → block layer) and annotate it.

### Distinguished level (495–500)
- [ ] 495. [Mac] L4 Design always-on profiling for a fleet of serving nodes (overhead budget, storage, queries).
- [ ] 496. [Linux] L4 Prototype it: an always-on eBPF profiler on one node for an hour, overhead measured.
- [ ] 497. [Mac] L4 Capacity model per GPU node: CPU, RAM, disk, network, from items 403–474.
- [ ] 498. [Mac] L4 Performance checklist for design reviews: what to ask before a launch.
- [ ] 499. [Mac] L4 Teach it: a 30-minute talk or blog post on one host-side finding.
- [ ] 500. [Linux] L4 Upstream: one merged fix, tool or doc in bpftrace, BCC, perf or py-spy.

## Interview readiness (IV1–IV9, alongside the list)
Covers what the GPU-focused list misses: cycle-level optimization on a non-GPU machine, reasoning
about any chip, and explaining results live. Do the take-home in its own repo, not in lightserve.
- [ ] IV1. [Mac] Clone Anthropic's public take-home (`anthropics/original_performance_takehome`); read the simulator and run the tests.
- [ ] IV2. [Mac] Write a cost model of the starter kernel: where do the 147,734 baseline cycles go?
- [ ] IV3. [Mac] One optimization per day (vectorize, reorder, pack instructions); log cycles before and after, with a prediction.
- [ ] IV4. [Mac] Write up the take-home: each step's prediction vs measured cycles.
- [ ] IV5. [Mac] "Any chip" habit: for one syllabus item a week, one paragraph on how it changes on a chip with no shared memory or a wider vector unit.
- [ ] IV6. [Mac] Scale habit: for one result a week, one paragraph on what changes at 1,000 chips.
- [ ] IV7. [Mac] Weekly: explain one README result out loud in 5 minutes.
- [ ] IV8. [Mac] Timed practice: a 60-minute coding or optimization problem, solved without help.
- [ ] IV9. [Mac] Open-source contributions: read vLLM's and SGLang's contributing guides; pick one "good first issue" or a small fix/benchmark found while doing this list; get one pull request merged, then aim for one a month.

## A. Measurement habits (1–25)
- [x] 1. [Mac] One benchmark harness for every experiment: fixed seed, warm-up runs, N repeats, median and spread. → [`benchmarks/harness.py`](../benchmarks/harness.py) (tests: `benchmarks/tests/test_harness.py`; GPU-event path not yet run on a GPU, first use in item 3)
- [x] 2. [Mac] Record the environment with each result: driver, CUDA, torch and Triton versions, git commit, GPU clocks. → `environment()` in [`benchmarks/harness.py`](../benchmarks/harness.py), attached to every `bench()` result as `"env"`; missing tools recorded as `None` (GPU fields checked only with faked nvidia-smi output, first real run in item 3)
- [ ] 3. [GPU] Measure run-to-run noise: same benchmark 10 times, coefficient of variation.
- [x] 4. [Mac] "Minimum detectable effect" calculation: which changes are too small to see. → `min_detectable_effect()` in [`benchmarks/ab/ab_stats.py`](../benchmarks/ab/ab_stats.py) (cautious degrees of freedom: the textbook formula caught only ~60% at 3 rounds a side, not 80%; a simulation test checks it); applied to the VM-3 "not sure" A/Bs in [`infra/os/README.md`](../infra/os/README.md): they could only see 5.6-9.6% changes, ~2-3% with 10 rounds a side
- [x] 5. [Mac] Write the prediction down before each run (a field in the results JSON). → `bench(..., prediction={"median_ms": ..., "why": ...})` in [`benchmarks/harness.py`](../benchmarks/harness.py) keeps the guess as `"prediction"` and scores it as `"prediction_off_pct"` (negative = guessed too fast); first real run: guessed 2.1 ms for `sleep(2 ms)`, measured 2.52 ms, −16.6%
- [ ] 6. [GPU] CUDA-event timing vs `time.perf_counter`: explain the difference.
- [ ] 7. [GPU] Show the error from timing without `torch.cuda.synchronize()`.
- [ ] 8. [GPU] Measure warm-up cost: Triton compile and autotune on first call.
- [ ] 9. [GPU] Lock GPU clocks (`nvidia-smi -lgc`): how much does noise drop?
- [ ] 10. [GPU] Record temperature and power over a 10-minute run; look for thermal throttling.
- [x] 11. [Mac] Report p50/p90/p99, never only averages; note why averages hide tail delays. → every `bench()` result in [`benchmarks/harness.py`](../benchmarks/harness.py) now has `median_ms`, `p90_ms`, `p99_ms` and `mean_ms` (the average, kept only for contrast). Why averages mislead: in 100 rounds where 99 take 1 ms and one takes 100 ms, the average is 1.99 ms. No round took that long, and the number hides both the typical case (1 ms) and the stall (100 ms). p99 has a limit too: one slow round in 100 still leaves p99 at 1 ms, and it only jumps to 100 ms at two slow rounds. So `p99_ms` is left blank below 100 rounds, where it would just be the slowest round (tests: `test_mean_hides_the_tail_and_p99_needs_more_than_one_in_100`, `test_p99_is_blank_below_100_rounds`)
- [x] 12. [Mac] Bootstrap confidence intervals for latency percentiles. → `bootstrap_ci()` in [`benchmarks/ab/ab_stats.py`](../benchmarks/ab/ab_stats.py); every `bench()` result in [`benchmarks/harness.py`](../benchmarks/harness.py) now has `median_ci_ms` (from 6 rounds) and `p99_ci_ms` (from 300 rounds). A simulation checked how often each 95% range held the true value, using fake lognormal latencies with a known true median of 10 ms and p99 of 32 ms, 400 trials per row. Median: 72.8% at 3 rounds, 93.0% at 5, 94.2% at 10, 95.8% at 100. p99: 9.5% at 10 rounds, 62.7% at 100. The bootstrap only reshuffles the rounds you measured, so the range can never reach past the slowest one. That puts a hard ceiling of 1 − 0.99ⁿ on p99 coverage (63% at 100 rounds; 95% needs 300), and 1 − 2 × 0.5ⁿ on median coverage (75% at 3 rounds, which is why the A/B tool avoids a bootstrap). Prediction vs result: I guessed 88% for the median at 10 rounds and got 94%; I guessed 55% for p99 at 100 rounds and got 63%, right at the ceiling.
- [x] 13. [Mac] Paired comparisons: interleave A and B runs (ABAB) to cancel drift. → `round_order()` in [`benchmarks/ab/ab_stats.py`](../benchmarks/ab/ab_stats.py), used by [`ab_run.py`](../benchmarks/ab/ab_run.py), runs rounds as A B, B A, A B… If the machine slowly gets slower (a GPU warming up, a neighbour starting a job), running all of A first and then all of B would make B look slower even when nothing changed; taking turns spreads that slowdown evenly over both sides. Test: `test_round_order_cancels_steady_drift`. Not added to the small-function timer `bench()`: drift over its few seconds is tiny.
- [x] 14. [Mac] A "how to read this benchmark" note for one existing README. → "How to read this table" in [`benchmarks/README.md`](../benchmarks/README.md), four traps in the lightserve vs vLLM vs SGLang table, each checked against the raw files in `benchmarks/locust_results/` and Locust's own code. Main one: only requests that finish inside the 120 s are timed, so lightserve at 50 users shows a p50 of 30 s, *faster* than 86 s at 10 users, because all 14 counted requests finished by second 57 and the 50 still open at the end (each over 62 s) were left out. Also: Locust rounds times to ~2 digits (p99 117 s above a max of 116.74 s), p95 = p99 = the slowest request at 13-14 requests, and each row is one run with no noise range.
- [ ] 15. [GPU] Profiler overhead: same run with and without torch.profiler and nsys.
- [x] 16. [Mac] Results register: one CSV row per experiment (prediction, result, right or wrong). → [`benchmarks/results_register.csv`](../benchmarks/results_register.csv); `register(result, experiment, item=...)` in [`benchmarks/harness.py`](../benchmarks/harness.py) adds a row straight from a `bench()` result (a guess is right if within 10% of the measured value); results that don't come from `bench()` are added by hand. Started with the 3 predictions already on record: 1 of 3 right, all 3 guessed too low (`sleep(2 ms)` −16.7%, item 12 median range −6.6%, p99 range −12.3%).
- [ ] 17. [Mac] Separate cold-start from steady-state numbers in every report.
- [ ] 18. [GPU] Noisy-neighbour effect on one shared node (re-analyse the VM-2 data first).
- [ ] 19. [Mac] Rule: no claim without the command and its output next to it.
- [ ] 20. [Mac] Fix the probe-design flaw in `profile_train.py` (probe step count tied to sample size).
- [ ] 21. [Mac] A "known-good baseline" that can be re-checked in 5 minutes on any new node.
- [ ] 22. [GPU] Pre-session sanity microbenchmark (matmul TFLOPS, memory GB/s) to catch a bad node.
- [ ] 23. [Mac] Template for writing up negative results (like the int8 KV cache).
- [ ] 24. [Mac] Naming and storage scheme for traces.
- [ ] 25. [Mac] "Speed of light first" checklist: compute the ideal before profiling.

## B. Knowing the hardware (26–50)
- [ ] 26. [Mac] L40S spec sheet in your notes from the official datasheet: SMs, bandwidth, L2, TFLOPS per precision.
- [ ] 27. [GPU] Real memory bandwidth (copy kernel) vs datasheet.
- [ ] 28. [GPU] Real bf16 matmul TFLOPS (large cuBLAS GEMM) vs datasheet.
- [ ] 29. [GPU] FP8 matmul TFLOPS on Ada.
- [ ] 30. [GPU] L2 bandwidth with a working set below and above the L2 size.
- [ ] 31. [GPU] Shared-memory bandwidth and bank-conflict cost (small Triton kernel).
- [ ] 32. [GPU] Kernel launch latency: empty kernel 10,000 times.
- [ ] 33. [GPU] Host-to-device copy speed: pinned vs pageable memory.
- [ ] 34. [GPU] PCIe bandwidth in both directions at once.
- [ ] 35. [GPU] `cudaMalloc` cost vs the PyTorch caching allocator.
- [ ] 36. [Mac] Draw the L40S roofline: fp32, bf16, fp8 ceilings and the bandwidth slope.
- [ ] 37. [Mac] Ridge point (FLOPs per byte) for each precision.
- [ ] 38. [GPU] Clock behaviour under load (boost vs base) and power-cap effects.
- [ ] 39. [Mac] Ada SM layout: warps, schedulers, register file, max threads, occupancy limits.
- [ ] 40. [Mac] L40S vs H100 (use the H100 run notes): HBM, TMA, wgmma, NVLink.
- [ ] 41. [GPU] GPU↔GPU path on a 2-GPU node: `nvidia-smi topo -m`, P2P bandwidth test.
- [ ] 42. [GPU] Node-to-node bandwidth (1.46 GB/s measured before): explain why it is low.
- [ ] 43. [Mac] Which operations use tensor cores and which use CUDA cores.
- [ ] 44. [GPU] Atomic-add throughput (matters for split-K).
- [ ] 45. [GPU] fp32 vs bf16 accumulation cost.
- [ ] 46. [Mac] How ECC memory changes effective bandwidth.
- [ ] 47. [GPU] DCGM profiling metrics by hand: SM active, tensor active, DRAM active.
- [ ] 48. [Mac] Map each DCGM metric to its ncu metric.
- [ ] 49. [GPU] MIG or MPS if available (otherwise note: unsupported on L40S).
- [ ] 50. [Mac] One-page hardware cheat sheets for L40S and H100.

## C. Profiling tools (51–85)
- [ ] 51. [GPU] nsys timeline of one lightserve decode step; label every gap.
- [ ] 52. [GPU] NVTX ranges in the engine: schedule / prepare inputs / forward / sample / postprocess.
- [ ] 53. [Mac] Per-layer NVTX ranges behind a flag.
- [ ] 54. [GPU] nsys `--cuda-graph-trace=node` once CUDA graphs exist.
- [ ] 55. [GPU] nsys stats reports (`cuda_gpu_kern_sum`, `cuda_api_sum`): kernel table without the GUI.
- [ ] 56. [GPU] torch.profiler with `record_shapes` and `with_stack`: which Python line launches each kernel.
- [ ] 57. [GPU] torch.profiler memory timeline: allocation peaks per step.
- [ ] 58. [GPU] CUDA memory snapshot (`torch.cuda.memory._record_memory_history`) in the memory viz tool.
- [ ] 59. [GPU] ncu full set on one FlashAttention kernel; read every section once.
- [ ] 60. [GPU] ncu Speed-of-Light section for each top-5 kernel, as a README table.
- [ ] 61. [GPU] ncu memory workload analysis: L1/L2/DRAM hit rates.
- [ ] 62. [GPU] ncu warp-state stats: why warps stall.
- [ ] 63. [GPU] ncu source view: map stalls to SASS lines and to Triton source.
- [ ] 64. [GPU] ncu roofline chart vs your hand-drawn roofline.
- [ ] 65. [GPU] ncu baseline comparison (import two reports, diff).
- [ ] 66. [GPU] ncu replay modes (kernel vs application) and their overhead.
- [ ] 67. [Mac] Script to dump Triton IR, PTX and SASS for a kernel.
- [ ] 68. [Mac] Read the PTX of the RMSNorm kernel: find the vectorized loads.
- [ ] 69. [GPU] Read the SASS of the matmul: find the tensor-core (HMMA) instructions.
- [ ] 70. [GPU] py-spy flame graph of the engine process under load.
- [ ] 71. [GPU] py-spy dump of a hung engine (practise on the drain hang).
- [ ] 72. [Mac] cProfile of the scheduler on a fake 500-request trace.
- [ ] 73. [GPU] `perf` on the host: CPU cycles and context switches during serving.
- [ ] 74. [GPU] `strace -c` on the server: syscalls per request.
- [ ] 75. [GPU] `nvidia-smi dmon` alongside a benchmark: SM%, memory%, power.
- [ ] 76. [GPU] Compute Sanitizer (memcheck, racecheck) on the Triton kernels.
- [ ] 77. [GPU] `TORCH_LOGS` for recompiles and graph breaks once torch.compile is used.
- [ ] 78. [Mac] Trace-to-category-table parser for inference (reuse the training one).
- [ ] 79. [GPU] Perfetto SQL queries on a trace (e.g. total idle time between kernels).
- [ ] 80. [GPU] Triton `proton` profiler for per-kernel and per-region timing.
- [ ] 81. [GPU] Continuous low-rate CUPTI profiling in a running server.
- [ ] 82. [Mac] "First 15 minutes with a new trace" checklist.
- [ ] 83. [GPU] nsys trace of the same workload on vLLM, saved as a reference.
- [ ] 84. [Mac] Practice: from a trace alone, guess batch size and sequence length.
- [ ] 85. [Mac] Practice: one trace → the 3 sentences you would tell a manager.

## D. Matrix multiply (GEMM) (86–115)
- [ ] 86. [Mac] Every GEMM shape (M, N, K) in one Llama-3-8B decode step and one prefill step.
- [ ] 87. [Mac] FLOPs and bytes per shape: which are memory-bound at batch 1, 8, 64, 256?
- [ ] 88. [GPU] cuBLAS on each shape, % of peak.
- [ ] 89. [GPU] Triton `tiled_matmul` on each shape vs cuBLAS.
- [ ] 90. [GPU] Tile-size sweep (BLOCK_M/N/K) for M=1..16 decode shapes.
- [ ] 91. [GPU] `num_warps` and `num_stages` sweep; occupancy changes in ncu.
- [ ] 92. [GPU] Grouped/swizzled tile ordering; L2 hit-rate change.
- [ ] 93. [GPU] Split-K for small M: when does it win?
- [ ] 94. [GPU] Stream-K (simplified version).
- [ ] 95. [GPU] Extend fused_bias_relu to a SiLU-and-multiply epilogue.
- [ ] 96. [GPU] Fused QKV projection (one GEMM, concatenated weights).
- [ ] 97. [GPU] Fused gate+up projection.
- [ ] 98. [GPU] Persistent GEMM (one CTA per SM looping over tiles).
- [ ] 99. [GPU] Runtime autotune vs pre-tuned table: startup cost.
- [ ] 100. [Mac] Persist the autotune cache across runs, keyed by shape bucket.
- [ ] 101. [GPU] fp32 vs bf16 accumulate: accuracy and speed.
- [ ] 102. [GPU] FP8 GEMM (e4m3) with a per-tensor scale.
- [ ] 103. [GPU] FP8 GEMM with per-channel / per-token scales.
- [ ] 104. [GPU] W4A16 GEMM: dequantize inside the kernel (simplified Marlin idea).
- [ ] 105. [GPU] W8A16 GEMM.
- [ ] 106. [GPU] cuBLASLt heuristic vs exhaustive algorithm search.
- [ ] 107. [GPU] GEMM speed with weights cold vs warm in L2.
- [ ] 108. [GPU] GEMV-specialised kernel for M=1 vs GEMM tiles.
- [ ] 109. [GPU] LM-head GEMM (128k vocab) measured on its own.
- [ ] 110. [GPU] LM head only on each sequence's last token; saving in prefill.
- [ ] 111. [Mac] Unit tests for every GEMM variant vs torch.matmul, tolerance per dtype.
- [ ] 112. [GPU] Build one CUTLASS example for one shape; compare with Triton.
- [ ] 113. [Mac] Annotate the Triton matmul tutorial: what each line does in hardware.
- [ ] 114. [GPU] Measure the batch size where decode flips from memory-bound to compute-bound.
- [ ] 115. [Mac] Reference page: "GEMM shapes of an 8B model".

## E. Prefill attention (116–135)
- [ ] 116. [GPU] ncu on FlashAttention forward: occupancy, registers per thread, spills.
- [ ] 117. [GPU] BLOCK_M / BLOCK_N sweep for head_dim 128.
- [ ] 118. [GPU] Causal early exit: skipped fraction vs theory (~50%).
- [ ] 119. [GPU] exp2 with folded log2(e) scaling instead of exp.
- [ ] 120. [GPU] Delayed rescale (skip when the running max barely changes; FA-3 idea).
- [ ] 121. [GPU] Software-pipelined K/V loads (`num_stages`).
- [ ] 122. [GPU] GQA-aware prefill: one K/V load shared by a query-head group, no repeat_kv.
- [ ] 123. [GPU] Varlen (ragged) prefill: many requests in one launch with cu_seqlens.
- [ ] 124. [GPU] Long-context prefill (8k, 32k): does % of peak hold?
- [ ] 125. [GPU] vs FlashAttention-2 and PyTorch SDPA flash backend, same shapes.
- [ ] 126. [GPU] vs FlashInfer prefill, same shapes.
- [ ] 127. [Mac] FLOP formula for causal attention, used in a %-of-peak report.
- [ ] 128. [GPU] RoPE fused into the attention kernel's Q/K load.
- [ ] 129. [GPU] Sliding-window attention support (exercise).
- [ ] 130. [GPU] FP8 attention forward (QK in FP8, PV in bf16) with an accuracy check.
- [ ] 131. [GPU] Same ncu treatment for the backward kernel.
- [ ] 132. [GPU] Deterministic vs non-deterministic backward: cost.
- [ ] 133. [Mac] Numerical-stability tests (large logits, fully masked rows).
- [ ] 134. [GPU] Attention vs GEMM time share as context grows (cross-over point).
- [ ] 135. [Mac] "Attention cost model" page: when attention dominates.

## F. Decode attention and the paged KV cache (136–165)
- [ ] 136. [Mac] Cost model of the current decode path (`model/model_runner.py` `_attention`: pad Q, gather, repeat_kv, 3 contiguous copies).
- [ ] 137. [GPU] Baseline curve: decode time vs context length (512 to 8k).
- [ ] 138. [GPU] Paged decode kernel: 1 query vs a block table, reading blocks directly.
- [ ] 139. [GPU] GQA-aware: 4 query heads share one K/V read.
- [ ] 140. [GPU] Batched: all requests in one launch.
- [ ] 141. [GPU] Split-K / flash-decoding: split long contexts across CTAs, merge with log-sum-exp.
- [ ] 142. [GPU] Heuristic for the number of splits from batch and length.
- [ ] 143. [GPU] GB/s achieved vs 864 GB/s; target above 70%.
- [ ] 144. [GPU] Block size 16/32/64: kernel speed vs memory waste.
- [ ] 145. [GPU] KV layout options; coalescing in ncu.
- [ ] 146. [GPU] 128-bit vectorized K/V loads.
- [ ] 147. [GPU] KV-cache write (scatter) fused into the QKV/RoPE epilogue.
- [ ] 148. [GPU] int8/FP8 KV dequantize fused inside the decode kernel (int8 v1 done properly).
- [ ] 149. [GPU] Per-token-head vs per-block scales.
- [ ] 150. [GPU] FP8 e4m3 vs e5m2 KV: token match rate vs speed.
- [ ] 151. [GPU] Cascade / shared-prefix attention: compute a shared prefix once.
- [ ] 152. [GPU] Mixed prefill+decode batch: one kernel or two?
- [ ] 153. [Mac] Tests: paged kernel vs dense reference on random block tables.
- [ ] 154. [Mac] Edge cases: length 1, exactly one block, one more than a block.
- [ ] 155. [GPU] vs FlashInfer and vLLM paged attention, same shapes.
- [ ] 156. [GPU] CUDA-graph-compatible version: fixed max blocks, padded tables.
- [ ] 157. [GPU] End-to-end ITL effect at batch 1, 8, 32, 128.
- [ ] 158. [GPU] Max batch size gained (memory freed by removing gather copies).
- [ ] 159. [Mac] Remove the gather path once proven, or keep it behind a flag.
- [ ] 160. [GPU] Attention-sink / StreamingLLM truncation (exercise).
- [ ] 161. [GPU] Multi-query decode for speculative verification (K+1 queries per request).
- [ ] 162. [GPU] Tree-attention mask for tree speculation.
- [ ] 163. [Mac] README: "decode is a memory-bandwidth problem", with your own curves.
- [ ] 164. [GPU] L2 hit rate for KV reads when requests share a prefix.
- [ ] 165. [GPU] Cost of block-table lookups (indirect loads) in ncu.

## G. Small GPU jobs and fusion (166–185)
- [ ] 166. [GPU] Count kernels per decoder layer today; set a fused target.
- [ ] 167. [GPU] Measure the fused residual+RMSNorm kernel's speed-up inside the full model (already wired in) vs the unfused version.
- [ ] 168. [GPU] SiLU-and-multiply (SwiGLU) as one kernel or a GEMM epilogue.
- [ ] 169. [GPU] One RoPE kernel for Q and K.
- [ ] 170. [GPU] RoPE fused with the KV-cache write.
- [ ] 171. [GPU] Final RMSNorm fused with the LM-head input cast.
- [ ] 172. [GPU] Each fused kernel's GB/s vs the copy-kernel ceiling.
- [ ] 173. [GPU] Remove dtype-cast kernels (every `.to()` in the hot path).
- [ ] 174. [GPU] Remove `.contiguous()` copies in the hot path.
- [ ] 175. [GPU] Embedding lookup fused with the first RMSNorm.
- [ ] 176. [GPU] torch.compile one decoder layer; compare its Triton with yours.
- [ ] 177. [GPU] Liger kernels in inference vs your fusions.
- [ ] 178. [Mac] Fusion-opportunity table: op pair, bytes saved, expected time saved.
- [ ] 179. [GPU] Launch-overhead share at batch 1 before and after fusion.
- [ ] 180. [GPU] One-layer "megakernel" at batch 1 (stretch).
- [ ] 181. [Mac] Tests: fused output close to unfused output.
- [ ] 182. [GPU] Fusion effect on CUDA-graph replay time.
- [ ] 183. [GPU] Reduction kernels with different block sizes.
- [ ] 184. [GPU] Vectorized elementwise kernels (bf16x2 packing).
- [ ] 185. [Mac] "Every byte moved twice": trace one tensor's life through a layer.

## H. Quantization (186–215)
- [ ] 186. [Mac] Primer note: symmetric vs asymmetric; per-tensor, per-channel, per-group.
- [ ] 187. [GPU] FP8 weight-only: accuracy on the finance test set.
- [ ] 188. [GPU] FP8 W8A8 with dynamic per-token activation scales.
- [ ] 189. [GPU] FP8 W8A8 with static calibrated scales; effect of the calibration set.
- [ ] 190. [GPU] int8 W8A8 (SmoothQuant idea).
- [ ] 191. [GPU] AWQ int4 in lightserve with your own kernel vs vLLM's Marlin numbers.
- [ ] 192. [GPU] GPTQ int4 vs AWQ accuracy.
- [ ] 193. [GPU] Group size 32/64/128: accuracy vs speed.
- [ ] 194. [GPU] FP8 KV cache in lightserve, fused (see 148).
- [ ] 195. [GPU] KV int4 (stretch): where accuracy collapses.
- [ ] 196. [Mac] Accuracy harness for every quant config: WikiText ppl, 10-K check pile, finance QA.
- [ ] 197. [Mac] Paired statistical test for accuracy differences (like the promotion gate).
- [ ] 198. [GPU] Memory saved → extra batch size → throughput.
- [ ] 199. [GPU] Where quantization stops helping as concurrency rises (AWQ: 2.8× → 1.17×).
- [ ] 200. [GPU] Outlier analysis: activation max per channel per layer.
- [ ] 201. [GPU] Mixed precision: sensitive layers kept in bf16.
- [ ] 202. [GPU] Quantize the LM head or not: accuracy.
- [ ] 203. [Mac] FP8 on H100 vs L40S: what changes (from the H100 notes).
- [ ] 204. [GPU] QLoRA adapter served on a quantized base: accuracy drift.
- [ ] 205. [GPU] Dequantize-then-GEMM vs fused (the int8 KV lesson again).
- [ ] 206. [Mac] Teaching post: "why my int8 was slower".
- [ ] 207. [GPU] 2:4 structured sparsity on Ada: accuracy and speed.
- [ ] 208. [GPU] Speculative decoding with a quantized draft model.
- [ ] 209. [GPU] Vocabulary pruning effect on the LM head (exercise).
- [ ] 210. [Mac] Calibration-data contamination check (never calibrate on test).
- [ ] 211. [GPU] Per-layer quantization error vs accuracy loss.
- [ ] 212. [GPU] FP8 rounding modes for KV (stochastic vs nearest).
- [ ] 213. [Mac] Quantization decision tree: when to use what.
- [ ] 214. [GPU] vLLM fp8 vs lightserve fp8 head-to-head.
- [ ] 215. [Mac] Quantization report card: all configs in one table.

## I. Model runner and PyTorch overheads (216–240)
- [ ] 216. [GPU] Find every GPU→CPU sync in a step: `torch.cuda.set_sync_debug_mode("warn")`.
- [ ] 217. [GPU] Remove the `.item()` / `.tolist()` syncs in `execute_model`; keep tokens on the GPU.
- [ ] 218. [GPU] Build positions and block tables on the GPU instead of Python lists.
- [ ] 219. [GPU] Pinned host buffers + non-blocking copies for inputs.
- [ ] 220. [GPU] Prepare step N+1 while the GPU runs step N (async scheduling).
- [ ] 221. [GPU] A separate CUDA stream for KV-transfer copies.
- [ ] 222. [Mac] Pre-allocate per-step tensors: no allocation in the hot loop.
- [ ] 223. [GPU] Caching-allocator fragmentation over a 1-hour run.
- [ ] 224. [GPU] `expandable_segments` allocator setting: effect on fragmentation.
- [ ] 225. [Mac] Python overhead per step with a fake GPU (CPU-only timing).
- [ ] 226. [GPU] `torch.inference_mode` everywhere; confirm autograd is off.
- [ ] 227. [GPU] Replace Python loops that can become one fused call.
- [ ] 228. [GPU] Pre-transpose weights at load time (no per-step transposes).
- [ ] 229. [GPU] Faster model loading (safetensors mmap, parallel shards, direct to GPU).
- [ ] 230. [GPU] Cold start: weight load → first token (matters for MLOps deploys).
- [ ] 231. [Mac] Test: one engine step has zero host syncs.
- [ ] 232. [GPU] Python 3.12 vs 3.13 free-threaded for scheduler speed (stretch).
- [ ] 233. [GPU] GIL contention between the HTTP thread and the engine thread.
- [ ] 234. [GPU] Engine in a separate process (shared memory or ZeroMQ).
- [ ] 235. [GPU] Torch dispatcher overhead per op at batch 1.
- [ ] 236. [GPU] CUDA stream priority for decode vs prefill (experiment).
- [ ] 237. [Mac] Per-step CPU budget note: at 20 ms per token, how much Python is allowed?
- [ ] 238. [GPU] `allow_tf32` effect on fp32 paths.
- [ ] 239. [GPU] NUMA pinning of the engine to the GPU's CPU socket.
- [ ] 240. [Mac] Write-up: "the CPU is the bottleneck at small batch" for inference.

## J. CUDA graphs and torch.compile (241–260)
- [ ] 241. [GPU] Capture the real engine decode step in a CUDA graph for one batch size.
- [ ] 242. [GPU] One graph per batch-size bucket (1…256), padded to the bucket.
- [ ] 243. [GPU] Capture time and memory per bucket.
- [ ] 244. [GPU] Shared memory pool across graphs (`graph_pool_handle`).
- [ ] 245. [GPU] Padding waste vs bucket granularity.
- [ ] 246. [GPU] Graph speedup vs batch size.
- [ ] 247. [GPU] Graph for the speculative verify step.
- [ ] 248. [GPU] Piecewise graphs: everything except attention (vLLM v1 style).
- [ ] 249. [Mac] Tests: graph replay equals eager output for each bucket.
- [ ] 250. [GPU] torch.compile the decoder layer (`max-autotune-no-cudagraphs`) vs your kernels.
- [ ] 251. [GPU] torch.compile `reduce-overhead` vs manual graphs.
- [ ] 252. [GPU] Compile time and recompile counts with dynamic shapes; `mark_dynamic`.
- [ ] 253. [GPU] Read what inductor fused, as a teacher.
- [ ] 254. [GPU] Graph effect on p99 ITL (jitter).
- [ ] 255. [GPU] Capture with the paged decode kernel (fixed-size block tables).
- [ ] 256. [GPU] Graph invalidation on weight changes (adapter swap).
- [ ] 257. [GPU] Conditional graph nodes (CUDA 12.4+): reading + small test.
- [ ] 258. [Mac] "What can't go in a graph" list for this engine.
- [ ] 259. [GPU] Graphs + multi-LoRA compatibility.
- [ ] 260. [Mac] Graphs README with curves.

## K. Picking the next token (sampling) and logits (261–275)
- [ ] 261. [GPU] Temperature, top-k, top-p on the GPU (lightserve is greedy-only).
- [ ] 262. [GPU] Fused top-k/top-p without a full sort (rejection sampling, FlashInfer-style).
- [ ] 263. [GPU] Sort cost over a 128k vocab at batch 256.
- [ ] 264. [GPU] Per-request sampling parameters in one batched kernel.
- [ ] 265. [GPU] Repetition/frequency penalties on the GPU.
- [ ] 266. [GPU] Cheap logprobs output (only when asked).
- [ ] 267. [GPU] Structured-output (JSON grammar) masks: per-step cost.
- [ ] 268. [GPU] Grammar masks built on the CPU while the GPU runs the forward.
- [ ] 269. [Mac] Seeded sampling determinism across batch compositions.
- [ ] 270. [GPU] Batch invariance: does output change with batch neighbours? Why?
- [ ] 271. [GPU] fp32 vs bf16 logits: accuracy vs cost.
- [ ] 272. [GPU] Skip the LM head for non-final prefill chunks.
- [ ] 273. [GPU] Correct (non-greedy) speculative rejection sampling on the GPU.
- [ ] 274. [Mac] Sampling-cost table by batch and vocab.
- [ ] 275. [GPU] Detokenization CPU cost per token at batch 256.

## L. The scheduler and batching (276–305)
- [ ] 276. [Mac] Replay a recorded request trace through the scheduler with a fake model.
- [ ] 277. [Mac] Profile `engine/scheduler.py` per step at 256 / 1,024 running requests.
- [ ] 278. [Mac] Incremental data structures (no full rebuild of running lists per step).
- [ ] 279. [Mac] Token-budget sweep (`max_num_batched_tokens`) in a simulator, then on the GPU.
- [ ] 280. [GPU] Chunk-size sweep: TTFT vs ITL curve.
- [ ] 281. [GPU] Prefill-first vs decode-first policies: goodput.
- [ ] 282. [Mac] SLO-aware scheduling: prioritise requests about to miss TTFT.
- [ ] 283. [Mac] Shortest-job-first by prompt length, with a starvation guard.
- [ ] 284. [Mac] Per-tenant token budgets (fairness).
- [ ] 285. [GPU] Max-running-requests cap: throughput vs ITL.
- [ ] 286. [GPU] Head-of-line blocking from one 32k prompt.
- [ ] 287. [Mac] Admission control: reject early when the queue predicts an SLO miss.
- [ ] 288. [Mac] Queueing model (M/G/1 approximation) vs measurement.
- [ ] 289. [GPU] Load ramp: find the knee where latency explodes.
- [ ] 290. [GPU] Max sustainable QPS at a fixed SLO (goodput).
- [ ] 291. [Mac] Offline simulation of preemption policies.
- [ ] 292. [GPU] Recompute vs swap preemption: cross-over by context length.
- [ ] 293. [GPU] Swap to CPU with pinned memory and an async stream.
- [ ] 294. [Mac] Priority classes (interactive vs batch).
- [ ] 295. [GPU] Mixed workload (long RAG prompts + short chat): interference.
- [ ] 296. [Mac] Property-based tests (Hypothesis) for scheduler invariants on random traces.
- [ ] 297. [GPU] Scheduler effect on GPU idle time (nsys gaps).
- [ ] 298. [Mac] Multi-step scheduling (schedule once per N decode steps): CPU saved.
- [ ] 299. [GPU] Abort/cancel handling cost under load.
- [ ] 300. [Mac] "Scheduler design space" README.
- [ ] 301. [GPU] Effect of known/predicted output length on scheduling.
- [ ] 302. [Mac] Fake-engine scheduler benchmark in CI.
- [ ] 303. [GPU] Batch-size-over-time plot from a real run.
- [ ] 304. [GPU] Prefix-aware scheduling (group requests sharing a prefix).
- [ ] 305. [Mac] Notes: this scheduler vs vLLM v1's design.

## M. KV cache memory (306–325)
- [ ] 306. [Mac] KV bytes per token for Llama-3-8B (layers × kv_heads × dim × 2 × dtype).
- [ ] 307. [GPU] Tokens that fit at 0.9 GPU memory use.
- [ ] 308. [GPU] Fragmentation: allocated blocks vs used tokens over time.
- [ ] 309. [GPU] Block size vs waste and kernel speed (see 144).
- [ ] 310. [GPU] Activation peak during long prefill; tune chunk size to free KV space.
- [ ] 311. [GPU] CPU offload of cold KV blocks (tiered cache).
- [ ] 312. [GPU] FP8 KV → batch-size gain.
- [ ] 313. [Mac] Memory accounting test: parts add up to what torch reports.
- [ ] 314. [GPU] Accurate startup memory profiling (how vLLM sizes the KV cache).
- [ ] 315. [GPU] Out-of-memory behaviour: graceful rejection, not a crash.
- [ ] 316. [GPU] Copy-on-write blocks for parallel sampling (n>1).
- [ ] 317. [Mac] Beam-search memory sharing (exercise).
- [ ] 318. [GPU] CUDA-graph memory pool effect on KV capacity.
- [ ] 319. [GPU] 32k / 128k context on 48 GB: what breaks first?
- [ ] 320. [Mac] Capacity planner: model, dtype, context, batch → GPU count.
- [ ] 321. [GPU] KV eviction (H2O / SnapKV): accuracy vs memory (research exercise).
- [ ] 322. [GPU] GPU → CPU → disk tiers for prefix reuse (LMCache idea).
- [ ] 323. [GPU] KV offload transfer bandwidth vs what is needed.
- [ ] 324. [Mac] README: "the KV cache is the real capacity limit".
- [ ] 325. [GPU] Memory per request: lightserve vs vLLM, same config.

## N. Prefix caching (326–340)
- [ ] 326. [GPU] Hit rate on the RAG workload (shared system prompt + documents).
- [ ] 327. [Mac] Eviction policies (LRU, LFU, cost-aware) in a simulator.
- [ ] 328. [Mac] Prefix-cache hit-rate metric in Prometheus.
- [ ] 329. [GPU] Block-hash cost at high QPS.
- [ ] 330. [GPU] Prefix length vs TTFT, extended to 8k/16k (−68% at 2k so far).
- [ ] 331. [Mac] Cache-aware routing across 2 replicas (simulator).
- [ ] 332. [GPU] Reorder the RAG prompt so shared parts come first.
- [ ] 333. [GPU] Prefix cache × chunked prefill interplay.
- [ ] 334. [Mac] Cache correctness across adapter swaps (different LoRA → different cache).
- [ ] 335. [GPU] Prefix cache + FP8 KV together.
- [ ] 336. [Mac] Radix tree (SGLang) vs hash blocks (exercise).
- [ ] 337. [GPU] Cache warming at deploy time.
- [ ] 338. [GPU] Cache vs running-request capacity trade-off.
- [ ] 339. [Mac] Prefix-cache playbook.
- [ ] 340. [GPU] Multi-turn chat benchmark: caching conversation history.

## O. Speculative decoding (341–355)
- [ ] 341. [GPU] N-gram / prompt-lookup drafting (no draft model) on finance QA.
- [ ] 342. [GPU] Acceptance rate for finance (alongside code vs prose).
- [ ] 343. [Mac] Adaptive K by load: off above batch X (from the crossover data).
- [ ] 344. [GPU] EAGLE-style draft head (needs training; reuse the training setup).
- [ ] 345. [GPU] Medusa heads (exercise).
- [ ] 346. [GPU] Tree speculation with tree attention (see 162).
- [ ] 347. [GPU] Draft model's share of the profile.
- [ ] 348. [GPU] Speculation + CUDA graphs.
- [ ] 349. [GPU] Speculation + prefix caching.
- [ ] 350. [Mac] Speedup cost model from acceptance, K and draft cost, checked against the data.
- [ ] 351. [GPU] ITL distribution under speculation (bursty: report p99).
- [ ] 352. [GPU] Quantized target with a bf16 draft.
- [ ] 353. [GPU] Self-speculation by layer skipping (exercise).
- [ ] 354. [GPU] Temperature vs acceptance.
- [ ] 355. [Mac] "When speculation helps" decision chart.

## P. Several GPUs and communication (356–380)
- [ ] 356. [GPU] NCCL all-reduce bandwidth curve (1 KB–1 GB), 2 GPUs in one node.
- [ ] 357. [GPU] Same across 2 nodes; explain the gap.
- [ ] 358. [GPU] Tensor parallelism (column/row split) in lightserve.
- [ ] 359. [GPU] All-reduce share per layer at batch 1 vs 64.
- [ ] 360. [GPU] Overlap compute and communication.
- [ ] 361. [GPU] Custom one-shot all-reduce for small messages vs NCCL.
- [ ] 362. [GPU] TP=2 vs 2 replicas: throughput and latency.
- [ ] 363. [GPU] Pipeline parallelism (2 stages): bubble measurement.
- [ ] 364. [GPU] Expert parallelism on a small MoE model (exercise).
- [ ] 365. [GPU] Replicas + load balancer: least-loaded vs round-robin.
- [ ] 366. [Mac] Load-balancer simulator with KV-aware routing.
- [ ] 367. [GPU] NCCL tuning (`NCCL_ALGO`, `NCCL_PROTO`, buffer sizes).
- [ ] 368. [GPU] PCIe P2P vs copies through the host.
- [ ] 369. [GPU] Serve 70B with TP (adapter already on HF).
- [ ] 370. [Mac] TP communication cost formula per layer, checked by measurement.
- [ ] 371. [GPU] Sequence parallelism for long prefill (exercise).
- [ ] 372. [GPU] DDP training gradient-sync straggler (~120 ms/step): fix it.
- [ ] 373. [GPU] `batch_rebalance` for DDP stragglers: verify the "not worth it" call cheaply.
- [ ] 374. [GPU] FSDP on one node with 2 GPUs (vs the cross-node failure).
- [ ] 375. [Mac] "Communication budget" README.
- [ ] 376. [GPU] GPU-direct RDMA availability on Nebius nodes.
- [ ] 377. [GPU] NCCL init time and its effect on cold start.
- [ ] 378. [GPU] Collective timeouts and failure handling (kill one rank).
- [ ] 379. [Mac] TP vs PP vs DP decision table.
- [ ] 380. [GPU] Compare with vLLM TP=2.

## Q. Prefill/decode split, multi-LoRA, front end, host, capstone (381–400)
- [ ] 381. [GPU] Prefill/decode split at matched hardware (2 replicas vs 1P+1D).
- [ ] 382. [GPU] KV transfer GPU→GPU without a CPU hop (replace `.cpu()` in `model/kv_cache.py` export).
- [ ] 383. [GPU] Layer-by-layer pipelined KV transfer during prefill.
- [ ] 384. [GPU] Multi-LoRA batched kernels (SGMV / Punica idea): 10 adapters, one base.
- [ ] 385. [GPU] Adapter-swap latency vs adapter count.
- [ ] 386. [GPU] Front-end ceiling with the fake engine: max requests/s and where the CPU goes.
- [ ] 387. [GPU] Streaming overhead: SSE chunk size, flush frequency, JSON serialization (orjson).
- [ ] 388. [GPU] Incremental detokenization; tokenizer in a separate process.
- [ ] 389. [GPU] uvicorn workers / uvloop / httptools.
- [ ] 390. [GPU] Request-log and tracing overhead at high QPS (OpenTelemetry sampling).
- [ ] 391. [GPU] Keep-alive vs HTTP/2; the benchmark client's own connection pool.
- [ ] 392. [GPU] CPU governor, IRQ affinity, THP, isolcpus revisited with the engine CPU-bound.
- [ ] 393. [GPU] Docker vs bare metal, same benchmark.
- [ ] 394. [Mac] Realistic workload generator: Poisson arrivals, real finance prompt lengths.
- [ ] 395. [Mac] Goodput (% of requests meeting TTFT and ITL SLOs) as the headline number.
- [ ] 396. [Mac] Cost per million tokens per configuration (Nebius prices).
- [ ] 397. [Mac] Perf-regression CI job: kernel microbenchmarks + fake-engine scheduler benchmark.
- [ ] 398. [GPU] lightserve vs vLLM per-kernel comparison table (gap analysis).
- [ ] 399. [GPU] Same comparison vs SGLang and TensorRT-LLM on one config.
- [ ] 400. [Mac] Capstone: "lightserve from X% to Y% of vLLM", every step's prediction vs result.
