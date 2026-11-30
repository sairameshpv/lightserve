# Pending work

Written 2026-11-29. Part A is the plan for the free H100 time; part B is the backlog
from earlier projects. Nothing here has been started.

# A. H100 window (Dec 1 00:00 to Dec 5 00:00 UK time)

Nebius tenant `Nebius-Academy-8dj`: one 8x H100 machine, 670 free GPU-hours
(about 84 hours of the whole machine). Hours not used by Dec 5 00:00 UK are lost.
Model: Meta-Llama-3-8B-Instruct throughout (no change of base model).

## A1. Decisions still open

| # | Decision | Options |
|---|---|---|
| 1 | Main line | full fine-tune (bf16) + GRPO/DPO, or LoRA only |
| 2 | Under-1-hour GPU rule | pause for the 4 days (overnight runs that stop themselves and save progress), or keep it |
| 3 | AI judge for the official exam | outside service (closest to the papers, small cost, sends test data out) or a judge model on the H100s (free, private) |
| 4 | PPO | include (most expensive, needs a critic model) or GRPO + DPO only |
| 5 | Optional CPT item | fine-tune on top of the existing 200M-token reader if hours are left (CPT was closed in October) |

## A2. Before Dec 1, on the Mac (no GPU)

Do 1-6 first; 7-9 can be built during the window if time runs short.

| # | Task | Why |
|---|---|---|
| 1 | Log in to the new tenant (`nebius profile create`), check quota, network, machine | nothing can start without it |
| 2 | Separate Terraform state for the new tenant | so node0 in the old tenant is never touched |
| 3 | H100 setup scripts: OpenRLHF image for compute capability 9.0, PyTorch, model download | setup time eats free hours |
| 4 | Official-exam scorer: official FinQA / ConvFinQA / TAT-QA tests (find which have public answers), graders: exact match, AI judge, fair checker with and without the calculator | honest comparison with Fin-R1, Fino1, GPT-4o |
| 5 | Overlap check: official FinQA test reports vs ConvFinQA training reports; spot-check the 38 unlinked ConvFinQA reports | otherwise v3's official score could be inflated |
| 6 | General instruction data: pick a dataset, mix in 10-15%, plus tool-use examples | stops the model getting narrow (RAG demo 0/5) |
| 7 | Table converter: one layout for all four datasets (today: HTML, tabs, bullets, pipes), tests on tricky cells | consistent input |
| 8 | Fix broken characters in FinQA / ConvFinQA text (`citi 2019s`, `201cc 201d`) | source-data damage |
| 9 | "Find the table cell" step generator (`Step 0: value = 276 (row ..., column 2019)`) | the biggest remaining error is the wrong row or year |
| 10 | 8-GPU settings for the full fine-tune and GRPO/DPO; new reward = right with the calculator, plus a bonus when the steps match the answer | the reward was the main reason the earlier RL round failed |
| 11 | Dry run on the Mac with dummy data | catch bugs before the clock starts |

## A3. During the window

| Day | Work | Time |
|---|---|---|
| 1 | setup, speed check (1 vs 8 GPUs), official exam: original vs v3 | ~3 h |
| 2 | full fine-tune (v4 data, plus v3 data for comparison), official exam vs v3 LoRA, learning-rate sweep for GRPO/DPO on ~1,000 validation questions | ~5-8 h |
| 2-4 | real GRPO and DPO runs, 2-3 seeds, overnight; one LoRA GRPO control run | ~40-50 h |
| 4 | final exam (official tests + 1,404 questions + RAG demo) for every model, copy results to the Mac, delete the machine before Dec 5 00:00 UK, README write-up | ~3-5 h |

# B. Backlog from earlier projects (not in the H100 plan unless chosen)

## B1. Housekeeping
- Rotate the Nebius service-account key (part of it was printed to a chat session on 2026-11-29).
- `runs/` is untracked (MLOps and RAG GPU session logs): commit, ignore or delete.
- node0 (old tenant) disk is 99% full: candidates `~/cpt_merged` (15 GB), old trial files under `~/rl/`.

## B2. Finance QA model (`training/qlora_financial/README.md`, "What's next")
- Fair checker inside `verify_finetune.py` itself.
- Calculator at serving time; flag low confidence when the model's number and the calculator's disagree.
- Evaluation extras: promptfoo, AI judge for sentence answers, FinBen, a forgetting check (MMLU subset).
- Serve on lightserve: merge the adapter (lightserve has no LoRA support).
- Training speed: more un-checkpointed layers (fix the probe design flaw first), explain the 15% busy drop, full retrain at K=7.

## B3. RL comparison
- PPO / DPO / GRPO comparison, paused after the learning-rate trials. Replaced by the H100 plan.

## B4. RAG demo (`rag/README.md`)
- v4: train on the agent format so the model can use tools and search.
- XBRL lookup tool.
- Bigger test set than 5 questions (FinanceBench is a public option).

## B5. MLOps (14 items logged at the final review)
1. Nebius billing check (sets the cost rate); step-9 sessions missing from the cost ledger
2. Error-rate alert (the pod-kill test paged nobody)
3. Re-run the drain test, keeping the load pod's log
4. Noisy-neighbour test on the cluster
5. VM-2 A/B 3 (quiet vs isolated-quiet) and a same-size neighbour in both states
6. Kubernetes static CPU manager / Guaranteed pod (never checked)
7. Stronger isolation (isolcpus) decision
8. Network chaos upper bound
9. Cluster Airflow not runnable as deployed (seed a champion + window, or leave parse-only)
10. Quality gate: live-vs-live scoring, per-source rule sized for 300 questions (documented limits)
11. CanaryStale alert in step 9 never checked
12. Cluster pinned to `latest` / `main` (not reproducible)
13. v2's adapter registered with an absolute Mac path
14. Network A/B (backlog only: uvicorn caps somaxconn at 2048)

## B6. Inference ideas
- Tensor parallelism in lightserve, then serving a 70B model vs vLLM.
- Prefill/decode disaggregation at matched hardware.
- Fused FP8 / int8 KV-cache kernels (int8 v1 was slower: unfused quantize/dequantize).

Closed, nothing pending: speculative decoding, CPT (both rounds), Corpus-Prep, AWQ,
vLLM prefill/decode + KV cache dtype.
