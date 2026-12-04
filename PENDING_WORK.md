# Pending work

Written 2026-11-29. Part A is the plan for the free H100 time; part B is the backlog
from earlier projects. Nothing here has been started.

# A. H100 window (Dec 1 00:00 to Dec 5 00:00 UK time)

Nebius tenant `Nebius-Academy-8dj`: one 8x H100 machine, 670 free GPU-hours
(about 84 hours of the whole machine). Hours not used by Dec 5 00:00 UK are lost.
Model: the BASE Meta-Llama-3-8B (decided Nov 29; the grant is for continued pretraining).

**Status Dec 2, 12:00 UK: steps 1-10 DONE**, plus seed repeats, all-weights fine-tunes, weight
mixes and a speed study; results and write-up in `training/cpt_financial/README.md` (December
part). ~290 of 670 GPU-hours used. Still open: step 11 (results are home), keeping any models (no
bucket: lost at teardown), optional extra GPU work, and the teardown (step 12, by Dec 4 12:00 PST).

## A0. Run book (Dec 1-5)

Times are UK / Pacific (PST = UK - 8 h). Every step marked **[go-ahead]** waits for an explicit OK.
Shorthand: `S` = `ssh -i ~/.ssh/nebius_key ubuntu@$IP`; on the machine, commands that download
first load the token: `set -a; . ~/hf_token.env; set +a`.

**Tested on the loader (Nov 30, CPU, tiny 2-layer model):** `--full` trains (all weights change, fp32), scores, saves restart points and the final `model/`; `--resume` from update 10 gives the same losses to every digit. Not testable without GPUs: FSDP, Liger, speed, memory (step 5).

**Already on the disk (`sairamesh-cpt-boot`, loaded on Nov 30 by the small loader machine):**
Python env `~/venv`, base model `~/models/Meta-Llama-3-8B`, filings 2000-2020 (Hugging Face
cache), code `~/lightserve/training`, test-question files, tiny smoke model + fake library `~/smoke`.

| # | When (UK / PST) | Step | Command / check | Time |
|---|---|---|---|---|
| 1 | Nov 30 15:50 PST, then Dec 1 00:00 UK / 16:00 PST | **Swap loader for H100s [go-ahead]**, in two applies (the disk can be attached to only one machine, and one apply might create the H100 before the loader is gone) | `cd terraform/h100_cpt; export TF_VAR_nebius_token=$(nebius --profile academy iam get-access-token)`; at 15:50 `terraform apply -var machine=none` (deletes the loader; disk stays); at 16:00 `terraform apply -var machine=h100` (creates `sairamesh-cpt-h100`, policy STRICT, on the same disk). If STRICT fails, the block isn't open yet: wait 5 min, retry. `IP=$(terraform output -raw ip \| cut -d/ -f1)`; `ssh-keygen -R $IP` if SSH complains | 5 min |
| 2 | +5 min | **Check the machine** | `S nvidia-smi` (8x H100 80 GB); `S '~/venv/bin/python -c "import torch; print(torch.cuda.device_count())"'` = 8; `S df -h /` | 2 min |
| 3 | +7 min | **Send the latest code** | `git ls-files training > /tmp/f; rsync -a --files-from=/tmp/f ./ ubuntu@$IP:~/lightserve/` (plus any new untracked files), and `training/qlora_financial/data/train.jsonl` + `data/v3/` (the exam scorer marks official questions seen in training; v3 = the fine-tune data) | 1 min |
| 4 | +10 min | **Build the library** (CPUs; runs in the background) | `S 'mkdir -p ~/corpus && cp -r ~/lightserve/training/corpus_prep/data/official ~/corpus/ && cd ~/lightserve && nohup ~/venv/bin/python -m training.corpus_prep.prepare_corpus --out-dir ~/corpus --workers 120 > ~/corpus.log 2>&1 &'`. Check: `protected sentences: ... own + 12,375 official`, the contaminated share (~2-4%), total tokens (~5B expected) | ~30-40 min |
| 5 | same time | **GPU smoke run** (GPUs are free while the library builds): real 8B model, FSDP on 8 GPUs, fake library | `S 'cd ~/lightserve && torchrun --nproc_per_node 8 -m training.cpt_financial.pretrain --full --smoke --model ~/models/Meta-Llama-3-8B --corpus-dir ~/smoke/corpus --out-dir ~/smoke/gpu --tokens 30000000 --tokens-per-update 1048576 --per-gpu 4 --lr 2e-5 --warmup 2'`. Look at: memory per GPU (`peak_gib`, must leave room), `tokens_per_s` (sets the main run's size), the restart point and the final `model/` folder written. Then the resume check: delete `checkpoint-20`, rerun with `--resume`: must continue from 10 | ~30 min |
| 6 | ~01:15 / 17:15 | **General text (~15%)**, after step 4 (its size is set from the filings') | `S 'cd ~/lightserve && set -a; . ~/hf_token.env; set +a; ~/venv/bin/python -m training.corpus_prep.general_text --corpus-dir ~/corpus --workers 120'`. Check: budget ~0.9B tokens if the filings are ~5B; `general_stats.json`; decode a page (tried on the loader Nov 30: 160k tokens, reads as normal English) | ~15-30 min |
| 6b | after step 4 | **"Before" check of the base model** (1 GPU, ~10 min; skip if short of time) | `S 'cd ~/lightserve && ~/venv/bin/python -m training.cpt_financial.evaluate --model ~/models/Meta-Llama-3-8B --corpus-dir ~/corpus --out ~/before_base.json'`: 10-K and WikiText scores + 5 "complete this text" answers (the base model has no chat layout); the main read's model gets the same check after | 10 min |
| 7 | ~01:30 / 17:30 | **Learning-rate probes**: 1e-5, 2e-5, 4e-5 on the real library, ~30 min each; pick the lowest 10-K check loss that isn't unstable (no spikes) | ~1.5 h |
| 8 | ~03:00 / 19:00 | **Main read [go-ahead]** | `nohup torchrun --nproc_per_node 8 -m training.cpt_financial.pretrain --full --model ~/models/Meta-Llama-3-8B --corpus-dir ~/corpus --run-name main --tokens N --tokens-per-update 1048576 --per-gpu 4 --lr <probe pick> --warmup 100 --eval-every 100 --save-every <~2.5 h of updates> > ~/main.log 2>&1 &`. N = min(library tokens, measured tokens/s x hours until Dec 3 12:00 UK). It stops itself if the 10-K check score rises 3 checks in a row (the general score is logged, not a stop reason: watch it). Crash: rerun the same line with `--resume` | ~55 h |
| 9 | while it runs | **Watch** | `S 'grep -E "eval_|STOP|Error" ~/main.log \| tail'`, `nvidia-smi`, `df -h /` (2 restart points x ~100 GB). Meanwhile on the Mac: exam scorer (#10) and base-model fine-tune support (#11) | |
| 10 | Dec 3 ~12:00 / 04:00 | **Bf16 copy, fine-tunes, exams** | (1) `merge --base ~/lightserve/training/cpt_financial/outputs/main/model --out ~/models/cpt-bf16`; (2) fine-tune with the v3 recipe and data (`train.py --bf16-base --bf16-adapters --liger --flash-attn --ckpt-skip-layers 7`, `--data-dir .../data/v3`) twice: `--model ~/models/Meta-Llama-3-8B` (control) and `--model ~/models/cpt-bf16`, both with `--chat-template-from meta-llama/Meta-Llama-3-8B-Instruct`; one GPU each, side by side (`CUDA_VISIBLE_DEVICES`); (3) `merge --base <model> --adapter <run>/adapter --out ~/models/<name>` (end-of-turn = stop token); (4) vLLM serves each, `official_eval --model <name>` + `sample_eval` (1,404 questions); v3 as the reference | ~4-6 h |
| 11 | Dec 4 by 12:00 / 04:00 | **Copy results home** (small files only: logs, summaries, scores; the Mac has 14 GB free) | `rsync` of `*/summary.json`, logs, exam results | 15 min |
| 12 | **Dec 4 20:00 / 12:00 latest** | **Delete everything [go-ahead]** | `terraform destroy` in `terraform/h100_cpt/` only (machine, disk, firewall). Models on the disk are lost unless a bucket was arranged. The organiser stops anything still running at Dec 5 00:00 UK | 5 min |

Changed from the first plan: the official exams and the control fine-tune move from Day 1 to after
the main read (the prep time shrank to one day, so the GPUs start reading first). Times are
estimates until step 5 measures the real speed.

## A1. Decisions still open

| # | Decision | Options |
|---|---|---|
| 0 | Grant purpose | **"lightserve: continued pretraining of Llama-3-8B on SEC filings"**. Organiser rules: every VM uses reservation policy STRICT; create only what the run needs, stop/delete when done (anything running after Dec 5 00:00 is stopped); extra disk or bucket must be requested before Dec 1 |
| 1 | Main line | **DECIDED 2026-11-29: full-parameter continued pretraining of BASE Llama-3-8B on 10-K filings 2000-2020 (~5B tokens, estimate), then the v3 fine-tune on top to measure it. GRPO/DPO out.** (Replaces the earlier "full fine-tune + GRPO/DPO".) Sections A2/A3 below still describe the old line and will be rewritten. |
| 2 | Under-1-hour GPU rule | **DECIDED 2026-11-29: paused for the H100 window only** (overnight runs stop themselves and save progress) |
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

# A4. Roadmap: toward expert-level finance QA (if GPU time were plentiful)

Where we are: ~82% on the official exams (fair checker + calculator); human experts ~89-91;
best published systems ~76-85 (other graders). The levers, in order (from the Dec 2 discussion;
the first two are being tried in the H100 window):

| # | Step | Why | Rough cost |
|---|---|---|---|
| 1 | v4 answer format: values with their table row/column → one formula → calculator | the top systems (TAT-LLM, program-of-thought) let a program do the arithmetic; wrong-number picks become visible | data change + fine-tunes, ~25 GPU-h |
| 2 | A 70B model (Llama-3.3-70B) | size helps steadily (TAT-LLM 7B → 70B: +5 exact match on TAT-QA) | ~5-15 GPU-h per add-on fine-tune |
| 3 | Verified worked solutions from a strong reasoning model (8-16 per question, keep only the ones whose calculator answer is right) | Fin-R1's recipe: richer, correct reasoning than our short programs | ~50-200 GPU-h of generation |
| 4 | Synthetic table questions from SEC XBRL data, with exactly computed answers | the 10-K library has no tables; XBRL has the numbers for thousands of companies → millions of examples | data pipeline (days), then fine-tunes |
| 5 | RL (GRPO) at scale with the calculator-checked reward, several seeds, harder questions over time | the other half of Fin-R1's recipe | ~100+ GPU-h |
| 6 | A trained checker ("verifier") that picks the best of many sampled answers | plain voting gave only +0.5; a verifier usually more | a verifier fine-tune + 16× answers per question |
| 7 | Distil the big system back into the 8B (teacher → student) | cheap to serve, runs on lightserve | a fine-tune on the teacher's verified answers |
| 8 | Measure throughout: the papers' graders, an AI judge, a hand audit of wrong gold answers, contamination checks, several seeds | gains must be real | small |

Expected: big system ~88-92% fair, distilled 8B ~85-88%; not 99% (gold-answer errors; experts ~90).

# B. Backlog from earlier projects (not in the H100 plan unless chosen)

## B1. Housekeeping
- ~~Rotate the Nebius service-account key~~ DONE 2026-12-04: new key created, the old one (partly printed on 2026-11-29) deleted.
- ~~`runs/` is untracked (MLOps and RAG GPU session logs)~~ DONE 2026-12-04: ignored in `.gitignore`, kept on the Mac.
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
