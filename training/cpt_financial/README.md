# Continued pretraining: Llama-3-8B reads 10-K reports

Two rounds: **December 2026**, the full-scale run on 8× H100 (this first part), and **October
2026**, the first small runs on one L40S (further down).

## December 2026: the base model reads 21 years of 10-Ks (8× H100)

**What this is.** With four days of free 8× H100 time (a Nebius grant for "continued pretraining of
Llama-3-8B on SEC filings"), the **base** Llama-3-8B (not the chat version) read the whole 10-K
library once: every annual report from 2000 to 2020 after cleaning, **4.95 billion tokens**, plus
**0.87 billion** tokens of everyday web text so it wouldn't forget ordinary English. This time every
weight was trained, not an add-on. Then the question that matters: does a model that has read all
that make a better finance assistant once it's fine-tuned to answer questions?

**Bottom line.**
- **The reading worked as reading.** On 10-K pages it never saw, the model's perplexity fell from
  **3.77 to 2.44 (−35%)**. Its writing now sounds like a real 10-K, and it knows company details
  (asked about Occidental Petroleum, it names its Ingleside facility). The price: everyday English
  got **10.7% worse** (WikiText perplexity 5.75 → 6.37), and general knowledge dipped (MMLU
  65.5 → 62.4; the 50/50 mix below: 64.3).
- **It did not make a better question-answerer.** Fine-tuned the same way, the model that read and
  the one that didn't score **the same** on the official FinQA, ConvFinQA and TAT-QA exams and on
  our 1,404 questions: 82.3% vs. 82.2% (5 runs each, differences far inside the run-to-run spread
  of ~1.5 points). With all weights fine-tuned, the reader is ahead by about 0.4–1.2 points (3 runs
  each), the only hint of a benefit.
- **Why, most likely:** these exams are open-book. The report page comes with every question, so
  they test finding the right table cell and doing the arithmetic, which the base model can already
  learn, not knowing things about companies, which is what reading adds. The same result as in
  October, now with ~29× the reading of October's 200M-token follow-up (233× its first run), all
  weights trained, and proper controls.
- **Two side results worth keeping:** averaging the reader's weights 50/50 with the original
  keeps ~64% of the 10-K gain and avoids ~73% of the forgetting, at no training cost (and scores
  best on the exams, by a hair); and full-model training of Llama-3-8B ran at **75–85k tokens/s on
  8 H100s, ~52% of their theoretical peak** at best, scaling 4 → 8 GPUs at 99.7%.

**The main challenge, in a picture:** a four-day exam where the clock starts whether or not your pen
works. Everything was written and tested on small fake data before the window; the first GPU hours
still found four problems (below), each fixed in minutes rather than hours because each step was
tried small first.

### How it was done

1. **Build the library ("corpus"), 9 minutes on the machine's 128 processors.** The EDGAR-CORPUS
   10-K text for 2000–2020: cleaned, filtered for quality, and with copies and near-copies removed
   (companies copy last year's report and change a few numbers). **Test questions protected
   ("decontamination"):** every filing quoting a sentence from our own test questions or from the
   official FinQA test, ConvFinQA dev or TAT-QA test reports was dropped, 3,050 filings (about 2%),
   so the exams can't be passed by memory. Result: 116,024 filings to read (4.95B tokens) and
   13,770 held out for checking.
2. **Add everyday text ("replay"), 90 seconds.** 868,194 educational web pages (FineWeb-Edu),
   0.87B tokens, sized to be 15% of the reading, so the model keeps practising ordinary English.
3. **Test the machinery (smoke run), then pick the learning speed ("learning-rate probes").** 20
   updates on all 8 GPUs, a forced restart from a save point (losses matched to 4 decimals), then
   three 110-update runs at learning rates 1e-5, 2e-5 and 4e-5. 4e-5 learned the filings only a
   little faster but forgot twice as much everyday English and was unsteady at the start, so
   **2e-5** was used.
4. **The main read, 22.4 hours.** The whole library once (5.82B tokens, 1,421,460 pages of 4,096
   tokens, every page exactly once in shuffled order), 5,553 updates of ~1M tokens each, all
   weights, the model split across the 8 GPUs ("FSDP"). A check every 100 updates; a restart
   point every 600.
5. **Fine-tune for questions, the same recipe for everyone.** Our v3 recipe (34,141 question-answer
   examples, `../qlora_financial/`) on four starting points: the **original** base model
   ("control"), the **reader**, a **50/50 weight mix** of the two, and, for reference, our October
   **v3** (Meta's Instruct model + the same recipe). Both fine-tune styles: the usual small
   **add-on** (LoRA, one GPU, ~2 h) and **all weights** (8 GPUs, ~23 min). Each repeated with
   different random seeds (5 runs per side for the add-on, 3 for all weights), because one run
   alone can be 1.5 points lucky or unlucky.
6. **Exams.** Every model answered the official **FinQA test** (1,147 questions), **ConvFinQA dev**
   (1,490 conversation turns; its test answers are private) and **TAT-QA test** (1,663), scored
   with our two checkers: the **1% checker** (the final number within 1% of the answer; text
   answers: the same words) and the **fair checker plus a calculator** that redoes the
   written-out arithmetic; and our own **1,404** test questions. Served by vLLM, one model per GPU;
   each exam took about 2 minutes. Neither is the papers' own grader (their exact-match /
   execution-accuracy scripts, or an AI judge), so published scores compare only roughly.

### Reading: before and after

The same 200 held-out 10-K pages and the WikiText-2 test set for both models. Lower is better.

| Text (perplexity) | Original base model | **After reading** | Change |
|---|---|---|---|
| **10-K pages never read** | 3.77 (loss 1.327) | **2.44** (loss 0.891) | **−35%** |
| Everyday English (WikiText-2) | 5.75 (loss 1.750) | 6.37 (loss 1.852) | +10.7% (worse) |

**During the read** (the check every 100 updates, `results/h100/main_read_checks.csv`): the 10-K
loss fell steadily, 1.275 → 1.013 by update 2,000 → 0.891 at the end, flattening as the learning
rate wound down. The everyday-English loss rose early (1.750 → 1.860 by update 2,000), then stayed
flat and even eased to 1.851: the forgetting happened in the first third, and the 15% everyday text
held it in place after that.

**What it writes.** Three openings about Occidental Petroleum, completed by each model
(`results/h100/compare_oxy.json`): the reader writes like a real 10-K ("cash receipts from the sale
of oil, NGLs, condensate, natural gas, chemicals and midstream services") where the original falls
apart into "$1, 1, 1, 1…" or wrongly says Occidental refines oil; the reader also names Ingleside, a
real Occidental facility. **Both invent dollar figures** (2019 revenue: the original says $22.5B,
the reader $10.5B; it was about $21B, mainly from buying Anadarko, which neither mentions).
Reading taught the style and the gist, not exact numbers.

### Fine-tuned: the exams

Mean ± spread across seeds (n = number of runs). Official = all 4,300 official questions together.

| Starting model, fine-tune style | n | Official, fair + calculator | Official, 1% checker | Our 1,404 questions |
|---|---|---|---|---|
| Original (control), add-on | 5 | 82.2 ± 0.5 | 77.2 ± 0.5 | 80.1 ± 0.7 |
| **Reader**, add-on | 5 | 82.3 ± 0.4 | 76.5 ± 0.3 | 80.2 ± 0.8 |
| 50/50 mix, add-on | 3 | **82.6** ± 0.0 | **77.6** ± 0.1 | **80.5** ± 0.4 |
| Original (control), all weights | 3 | 80.3 ± 0.5 | 69.0 ± 0.3 | 77.9 ± 1.2 |
| **Reader**, all weights | 3 | 80.7 ± 0.4 | 70.1 ± 0.6 | 79.1 ± 1.0 |
| 50/50 mix, all weights | 1 | 80.4 | 69.1 | 78.2 |
| v3 (Instruct + add-on, October) | 1 | 81.6 | 74.3 | 80.9 |

Per exam (fair + calculator, add-on): ConvFinQA 88.7 vs. 88.5, FinQA 79.7 vs. 79.9, TAT-QA 78.1 vs.
78.4 (control vs. reader). Every model's per-exam summaries are in `results/h100/exams/`.

- **Add-on fine-tune: a tie.** +0.1 on both main scores. On the 1% checker, which grades the
  model's own final number without the calculator, the reader is 0.6 behind (consistent across 5
  runs): slightly worse arithmetic in its head, which the calculator evens out.
- **All-weights fine-tune: a small edge for the reader**, +0.4 / +1.1 / +1.2 points, in the same
  direction on all three scores. Three runs each: a hint, not a measurement.
- **All weights is worse than the add-on here** (−2 fair + calculator, −8 on the 1% checker). It isn't the answer format
  (same length, same decimals, same "Answer:" line; `results/h100/scripts/fmt.py`): the all-weights
  models write the right steps but get the final number wrong more often (gold −35.0: add-on
  −35.0, all weights −34.0). The calculator redoes the arithmetic from the steps, hiding most of
  it. One pass at learning rate 1e-5 cost some arithmetic skill; other settings weren't tried.
- **The base model fine-tunes as well as Meta's chat model:** control 82.2 vs. v3 81.6. For this
  task Meta's own chat training isn't needed.
- **A single run would have misled.** The first reader run (seed 42) was its worst of five, 1.7
  points under the first control run on our questions; with five runs each the gap is 0.1.

After these exams: a new answer format, a 70B model, majority voting, RL and the papers' own
graders were tried on top; see *December: four ways to go past v3* in
`training/qlora_financial/README.md` (only the 70B helped: 85.4). On the last day, RL on unseen
questions and learning from the 70B's word probabilities were tried on the 50/50 mix (82.8 and
83.0 ± 0.4 vs. 82.6, neither beyond chance), and the 70B's serving speed was measured; see
*December, last day* there.

### Weight averaging (no training)

| Model (perplexity) | 10-K pages | WikiText-2 |
|---|---|---|
| Original | 3.77 | 5.75 |
| 25% reader + 75% original | 3.36 | 5.80 |
| **50% + 50%** | **2.92** | **5.92** |
| 75% + 25% | 2.57 | 6.11 |
| Reader | 2.44 | 6.37 |

Each weight = α × reader + (1 − α) × original (`average.py`). The 50/50 mix keeps ~64% of the 10-K
gain (in perplexity) and avoids ~73% of the forgetting, and fine-tunes to the best exam scores of
all, though only by 0.3–0.4 points.

### Did it forget? Three standard tests

WikiText perplexity says the reader got 10.7% worse at everyday English, but perplexity isn't a
skill. So on the last day, before any fine-tune, the five models sat three standard
general-knowledge tests (the Open LLM Leaderboard v1 settings, `lm-evaluation-harness` 0.4.13
with vLLM): **MMLU** (57 school and university subjects, 5 worked examples first), **ARC-Challenge**
(grade-school science, 25 examples), **HellaSwag** (pick the sensible end of a sentence, 10
examples). Percent right; the ± is one standard error.

| Model | MMLU (± 0.4) | ARC-Challenge (± 1.4) | HellaSwag (± 0.4) |
|---|---|---|---|
| Original (base Llama-3-8B) | 65.5 | 59.1 | 82.3 |
| 25% reader + 75% original | 65.1 | 58.1 | 82.2 |
| **50% + 50%** | **64.3** (−1.2) | 57.5 | **82.1** (−0.2) |
| 75% + 25% | 63.4 | 57.7 | 81.6 |
| Reader | 62.4 (−3.1) | 57.5 | 81.1 (−1.2) |

- **Real but modest forgetting.** The reader lost 3.1 points of MMLU (about 8 standard errors) and
  1.2 of HellaSwag. ARC moved less than its own error, so it can't tell the models apart.
- **The 50/50 mix keeps most of it back**: −1.2 on MMLU, nothing measurable on HellaSwag. Together
  with its 10-K gain and its exam scores, it stays the model to use.
- **The cost grows steadily with the reader's share**, matching WikiText: 0.4, 1.2, 2.1, 3.1 MMLU
  points for 25, 50, 75, 100% reader.

Per-test results: `results/h100/forget/` (ARC and HellaSwag: `acc_norm`, as the leaderboard
reports them); script `results/h100/scripts/forget.sh`.

### Reading with worked exercises (last night): no help either

**The question.** Plain reading didn't make a better question-answerer. Published work ("Adapting
LLMs via Reading Comprehension", "Instruction Pre-Training", Cheng et al. 2023/2024) found that
reading helps tasks once each page is followed by questions and answers about it. Would that work
here?

**How.**
1. **Write exercises** (`exercises.py synth`). Llama-3.3-70B-Instruct (8-bit, two 4-GPU copies)
   wrote up to 4 exercises for each of 40,000 library passages (~1,200 tokens, at least 6 amounts
   that aren't years): up to 3 arithmetic ones in the fine-tune's step format, 1 answered by a
   phrase or number copied from the passage. **37 minutes.**
2. **Check every one** (`verify`). Arithmetic: every number in the steps is in the passage, the
   calculator (`qlora_financial/calculator.py`) runs the steps, and its result matches the stated
   answer within 1%. Copied answers: really in the passage. **99,075 of 160,503 kept (62%)**;
   passages with at least 2 kept: 31,802 (92,334 exercises). Two trials of 200 passages found
   what to fix first: the model copied the example numbers from its instructions, did arithmetic on
   years, and wrote valid steps in forms the calculator didn't read ("divide X by Y", "$129
   million"); keep rate 12% → 60%. A sample: `results/h100/exercises/exercises_sample200.jsonl`.
3. **Read** (`pretrain.py --full`, all weights, 8 GPUs, 232 updates, ~14 min each). Three arms, the
   same size (60.6M tokens: 42.4M of 10-K text, 18.2M of web text):
   - **E**: the reader + the passages *with* their exercises;
   - **P**: the reader + the *same passages plain* (topped up with other pages to the same size);
   - **B**: the original model + the passages with exercises.
4. **Fine-tune and sit the exams** as every other model here (v3 add-on; 3 / 3 / 2 runs).

**Results** (official exams, fair checker + calculator):

| | Runs | All | ConvFinQA | FinQA | TAT-QA | Our 1,404 |
|---|---|---|---|---|---|---|
| **E**: reader + pages with exercises | 3 | 82.45 ± 0.12 | 88.7 | 80.0 | 78.5 | 79.9 |
| **P**: reader + the same pages plain | 3 | 82.49 ± 0.06 | 88.8 | 79.8 | 78.7 | 79.3 |
| **B**: original + pages with exercises | 2 | 82.35 | 89.0 | 80.6 | 77.6 | 80.4 |
| *Control / reader / 50-50 mix (above)* | 5 / 5 / 3 | 82.2 / 82.3 / 82.6 | | | | |

- **The exercises made no difference.** Question by question, each E run against its P partner:
  114/125, 128/128, 127/124 fixed/broken (p = 0.52, 1.00, 0.90). B against the control runs:
  137/137, 110/127 (p = 1.00, 0.30).
- **One small, consistent cost:** TAT-QA exact match (the papers' grader, with the calculator) is
  1.6 points lower with exercises in all three pairs (E 71.5 vs. P 73.1). Possibly the copied-phrase
  answers changing how text answers are written; not checked further.
- **Reading scores and general knowledge** (perplexity on 10-K pages / WikiText; MMLU / ARC /
  HellaSwag):

  | | 10-K | WikiText | MMLU | ARC | HellaSwag |
  |---|---|---|---|---|---|
  | Reader (start of E, P) | 2.44 | 6.37 | 62.4 | 57.5 | 81.1 |
  | E | 2.57 | 6.52 | 61.1 | 58.8 | 81.5 |
  | P | 2.58 | 6.52 | 61.9 | 57.3 | 81.5 |
  | Original (start of B) | 3.77 | 5.75 | 65.5 | 59.1 | 82.3 |
  | B | 3.67 | 6.02 | 62.8 | 61.3 | 81.8 |

  The short extra read **cost** a little everywhere: restarting at the full learning rate (2e-5)
  jolts the weights, and 232 updates don't settle them (B lost 2.7 MMLU points after only 60M
  tokens, as much as the 5B-token reader). E and P read 10-K text equally well, so the exercises
  themselves are the only difference between them.

**Reading it.** Three likely reasons, all pointing the same way as the plain reading:
1. **No tables.** The library has only the prose of each report (tables were dropped when it was
   built), so the exercises practised arithmetic on numbers in sentences; the exams are mostly
   tables.
2. **The fine-tune already teaches the skill.** v3 trains exactly "find the number, do the
   arithmetic" on 34,000 real exam-style questions. Practice beforehand adds little to that.
3. **Small.** 92k exercises (~4M tokens) in 60M tokens of reading; the published results read
   billions of tokens this way, and measured models without a task fine-tune afterwards.

**Technical details.** `exercises.py` (`synth`: vLLM, temperature 0.7, 600 tokens, 256 requests
in flight; `build`: library-format token files, the plain arm topped up with other passages;
`verify`, `parse` with `_tidy_steps`; 17 tests in `tests/test_exercises.py`). Reading: `pretrain.py
--full --tokens 60569932 --tokens-per-update 262144 --per-gpu 4 --lr 2e-5 --warmup 30
--eval-every 125 --save-every 0`. **A disk lesson:** the first E run finished training, then the
trainer's own end-of-run restart point (~90 GB) filled the disk before the model was saved;
`--save-every 0` now turns restart points off entirely, and the merged fine-tunes were tested and
deleted 2 at a time. Results: `results/h100/exercises/` (counts, checks, exam table, paired tests,
the queue log), `results/h100/exams/mid*`, `results/h100/forget/mid_*`; scripts `synth.sh`,
`midrun.sh`, `mid.sh`, `midft.sh`.

### Training speed on 8× H100

Full-model training of Llama-3-8B (fp32 master weights, bf16 compute, FSDP), 1M tokens per update,
pages of 4,096 tokens, median of 17 updates after 3 warm-up ones (`pretrain.py --bench 20`):

| GPUs | Pages per GPU | Recompute in-between values? | tokens/s | Peak memory per GPU |
|---|---|---|---|---|
| 8 | 4 (the main read) | yes | 75,100 | 55 GiB |
| 8 | 2 | yes | 71,000 | 41 GiB |
| 8 | 8 | yes | out of memory | (the fp32 word scores alone: 15.7 GiB) |
| 4 | 4 | yes | 37,700 | 66 GiB |
| 2 | 4 | yes | out of memory | |
| 8 | 1 | no | 76,600 | 50 GiB |
| **8** | **2** | **no** | **85,200** | 73 GiB |
| 8 | 4, `torch.compile` | yes | 62,000 | 40 GiB |

- **Scaling 4 → 8 GPUs: 99.7%** (37,700 × 2 = 75,400 vs. 75,100). The GPUs' fast links make
  splitting the model nearly free.
- **Best setting ~52% of the GPUs' peak** ("MFU": 6 × 8.03B parameters × 85,200 tokens/s ÷ 8 ×
  989 TFLOP/s; counting attention adds a few points). Not recomputing saves ~13% but leaves only
  ~6 GiB spare, which is why the read used the safer setting: it would have taken ~20 h, not 22.4.
- **`torch.compile` was 17% slower** here (it saved memory); not investigated.
- **The word-score table limits the batch.** With Liger's fused loss turned off (it crashes under
  FSDP, below), the model writes out all 128,256 word scores for every position in fp32, and that
  table, not the model, ran out of memory at 8 pages per GPU.

### Problems found on the GPUs, and fixes

1. **A missing system package.** Liger's GPU code compiles a small helper on first use and needs
   Python's header files (`python3.12-dev`), absent from the machine image (October's lesson 9,
   again). Now in `setup_h100.sh`.
2. **A crash after 10 good updates (illegal memory access).** Liger's fused loss reads the output
   layer's weights without running that layer, so FSDP never gathers them from the other GPUs; it
   worked by luck until a save rearranged memory. FSDP's own warning pointed at it. Fix: the
   ordinary loss under FSDP (TRL does the same by itself).
3. **37% of the library would never have been read.** Pages came from random spots, fine for
   October's small slices; reading as many pages as the library holds that way misses 1/e of it and
   reads a quarter twice. Now each file is cut into back-to-back pages, all shuffled. Side effect,
   caught from a mismatch: the check pages use the same picker, so they changed too, and the
   "before" measurement had to be redone on the new pages (3.77, not the 4.08 first measured).
4. **A save that never finished.** Saving an all-weights fine-tune, three GPUs queued their pieces
   for the first one and exited before the hand-over completed; the first waited forever (a stack
   snapshot with `py-spy` showed it stuck on the 2nd of 291 weights). Fix: everyone waits at the end
   (`wait_for_everyone()`). The main read used the same save and got lucky; fixed there too.
5. **Version pin.** FlashAttention for the fine-tune needs the `kernels` package below 0.19
   (`0.18.2`); vLLM goes in its own environment, since it brings its own PyTorch.
6. **My own queue scripts, twice.** A bare `wait` after starting vLLM servers in the background
   never returns (servers don't end), which held the overnight queue for 22 minutes; and an old
   launcher I believed stopped was still waiting and started re-running finished exams (caught 6
   seconds in, nothing overwritten). Lesson: wait on the exact jobs, and confirm stopped processes
   by their ID.

### Time and cost

About **36 hours of the machine (~290 of the 670 GPU-hours)** for everything above: the main read
22.4 h; library, setup, smoke and probes ~3 h; 20 fine-tunes (13 add-on, 7 all-weights) and 21
exam rounds the rest, many in parallel. Free under the grant; at the public on-demand price ($4.50 per GPU-hour, 2026-11) it would
have been about $1,300.

### What this does and doesn't show

- **Does:** continued pretraining on a 5B-token domain library makes Llama-3-8B a much better
  predictor of that domain's text, at a measurable cost in general text; and for page-provided
  finance QA, it neither helps nor hurts once fine-tuned with a small add-on (5 seeds each).
- **Doesn't:** whether the reading helps where knowledge matters. A **closed-book** test (questions
  about companies without the report) would show that; it wasn't built. Nor: other learning rates
  or more passes for the read, other settings for the all-weights fine-tune (whose arithmetic loss
  may be fixable), or a bigger general-text share.
- **The October hint, checked.** October's lighter reading also tied (74.0 vs. 75.0, one run each).
  Now, with ~29× the reading and repeated runs, the answer holds.

### Run it

On an 8× H100 machine (`terraform/h100_cpt/`, then `setup_h100.sh`), from the repository root, with
`~/hf_token.env` loaded. The exact commands, with times, are in `../../PENDING_WORK.md` (run book
A0); the overnight queues that ran the fine-tunes and exams are in `results/h100/scripts/`.

```
python -m training.corpus_prep.prepare_corpus --out-dir ~/corpus --workers 120          # 9 min
python -m training.corpus_prep.general_text --corpus-dir ~/corpus --workers 120          # 90 s
torchrun --nproc_per_node 8 -m training.cpt_financial.pretrain --full --model ~/models/Meta-Llama-3-8B \
    --corpus-dir ~/corpus --out-dir ~/cpt --run-name main --tokens 5822300160 --tokens-per-update 1048576 \
    --per-gpu 4 --lr 2e-5 --warmup 100 --eval-every 100 --save-every 600                  # 22.4 h
python -m training.cpt_financial.merge --base ~/cpt/main/model --out ~/models/cpt-bf16    # 16 GB copy
python -m training.cpt_financial.evaluate --model ~/models/cpt-bf16 --corpus-dir ~/corpus --out after.json
python -m training.cpt_financial.average --reader ~/models/cpt-bf16 --original ~/models/Meta-Llama-3-8B \
    --alpha 0.5 --out ~/models/mix50
# fine-tune (add-on, 1 GPU ~2 h; --full + torchrun on 8 GPUs ~23 min), then merge, serve, exams:
python -m training.qlora_financial.train --model ~/models/cpt-bf16 --run-name reader --seed 1 \
    --data-dir training/qlora_financial/data/v3 --bf16-base --bf16-adapters --liger --flash-attn \
    --ckpt-skip-layers 7 --chat-template-from meta-llama/Meta-Llama-3-8B-Instruct
python -m training.qlora_financial.official_eval --url http://localhost:8000 --model reader --out-dir exams/reader
# speed test: 20 updates, no saves
torchrun --nproc_per_node 8 -m training.cpt_financial.pretrain --full --bench 20 --per-gpu 2 --no-act-ckpt ...
```

### Technical details

- Model `meta-llama/Meta-Llama-3-8B` (base); chat layout for the fine-tunes borrowed from
  `Meta-Llama-3-8B-Instruct` (`--chat-template-from`), the end-of-turn marker's rows copied from
  end-of-document (`init_chat_rows`), both end markers as stop tokens.
- Main read: AdamW, peak lr 2e-5, cosine, 100 warm-up updates, 1,048,576 tokens per update (8 GPUs ×
  4 pages × 8 rounds), fp32 master weights with bf16 compute, FSDP full shard per decoder layer with
  activation checkpointing, Liger kernels without the fused loss; 80,542 s, 72,289 tokens/s average
  including the 56 checks, peak 55.0 GiB per GPU.
- All-weights fine-tune: lr 1e-5, cosine, 50 warm-up, 16 examples per update (8 GPUs × 1 × 2),
  fp32 master weights, one epoch (2,134 updates).
- Library: years 2000–2020 of EDGAR-CORPUS; removed 5,370 exact and 11,496 near copies, 3,938 with
  repeated lines, 1,003 too short, 3,050 contaminated (`results/h100/library_stats.json`).
- Files: `average.py` (weight mixes), `pretrain.py --full / --bench` (all-weights reading, speed
  tests), `merge.py` (bf16 copies, add-on merges), `setup_h100.sh`; `results/h100/`: before/after
  scores, mixes, learning-rate probes, the read's check curve, speed tests, every model's exam
  summaries, the Occidental samples, and the queue and analysis scripts. Not in git: the models
  (read model 30 GB, 16 GB copies, 20 fine-tunes), the 90 GB restart point, all answers (the
  Mac's git-ignored `outputs/h100/` has the official exams' answers and logs, 34 MB).

---

# October 2026: first runs (Instruct, one L40S)

**What this is.** A first "continued pretraining" run: the chat model we fine-tune elsewhere in this
repo (Llama-3-8B-Instruct) simply **reads** 25 million tokens of SEC 10-K annual-report text, about
1.6% of the library built in `../corpus_prep/`, so it becomes more fluent in financial writing. It
learns through small add-on layers (LoRA), the same kind our fine-tune uses, while the model itself
stays frozen. We then measure, before and after, how well it predicts text it never read, and
whether it is still a good chat model.

**Bottom line.** Reading made 10-K text clearly more predictable for the model (perplexity
−22.7%), but it did **not** make the finance assistant better: our usual fine-tune, redone on top of
the reading model, scored **74.0%** on the same 200 test questions where the original fine-tune (v2,
`../qlora_financial/`) scored **75.0%**, a difference well within run-to-run noise. At this scale
(25M tokens, small add-on layers, one run each), continued pretraining was not worth its cost for
this task. Details in *Did reading help the finance assistant?* below.

**Follow-up (2026-10-11).** A second run read 8× more (200M tokens) with a 4× bigger add-on, on two
GPUs: 10-K perplexity fell further, 3.73 → **3.40** (−29.6% vs. the original model), while Wikipedia
barely moved (6.78 → 6.70), so the extra gain is almost all 10-K-specific. Each extra stretch of
reading helped less than the one before. Whether this helps the finance assistant is **not tested
yet** (it needs the fine-tune on top). Details in *Follow-up: 8× more reading* below.

## The result

Measured on text the model never trained on: 200 pages (819,200 tokens) from Corpus-Prep's
held-out **check pile**, and the 70-page WikiText-2 test set (ordinary Wikipedia articles).
"Loss" is the model's average surprise at each next token; "perplexity" is e^loss, roughly how
many options it hesitates between. **Lower is better.**

| Text | Before (loss / perplexity) | After (loss / perplexity) | Perplexity change |
|---|---|---|---|
| **10-K reports (check pile)** | 1.5748 / 4.83 | **1.3170 / 3.73** | **−22.7%** |
| Wikipedia (WikiText-2 test) | 2.0473 / 7.75 | 1.9138 / 6.78 | −12.5% |

So on unseen annual-report text the model now hesitates between about 3.7 likely next tokens
instead of 4.8. And it did **not** get worse at ordinary text: it got better too (next section).

**Still a chat model.** Five fixed questions, answered greedily (always the most likely word) before
and after, in `results/before.json` and `results/after.json`: the answers are still correct and
well formed. "What is the capital of Australia?" gets the identical answer (Canberra). The other
four are reworded: the revenue-growth answer still computes 25% (now opening with "A simple one!"),
the haiku is still 5-7-5, and the operating vs. net income and job-interview answers are still
clear and structured (answers stop at 120 tokens, so the long ones end mid-sentence, before and
after alike). Five questions are a sanity check, not a measurement of chat quality.

## What this does and doesn't show

**The surprise: Wikipedia got easier too.** Reading 10-K reports was expected to leave general
text unchanged or slightly worse ("forgetting"). Instead WikiText perplexity fell 12.5%. A likely
explanation, **not tested**: the Instruct model was trained mostly to chat, which leaves it a little
out of practice at predicting plain running text; 25M tokens of plain prose, on any topic, give
some of that practice back. If so, part of the 10-K gain is that same general recovery, not
financial knowledge.

**There is still a 10-K-specific part.** The 10-K loss fell about twice as much as the Wikipedia
loss (0.2578 vs. 0.1335). But "10-K-specific" is broader than "knows more finance": the check pile
comes from the same collection as the reading, so the model also learned that collection's style
(section headings like "Item 7.", the standard legal phrasing, how this dataset lays out text).

**How the two could be separated (not done, and now less important):** a control run, where the
same model reads 25M tokens of general text with identical settings (from a general web collection,
not Wikipedia, so the WikiText check stays fair). The difference on the 10-K check pile would be the
10-K-specific gain (finance knowledge and this collection's style together, which this kind of
measurement can't pull apart). But the test that matters, the fine-tune redone on top, showed no
gain in answers (next section), so this control would only explain a perplexity gain that didn't
reach the task.

## Did reading help the finance assistant?

**How it was tested.** The reading add-on was folded into the model's weights (`merge.py`). A check
confirmed nothing changed: the merged model's 10-K loss was 1.3169 vs. 1.3170 with the add-on
attached, and all 5 chat answers were word-for-word identical (`results/merged_check.json`). Then
v2's exact fine-tuning command ran on the merged model (same data, seed, settings, 2,134 steps), and
`verify_finetune.py` scored it on the same 200 numeric test questions with the same strict scorer.
The only difference from v2 is the starting model.

| | v2 (from the original model) | **New (from the reading model)** |
|---|---|---|
| **Accuracy, all 200** | 75.0% (150) | **74.0% (148)** |
| ConvFinQA (89) | 84.3% | 84.3% |
| FinQA (46) | 67.4% | 63.0% |
| TAT-QA (58) | 63.8% | 63.8% |
| financial-qa-10K (7) | 100% | 100% |
| Final eval loss | 0.425 | 0.4296 |
| Training time (incl. 9 eval passes) | 3 h 00 min | 2 h 59 min |

**Question by question:** 12 were right only in v2, 10 only in the new model, and 115 of the 200
answers were word for word the same. A sign test on the 22 disagreements gives p = 0.83: no
evidence of any difference, the same kind of back-and-forth as v1 vs. v2 (11 vs. 12).

**Reading alone, with no fine-tune.** The same scoring also covers the two starting models: the
read-only model got 35.5% (71) vs. the original Instruct model's 32.0% (64), with 20 questions right
only after reading and 13 only before (p = 0.30): a slight hint at most, not a measured gain. (It
lost 2 of the 7 easy 10-K questions while gaining on the other three datasets.)

**What it likely means** (interpretations, not tested): the fine-tune, 34,141 question-answer
examples, brings both starting points to the same place, so whatever fluency the reading added
doesn't turn into extra right answers; and predicting report text is a different skill from what
these questions demand, the step-by-step arithmetic where the fine-tuned model still slips
(`../qlora_financial/README.md`). **Conclusion:** for this task, at this scale, the reading step
cost about 3.5 hours of paid GPU time (the reading session, 2026-10-07) for no measurable benefit.

## Follow-up: 8× more reading

**Why.** The first run was small: 25M tokens through a rank-16 add-on. Maybe the model just hadn't
read enough, or the add-on was too small to hold what it read. So a second run (2026-10-10/11)
read **200M tokens** (8×) through a **rank-64** add-on (4×, alpha 128, same 2:1 ratio as before),
on **two GPUs**. Everything else stayed the same: 16 pages per update (3,052 updates), learning rate
1e-4 with a cosine decay (warm-up 100 updates instead of 20, to suit the longer run). The model was
scored on both check sets **every 250 updates while training**, to catch forgetting as it happened.

| Text (perplexity, lower is better) | Original | 25M run (rank 16) | **200M run (rank 64)** |
|---|---|---|---|
| **10-K reports (check pile)** | 4.83 | 3.73 (−22.7%) | **3.40 (−29.6%)** |
| Wikipedia (WikiText-2 test) | 7.75 | 6.78 (−12.5%) | 6.70 (−13.5%) |

Same pages as before, so the numbers compare directly (losses: 10-K 1.2245, Wikipedia 1.9020;
`results/run_200m_r64/after.json`). Against the 25M run, 10-K perplexity fell another 8.8%, while
Wikipedia fell only 1.2%.

**Check by check** (loss, lower is better; each 250 updates is ~16.4M tokens;
`results/run_200m_r64/eval_history.json`). "Learning rate" is the step size as a share of its peak:

| Update | 250 | 500 | 750 | 1000 | 1250 | 1500 | 1750 | 2000 | 2250 | 2500 | 2750 | 3000 | 3052 (end) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **10-K** | 1.3066 | 1.2861 | 1.2727 | 1.2595 | 1.2487 | 1.2406 | 1.2340 | 1.2286 | 1.2260 | 1.2248 | 1.2245 | 1.2245 | 1.2245 |
| Wikipedia | 1.9082 | 1.9044 | 1.9062 | 1.9052 | 1.9029 | 1.9028 | 1.9035 | 1.9030 | 1.9020 | 1.9018 | 1.9018 | 1.9020 | 1.9018 |
| Learning rate | 99% | 96% | 89% | 79% | 67% | 54% | 41% | 28% | 17% | 8% | 3% | 0% | 0% |

- **The 10-K gain slowed down:** −0.047 from update 250 to 1000, −0.031 from 1000 to 2000, −0.004
  after that. The flat end (1.2245 three times) is mostly the learning rate reaching zero, as the
  schedule intends: the model barely changes then, whatever it reads. So this run can't say what
  *another* 200M tokens would add, only that each stretch here added less than the one before.
- **No forgetting:** Wikipedia stayed within 1.902–1.908 the whole run, and slightly improved.
  Training would have stopped itself if either loss rose 3 checks in a row; it never came close:
  Wikipedia rose three times by at most 0.002 (500 → 750, 1500 → 1750, 2750 → 3000), never twice in a row.

**What this does and doesn't show.**
- **The extra gain is 10-K-specific.** Compared with the 25M run, the 10-K loss fell another 0.0925,
  Wikipedia only 0.0118. This fits the untested idea from the first run (the model getting back into
  practice at plain text): Wikipedia was already at 1.908 by the first check, better than the whole
  25M run's 1.914, then hardly moved, while the 10-K loss kept falling. As before, "10-K-specific"
  includes this collection's style, not only finance knowledge.
- **Rank 64 vs. rank 16 isn't separated.** The first check (update 250, ~16M tokens) already beat
  the 25M run's final 10-K loss (1.3066 vs. 1.3170), which hints that the bigger add-on learns faster.
  But the two runs also differ in learning-rate schedule, so that's a hint, not a measurement.
- **The assistant wasn't tested.** Whether this helps on the 200 questions (v2: 75.0%) needs the
  fine-tune redone on top, which wasn't run.

**Still a chat model.** The same five questions: "What is the capital of Australia?" gets the
identical answer (Canberra); the other four are reworded but still right: growth still 25%, the
haiku still 5-7-5, the two longer answers still clear and structured.

**Speed and cost.** Two L40S machines (one GPU each, working in step, "DDP"), **10 h 48 min** by the
trainer's clock for 199,999,488 tokens (48,828 pages): **5,140 tokens/s**, peak GPU memory
**33.0 GiB** of 44.4, no interruptions. That time includes the 13 checks (871 s in all); without them,
~5,260 tokens/s. About **$21** for the run (two interruptible machines at ~$0.95/h each), plus
the setup and the short test runs before it. It's 1.9× the first run's 2,685 tokens/s, but that's not a clean
two-GPU scaling number: the add-on is 4× bigger here (the fine-tune's measured figure is 1.86×,
`../qlora_financial/profiling/report.md`).

**Which add-on was scored.** The add-on saved at the end (update 3052) is the one in `after.json`.
The trainer also kept the save point with the best 10-K check (update 2750); the two differ by
0.00003 in 10-K loss (1.22447 vs. 1.22450), so the choice doesn't matter here.

## How it was trained

- **Reading material:** 6,103 "pages" of 4,096 tokens (25.0M tokens) cut from random places in
  Corpus-Prep's 16 study files, fixed by a seed so the run can be repeated. A page may run from the
  end of one report into the next; the end-of-document marker sits between them.
- **Learning:** LoRA add-on layers (rank 16, on all 7 projections of each layer, as in our
  fine-tune), kept in 16-bit (bf16) like the model. 382 updates of 16 pages (~65,500 tokens) each,
  learning rate 1e-4 with a 20-update warm-up and a cosine decay.
- **Speed settings, all measured earlier in `../qlora_financial/profiling/report.md`:** bf16
  add-ons, Liger fused kernels, and gradient checkpointing switched off for 8 of the 32 layers.

**Speed and cost.** One L40S, **2 h 35 min** (9,309 s by the trainer's own clock) for 24,997,888
tokens (6,103 pages): **2,685 tokens/s**, steady at about 24.4 s per update from start to finish.
Peak GPU memory **31.7 GiB** of 44.4. That's comparable to our best fine-tuning setting (2,579
tokens/s with FlashAttention; the token mixes differ), with no special attention setup: these pages
have **no padding**, so there is no mask and PyTorch picks its fast flash kernel by itself. A
forward-pass profile of one page confirmed it: `pytorch_flash::flash_fwd_kernel`, 32 times (once
per layer), and no memory-efficient kernels. (`results/summary.json` says 25,034,752 tokens and
2,688 tokens/s: it counted the last update as 16 pages, but it had only 7.)

**Training loss** (average surprise on the pages being read, logged every 5 updates): 1.59 at the
start, then by quarter of the run 1.406 → 1.352 → 1.335 → 1.334, ending at 1.31. Almost all the
drop happens in the first half; the second half barely moves. That hints that more of the same
reading, at these settings, would add little, but it was not tested.

## Lessons and run notes

1. **No padding, no mask, fast attention for free.** The fine-tune needed extra work (padding-free
   batches plus a downloaded FlashAttention kernel) to escape PyTorch's slower attention kernel.
   Fixed-length pages cut from one long token stream have no padding at all, so the fast kernel is
   chosen automatically.
2. **The right "end of document" marker matters.** The pages contain Llama-3's `<|end_of_text|>`
   between reports, not the Instruct tokenizer's default `<|eot_id|>` ("end of a chat turn"); see
   `../corpus_prep/`.
3. **A safeguard, not a tested fix.** `pretrain.py` calls `enable_input_require_grads()`, the
   standard step when gradient checkpointing runs on a frozen model with LoRA. The run was not
   tried without it.
4. **To see which kernel runs, a forward pass is enough.** My first check script ran one page
   forward *and* backward without checkpointing and ran out of memory. Attention picks its kernel in
   the forward pass, so a forward-only profile answered the question with little memory.
5. **Measure with the trainer's own clock, and count what was really read.** The smoke run's
   summary reported 2,056 tokens/s because my timer included 145 s before training started (cause
   unknown; it didn't recur in the full run, where my timer and the trainer's agreed within 6 s).
   The full run's summary also overcounted tokens (the partial last update, see above).
   `pretrain.py` now uses the trainer's own `train_runtime` and counts pages actually read; the
   200M run confirmed it: 199,999,488 tokens, exactly its 48,828 pages (the last update held 12).
6. **About 28 idle minutes.** Training ended at 00:20 UTC, but my background check only reported it
   at 00:48 (the cause wasn't found), so the node sat idle and billed for ~28 minutes before the
   "after" measurement and shutdown.

From the 200M run:

7. **Two machines: DDP, not FSDP.** FSDP splits the model itself across GPUs and passes its pieces
   back and forth every layer; between two machines on an ordinary ~1.5 GB/s network that was
   estimated slower than one GPU. DDP keeps a full model on each GPU and only shares the add-on's
   updates, so it was used instead.
8. **Test the restart before the long run.** Interruptible machines can be taken back at any time,
   so a short run was killed on purpose at update 12 and restarted with `--resume`: it picked up from the
   update-10 save point and continued with matching losses (1.500/1.491 vs. 1.501/1.490 uninterrupted). That test also found
   a wrong speed in the summary after a restart, fixed before the real run.
9. **A fresh machine can lack build tools.** The first two-GPU test crashed on the second machine:
   Liger's kernels are compiled on first use and needed Python's header files (`python3.12-dev`),
   missing from that machine's system image.
10. **The stop rule has no minimum size.** "Rose 3 checks in a row" counts a 0.0002 rise like a
    big one; Wikipedia's loss wobbled by up to 0.002, so three tiny rises in a row could have
    stopped a healthy run. A threshold would be safer; not changed, since it didn't trigger.
11. **The cloud login can expire overnight.** The run ended at 08:25 UTC, but deleting the second
    machine needed a browser login, so it waited for the morning. Both machines were shut down from
    inside meanwhile, which the cloud counted as stopped.

## How to run it

On a GPU node with the Corpus-Prep output in `/home/ubuntu/corpus` (otherwise pass `--corpus-dir`),
from the repository root, with the training Python environment and the HF token loaded (the model is
gated). On our Nebius node: `sudo bash -c "set -a; . /root/hf_token.env; set +a; <venv>/bin/python -m ..."`.

```
# 20 updates (~10 min): check memory and speed first
python3 -m training.cpt_financial.pretrain --smoke
# "before" measurement of the original model (~3 min)
python3 -m training.cpt_financial.evaluate --out before.json
# the full run: 25M tokens, ~2 h 35 min on one L40S
python3 -m training.cpt_financial.pretrain
# "after" measurement with the trained add-on
python3 -m training.cpt_financial.evaluate --adapter training/cpt_financial/outputs/run/adapter --out after.json
# did it help the assistant? fold the add-on in, check the merge, then v2's fine-tune + scoring on it
python3 -m training.cpt_financial.merge --adapter training/cpt_financial/outputs/run/adapter --out /home/ubuntu/cpt_merged
python3 -m training.cpt_financial.evaluate --model /home/ubuntu/cpt_merged --out merged_check.json
python3 -m training.qlora_financial.train --model /home/ubuntu/cpt_merged --run-name v2_cpt --bf16-base \
    --bf16-adapters --batch-size 4 --grad-accum 4 --group-by-length --liger
python3 -m training.qlora_financial.verify_finetune --model /home/ubuntu/cpt_merged \
    --adapter training/qlora_financial/outputs/v2_cpt/adapter --bf16-base
# the 200M follow-up on two machines, one GPU each (~10 h 48 min): the same command on both, with
# --node_rank 0 on the first and 1 on the second; add --resume to continue after an interruption
NCCL_SOCKET_IFNAME=eth0 NCCL_IB_DISABLE=1 torchrun --nnodes 2 --nproc_per_node 1 --node_rank 0 \
    --master_addr <first machine's internal IP> --master_port 29500 -m training.cpt_financial.pretrain \
    --lora-rank 64 --tokens 200000000 --warmup 100 --run-name run_200m_r64
python3 -m training.cpt_financial.evaluate --adapter training/cpt_financial/outputs/run_200m_r64/adapter --out after.json
# tests (made-up token files, no GPU): pip install pytest first
python3 -m pytest training/cpt_financial/tests
```

## Files

- `pretrain.py`: the pages (`PageDataset`), the model with bf16 LoRA, the training settings.
- `evaluate.py`: check-pile and WikiText loss, and the five fixed chat questions (`--model` for
  a merged model).
- `merge.py`: folds the reading add-on into the model's weights, for the fine-tune on top.
- `exercises.py`: library passages with worked exercises written by a big model and checked by
  the calculator (see *Reading with worked exercises*); tests in `tests/test_exercises.py`.
- `tests/test_pretrain.py`: the pages have the right length and content, the same seed gives the
  same pages, pages only come from the files given, and the page count of a partial last update;
  for the follow-up, the stop rule, the add-on size setting, and that check pages come only from
  the held-out files.
- `results/`: `before.json`, `after.json` (losses and the five answers), `summary.json` (the run's
  speed, memory and every logged loss; note its token overcount, explained above),
  `merged_check.json` (the merged model's losses and answers), `finetune_comparison.json` (v2 vs.
  the new fine-tune and the two starting models: accuracy per dataset, sign tests, and right/wrong
  for each of the 200 questions).
- `results/run_200m_r64/`: the follow-up's `after.json`, `summary.json` and `eval_history.json`
  (the 13 checks with the learning rate at each).
- Not in git: the follow-up's add-on (321 MB) and save points, on the Nebius node only; the first run's add-on (81 MB), the merged model (15 GB, `/home/ubuntu/cpt_merged`), the
  new fine-tune (`training/qlora_financial/outputs/v2_cpt/`, with its full answers) and the run logs
  are on the Nebius node; the logs and both runs' full answers are also in the Mac's git-ignored
  `outputs/results/`.

## Next steps

At 25M tokens, reading 10-Ks didn't make the fine-tuned assistant better. The 200M follow-up
improved 10-K perplexity further, but its effect on the assistant is untested. Options from here:

1. **Fine-tune on top of the 200M model** and score the 200 questions against v2's 75.0%, exactly
   as was done for the 25M run (~3 h on one GPU, ~$3). It's the only way to learn whether the
   extra 10-K gain reaches the answers. A difference of a few questions would again be within noise.
2. **Stop here:** the first run's fine-tune showed no gain, and the arithmetic slips that cost
   answers are a different skill from predicting report text.
3. **Other directions, if revisited:** a task closer to reading (answering from long 10-K passages);
   the control run on general text, only if the perplexity gain itself becomes the question.
