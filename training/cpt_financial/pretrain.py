"""Continued pretraining: Llama-3-8B-Instruct reads part of the Corpus-Prep library (SEC 10-K
text, training/corpus_prep/) with LoRA, so it gets more fluent in financial writing.

The library is flat uint32 token files with <|end_of_text|> between reports. Training reads
fixed-length "pages" (windows) from random places in them.
"""

import numpy as np


class PageDataset:
    """`num_pages` pages of `page_len` tokens: every file cut into back-to-back pages, all shuffled
    together (fixed by `seed` so a run can be repeated). Reading as many pages as there are reads
    each exactly once (random spots would leave ~37% unread); more starts another shuffled pass.
    Each file's share is its size. Files are memory-mapped: nothing is read until a page is asked
    for. A page may run across the end of one report into the next; the end-of-document token
    between them marks the boundary (the standard approach)."""

    def __init__(self, paths, page_len: int, num_pages: int, seed: int):
        self.files = [np.memmap(p, dtype=np.uint32, mode="r") for p in paths]
        self.page_len = page_len
        counts = np.array([len(f) // page_len for f in self.files])  # whole pages per file
        file_of = np.repeat(np.arange(len(self.files)), counts)
        start_of = np.concatenate([np.arange(c) * page_len for c in counts])
        rng = np.random.default_rng(seed)
        passes = -(-num_pages // len(file_of))  # rounded up
        order = np.concatenate([rng.permutation(len(file_of)) for _ in range(passes)])[:num_pages]
        self.which, self.start = file_of[order], start_of[order]

    def __len__(self):
        return len(self.which)

    def __getitem__(self, i):
        s = self.start[i]
        ids = np.asarray(self.files[self.which[i]][s:s + self.page_len], dtype=np.int64)
        return {"input_ids": ids, "labels": ids.copy()}  # the model shifts labels by one itself


def pages_read(updates: int, pages_per_update: int, total_pages: int) -> int:
    """Pages a run actually read: full updates, except the last may be partial (6,103 = 381 x 16 + 7)."""
    return min(updates * pages_per_update, total_pages)


def batch_plan(tokens_per_update: int, page_len: int, gpus: int, per_gpu: int):
    """(pages per update, rounds per update): each round every GPU reads `per_gpu` pages at once,
    and the rounds add up before the weights change. Rounds = the nearest whole number that gets
    closest to `tokens_per_update` (at least 1), so the update size is the same on any GPU count."""
    one_round = gpus * per_gpu
    rounds = max(1, round(tokens_per_update / page_len / one_round))
    got = rounds * one_round * page_len
    if abs(got - tokens_per_update) > 0.1 * tokens_per_update:  # more than 10% off: say so, don't train
        raise ValueError(f"{tokens_per_update:,} tokens per update asked, {got:,} tokens possible with "
                         f"{gpus} GPUs x {per_gpu} pages: change --tokens-per-update or --per-gpu")
    return rounds * one_round, rounds


def save_interval(save_every, eval_every: int) -> int:
    """Updates between restart points: a whole number of checks (rounded up), since the trainer
    keeps the best-scoring restart point only if one was saved at that check."""
    return -(-(save_every or eval_every) // eval_every) * eval_every


def fill_defaults(args):
    """Learning rate and warm-up left unset: full training's (2e-5, 100 updates) with --full, else
    the add-on's (1e-4, 20). LoRA's 1e-4 on all 8B weights would likely blow up."""
    full = args.full
    args.lr = args.lr if args.lr is not None else (2e-5 if full else 1e-4)
    args.warmup = args.warmup if args.warmup is not None else (100 if full else 20)
    return args


MODEL = "meta-llama/Meta-Llama-3-8B-Instruct"


def lora_config(rank: int = 16):
    """The fine-tune's LoRA settings (all 7 projections, from qlora_financial/train.py) at `rank`,
    with alpha = 2 x rank as there (r=16, alpha 32), so the add-on's scale stays the same."""
    import dataclasses
    from training.qlora_financial.train import qlora_configs
    return dataclasses.replace(qlora_configs()[1], r=rank, lora_alpha=2 * rank)


def build_model(model_name: str = MODEL, rank: int = 16):
    """The bf16 model with LoRA layers from `lora_config(rank)`, kept in bf16: PEFT would otherwise
    upcast them to fp32, and keeping them bf16 measured +17% tokens/s in the profiling report (the
    --bf16-adapters finding). rank 0 = no add-on: every weight is trained (--full), and the weights
    stay fp32 (FSDP computes in bf16 but keeps an fp32 master copy): a 2e-5 step on a bf16 weight
    is mostly rounded away, as the RL round's "bf16-invisible" lr 1e-5 updates showed."""
    import torch
    from peft import get_peft_model
    from transformers import AutoModelForCausalLM
    if rank == 0:
        return AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.float32)
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16)
    model = get_peft_model(model, lora_config(rank), autocast_adapter_dtype=False)
    trainable = [p for p in model.parameters() if p.requires_grad]
    assert all(p.dtype == torch.bfloat16 for p in trainable), "adapters should stay bf16"
    model.enable_input_require_grads()  # gradient checkpointing with a frozen base needs this
    return model


def make_stop_on_rise_callback(rises: int = 3, sets=("domain", "general")):
    """Stop training once either check set's loss has gone up `rises` checks in a row (with checks
    every 250 updates, 3 = 750 updates of getting worse). Read from the trainer's own log, which a
    --resume restores, so a restart doesn't forget earlier checks. All GPUs see the same scores,
    so they stop together."""
    from transformers import TrainerCallback

    class StopOnRise(TrainerCallback):
        def on_evaluate(self, args, state, control, **kwargs):
            for name in sets:
                key = f"eval_{name}_loss"
                last = [h[key] for h in state.log_history if key in h][-(rises + 1):]
                if len(last) == rises + 1 and all(b > a for a, b in zip(last, last[1:])):
                    print(f"STOP: {key} rose {rises} checks in a row: {last}", flush=True)
                    control.should_training_stop = True
    return StopOnRise()


def steady_step_seconds(end_times, skip: int = 3):
    """Median seconds per update from update end times, skipping the first `skip` updates (warm-up:
    kernel compiling, memory set-up). None if there are too few left to say."""
    gaps = np.diff(end_times[skip - 1:]) if len(end_times) > skip else []
    return float(np.median(gaps)) if len(gaps) >= 2 else None


def make_step_timer():
    """Records when each update ends (for --bench): `.ends` is the list of times."""
    import time
    from transformers import TrainerCallback

    class StepTimer(TrainerCallback):
        ends = []

        def on_step_end(self, args, state, control, **kwargs):
            self.ends.append(time.perf_counter())
    return StepTimer()


def train(model, pages, out_dir: str, max_steps: int = -1, ckpt_skip: int = 8,
          grad_accum: int = 8, warmup: int = 20, eval_sets=None, eval_every: int = 250,
          resume: bool = False, lr: float = 1e-4, per_gpu: int = 2, full: bool = False,
          save_every: int = None, bench: bool = False, act_ckpt: bool = True, compile: bool = False):
    """2 pages at a time x `grad_accum` steps x GPUs per update: 16 pages (~65k tokens) with 8 on
    1 GPU or 4 on 2. The fine-tune's measured speed settings: Liger kernels, and checkpointing off
    on the first `ckpt_skip` layers. `eval_sets` ({"domain": pages, "general": pages}) are scored
    every `eval_every` updates, logged as eval_domain_loss / eval_general_loss."""
    from transformers import Trainer, TrainingArguments, default_data_collator
    from training.qlora_financial.train import make_ckpt_skip_callback
    # --full: FSDP splits weights, their changes and the optimizer's averages over the GPUs, one
    # decoder layer per piece; it recomputes in-between values instead of keeping them (its own
    # checkpointing, so the trainer's is off and the skip-8-layers trick can't apply), and each GPU
    # saves only its own piece of a restart point (fast; the one-file model is saved at the end).
    # No GPU (the CPU smoke run on the loader machine): no FSDP and no Liger (GPU-only kernels).
    import torch
    gpu = torch.cuda.is_available()
    fsdp = dict(fsdp="full_shard auto_wrap", fsdp_config={
        "transformer_layer_cls_to_wrap": ["LlamaDecoderLayer"], "activation_checkpointing": act_ckpt,
        "state_dict_type": "SHARDED_STATE_DICT",
        "sync_module_states": True, "use_orig_params": True}) if full and gpu else {}
    ckpt_skip = 0 if full else ckpt_skip
    config = TrainingArguments(
        output_dir=out_dir, num_train_epochs=1, max_steps=max_steps,
        per_device_train_batch_size=per_gpu, gradient_accumulation_steps=grad_accum,
        learning_rate=lr, lr_scheduler_type="cosine", warmup_steps=warmup, bf16=True,
        gradient_checkpointing=not full, use_liger_kernel=gpu, use_cpu=not gpu, **fsdp,
        # Liger's fused loss reads the output layer's weights without running that layer, so FSDP
        # never gathers them: illegal memory access on the 8 H100s (Dec 1). Ordinary loss there.
        liger_kernel_config={"fused_linear_cross_entropy": False} if full and gpu else None,
        # 2 GPUs only (ignored on 1): the default True clashes with gradient checkpointing on a
        # PeftModel, as found in qlora_financial/train.py.
        ddp_find_unused_parameters=False,
        # one page at a time: equal shares per GPU with no page counted twice, and the mean of
        # page losses, the same number evaluate.py reports
        eval_strategy="steps" if eval_sets else "no", eval_steps=eval_every, per_device_eval_batch_size=1,
        # a restart point at every check; on 2 machines each keeps its own copy, since --resume
        # looks on its own disk (only the first machine would write one otherwise)
        # --full restart points are ~100 GB, so they can come less often than checks (save_every)
        logging_steps=5, save_steps=save_interval(save_every, eval_every), save_total_limit=2, save_on_each_node=True,
        # the restart point with the best 10-K score is kept too, even if later ones got worse
        metric_for_best_model="eval_domain_loss" if eval_sets else None, greater_is_better=False,
        # --bench: speed only, no restart points (a 90 GB save would sit inside the timing);
        # --save-every 0: none at all, not even the trainer's own one at the last update (a short
        # run that can simply be rerun; that final ~90 GB save filled the disk on Dec 3)
        save_strategy="no" if bench or save_every == 0 else "steps", torch_compile=compile,
        report_to="none" if bench else "mlflow")
    callbacks = [make_ckpt_skip_callback(ckpt_skip)] if ckpt_skip else []
    timer = make_step_timer() if bench else None
    if timer:
        callbacks.append(timer)
    if eval_sets:
        # --full: only the 10-K score stops it. Reading only filings, the general (WikiText) score is
        # expected to creep up a little; 3 small rises would end a 55-hour read early. Still logged.
        callbacks.append(make_stop_on_rise_callback(sets=("domain",) if full else ("domain", "general")))
    trainer = Trainer(model=model, args=config, train_dataset=pages, eval_dataset=eval_sets,
                      data_collator=default_data_collator, callbacks=callbacks)
    trainer.train(resume_from_checkpoint=resume or None)  # True: the latest in out_dir
    trainer.step_ends = timer.ends if timer else []
    return trainer


def main():
    import argparse, json, os
    from pathlib import Path
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus-dir", default="/home/ubuntu/corpus", help="Corpus-Prep output (train_*.bin)")
    ap.add_argument("--out-dir", default="training/cpt_financial/outputs")
    ap.add_argument("--tokens", type=int, default=25_000_000, help="how much to read")
    ap.add_argument("--page-len", type=int, default=4096)
    ap.add_argument("--smoke", action="store_true", help="20 updates only: check memory and speed")
    ap.add_argument("--lora-rank", type=int, default=16, help="add-on size (alpha = 2 x rank)")
    ap.add_argument("--warmup", type=int, help="updates to ramp the learning rate up (default 20; --full 100)")
    ap.add_argument("--run-name", help="output folder name (default: smoke or run)")
    ap.add_argument("--resume", action="store_true", help="continue from the latest restart point")
    ap.add_argument("--full", action="store_true", help="train every weight (FSDP), no add-on")
    ap.add_argument("--model", default=MODEL, help="model name or local folder")
    ap.add_argument("--lr", type=float, help="peak learning rate (default 1e-4; --full 2e-5)")
    ap.add_argument("--tokens-per-update", type=int, default=65_536, help="~16 pages of 4,096")
    ap.add_argument("--per-gpu", type=int, default=2, help="pages each GPU reads at once")
    ap.add_argument("--eval-every", type=int, default=250, help="updates between checks")
    ap.add_argument("--save-every", type=int, help="updates between restart points (default: each check; 0: none, not even at the end)")
    ap.add_argument("--bench", type=int, metavar="N", help="speed test: N updates, no checks/saves/model; "
                    "prints steady seconds per update, tokens/s and peak memory (bench.json)")
    ap.add_argument("--no-act-ckpt", action="store_true", help="--full: keep in-between values instead of recomputing")
    ap.add_argument("--compile", action="store_true", help="torch.compile the model")
    args = fill_defaults(ap.parse_args())
    import torch
    out = Path(args.out_dir).resolve() / (args.run_name or ("smoke" if args.smoke else "run"))
    out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MLFLOW_TRACKING_URI", f"sqlite:///{out.parent / 'mlflow.db'}")  # as in train.py
    os.environ.setdefault("MLFLOW_EXPERIMENT_NAME", "cpt-financial-smoke" if args.smoke else "cpt-financial")
    # general text (gen_*.bin, if written) is read alongside the filings, its share = its size
    study = sorted(Path(args.corpus_dir).glob("train_*.bin")) + sorted(Path(args.corpus_dir).glob("gen_*.bin"))
    pages = PageDataset(study, args.page_len, args.tokens // args.page_len, seed=0)
    print(f"{len(study)} study files, {len(pages)} pages of {args.page_len} tokens")
    # The same update size on any number of GPUs (torchrun sets WORLD_SIZE), worked out here so a
    # forgotten flag can't silently change it.
    gpus = int(os.environ.get("WORLD_SIZE", 1))
    per_update, grad_accum = batch_plan(args.tokens_per_update, args.page_len, gpus, args.per_gpu)
    print(f"{per_update} pages per update = {gpus} GPUs x {args.per_gpu} pages x {grad_accum} rounds")
    # On --resume the trainer continues from the newest restart point; note its update, so the
    # speed below counts only this session's pages (its clock covers only this session).
    from transformers.trainer_utils import get_last_checkpoint
    last = get_last_checkpoint(str(out)) if args.resume else None
    start = int(last.rsplit("-", 1)[1]) if last else 0
    if args.bench:
        trainer = train(build_model(args.model, rank=0 if args.full else args.lora_rank), pages, str(out),
                        max_steps=args.bench, grad_accum=grad_accum, warmup=args.warmup, lr=args.lr,
                        per_gpu=args.per_gpu, full=args.full, bench=True,
                        act_ckpt=not args.no_act_ckpt, compile=args.compile)
        if trainer.is_world_process_zero():
            step = steady_step_seconds(trainer.step_ends)
            result = {"gpus": gpus, "per_gpu": args.per_gpu, "rounds": grad_accum, "act_ckpt": not args.no_act_ckpt,
                      "compile": args.compile, "updates": trainer.state.global_step, "seconds_per_update": step,
                      "tokens_per_s": round(per_update * args.page_len / step) if step else None,
                      "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 1) if torch.cuda.is_available() else None}
            print("BENCH", json.dumps(result), flush=True)
            (out / "bench.json").write_text(json.dumps(result, indent=1))
        return
    # The same pages evaluate.py scores before/after, so the curve lines up with those numbers.
    # Scoring doesn't change the weights, only adds time (~1-2 min per check).
    from transformers import AutoTokenizer
    from training.cpt_financial.evaluate import check_pages, wikitext_pages
    eval_sets = {"domain": check_pages(args.corpus_dir), "general": wikitext_pages(AutoTokenizer.from_pretrained(args.model))}
    if args.smoke:  # 20 pages per check: a smoke run tests the path, not the score (CPU: 9 min -> 1 min)
        eval_sets = {"domain": check_pages(args.corpus_dir, 20), "general": eval_sets["general"][:20]}
    trainer = train(build_model(args.model, rank=0 if args.full else args.lora_rank), pages, str(out),
                    max_steps=20 if args.smoke else -1, grad_accum=grad_accum, warmup=args.warmup,
                    eval_sets=eval_sets, eval_every=10 if args.smoke else args.eval_every, resume=args.resume,
                    lr=args.lr, per_gpu=args.per_gpu, full=args.full,
                    save_every=10 if args.smoke else args.save_every)
    # Every GPU takes part: the pieces are gathered into one model folder (fp32, ~32 GB; the 16 GB
    # bf16 copy for exams and the fine-tune is made afterwards).
    if args.full:
        if trainer.is_fsdp_enabled:
            trainer.accelerator.state.fsdp_plugin.set_state_dict_type("FULL_STATE_DICT")
        trainer.save_model(str(out / "model"))
        # the other GPUs only queue their pieces and could exit mid-hand-over (hung train.py --full, Dec 2)
        trainer.accelerator.wait_for_everyone()
        if trainer.is_world_process_zero():  # the tokenizer too: merge, the fine-tune and vLLM load it from here
            AutoTokenizer.from_pretrained(args.model).save_pretrained(str(out / "model"))
    if not trainer.is_world_process_zero():
        return  # on 2+ GPUs, only the first writes the summary and saves the add-on
    # The trainer's own clock (training only): an outside timer once included 145 s of unexplained
    # set-up. Tokens = pages actually read by all GPUs: the last update can hold fewer pages.
    secs = next(h["train_runtime"] for h in reversed(trainer.state.log_history) if "train_runtime" in h)
    tokens = (pages_read(trainer.state.global_step, per_update, len(pages))
              - pages_read(start, per_update, len(pages))) * args.page_len
    summary = {"updates": trainer.state.global_step, "resumed_from": start, "stopped_early": 0 < trainer.state.global_step < trainer.state.max_steps,
               "tokens": tokens, "seconds": round(secs, 1),
               "tokens_per_s": round(tokens / secs), "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 1),
               "losses": [h["loss"] for h in trainer.state.log_history if "loss" in h]}
    print(json.dumps({k: v for k, v in summary.items() if k != "losses"}), "last losses:", summary["losses"][-3:])
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    if not args.full:
        trainer.save_model(str(out / "adapter"))  # the LoRA add-on only, not a merged model


if __name__ == "__main__":
    main()
