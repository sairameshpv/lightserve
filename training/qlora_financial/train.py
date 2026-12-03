"""QLoRA fine-tune of meta-llama/Meta-Llama-3-8B-Instruct on the
financial-QA set written by prepare_dataset.py, tracked in MLflow.

Needs an NVIDIA GPU (4-bit loading via bitsandbytes) -- run on the L40S.
Like prepare_dataset.py, the heavy imports (torch, peft, trl) live inside
the functions that need them, so the data-loading half still runs on a
machine with only `datasets` installed.

max_length is 3200, not TRL's default 1024: the longest real example is
3,197 tokens (prepare_dataset.py's length audit), and truncation cuts the
*end* -- the question and answer -- so every example is kept whole.

Run (always --smoke first: trains on the 32 longest examples, so the
worst-case memory at 3200 is hit in minutes, not hours into the real run):
    python3 -m training.qlora_financial.train --smoke
    python3 -m training.qlora_financial.train
"""

import argparse
from pathlib import Path


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="training/qlora_financial/data")
    ap.add_argument("--model", default="meta-llama/Meta-Llama-3-8B-Instruct",
                    help="HF model id, or a local checkpoint folder on the node")
    ap.add_argument("--output-dir", default="training/qlora_financial/outputs")
    ap.add_argument("--max-length", type=int, default=3200)
    ap.add_argument("--smoke", action="store_true",
                    help="32 longest train examples, 2 optimizer steps, separate MLflow experiment")
    ap.add_argument("--resume", action="store_true",
                    help="continue from the newest checkpoint in the output folder "
                         "(the node is preemptible -- a reclaim loses at most ~250 steps)")
    # Opt-in changes from profiling/report.md's recommendations; defaults = v1 exactly.
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=16, help="keep batch-size x grad-accum = 16")
    ap.add_argument("--group-by-length", action="store_true", help="batch similar lengths (less padding)")
    ap.add_argument("--bf16-base", action="store_true", help="plain LoRA: base in bf16, no 4-bit (no dequantize)")
    ap.add_argument("--bf16-adapters", action="store_true",
                    help="cast LoRA adapters to bf16 (PEFT upcasts them to fp32 unless the base is 4-bit)")
    ap.add_argument("--liger", action="store_true", help="Liger fused kernels (pip install liger-kernel)")
    ap.add_argument("--no-grad-ckpt", action="store_true", help="turn gradient checkpointing off entirely")
    ap.add_argument("--ckpt-skip-layers", type=int, default=0, help="partial checkpointing: skip it on the first K layers")
    ap.add_argument("--flash-attn", action="store_true",
                    help="FlashAttention-2 (hub kernel, pip install kernels) + padding-free batches")
    ap.add_argument("--run-name", default="full", help="output subfolder + MLflow run name (v1 = full)")
    ap.add_argument("--init-adapter", help="start from this trained adapter (the champion's) instead of a fresh one")
    ap.add_argument("--max-steps", type=int, default=-1, help="stop after N optimizer steps (-1 = one full epoch)")
    ap.add_argument("--seed", type=int, default=42, help="adapter start values + question order (42 = earlier runs)")
    ap.add_argument("--full", action="store_true", help="train ALL weights (no add-on), split over the GPUs "
                    "(FSDP, torchrun); saves one model folder (<out>/model) instead of an adapter")
    ap.add_argument("--chat-template-from", help="for a BASE --model: borrow this model's chat layout "
                    "(meta-llama/Meta-Llama-3-8B-Instruct) and set up the chat-marker rows")
    ap.add_argument("--teacher", help="folder of teacher_logprobs.py files: also match the teacher's "
                    "next-word probabilities on every answer word (no --liger; --flash-attn is fine)")
    ap.add_argument("--kd-weight", type=float, default=0.5, help="share of the teacher-matching loss")
    return ap.parse_args()


def kd_sum(logits, t_ids, t_lp):
    """Teacher-matching loss summed over answer tokens: KL(teacher || student) over the teacher's
    top-k words, both renormalised over those k words (so a student that already matches costs 0).
    logits [n, V] (student), t_ids / t_lp [n, k] (teacher's top-k ids and log-probabilities)."""
    import torch
    s = torch.log_softmax(logits.float().gather(-1, t_ids.long()), -1)
    t = torch.log_softmax(t_lp.float(), -1)
    return (t.exp() * (t - s)).sum()


def answer_length(labels) -> int:
    """How many tokens at the end of one example are the answer (the trained part)."""
    n = int((labels != -100).sum())
    assert n > 0 and bool((labels[-n:] != -100).all()), "the answer must be one block at the end"
    return n


def load_teacher(folder: str) -> dict:
    """{example key: (top-k ids [n, k], log-probs [n, k])} from teacher_logprobs.py's files."""
    import numpy as np
    out = {}
    for f in sorted(Path(folder).glob("part*_[0-9][0-9][0-9].npz")):
        z = np.load(f)
        for j, key in enumerate(z["keys"]):
            a, b = z["offsets"][j], z["offsets"][j + 1]
            out[str(key)] = (z["ids"][a:b], z["lp"][a:b])
    return out


def make_kd_trainer(teacher: dict, weight: float):
    """SFTTrainer whose loss is (1 - weight) x the usual answer loss + weight x the teacher-matching
    loss, both summed over answer tokens and divided like TRL's (per answer token in the update).
    One example per batch, answer at the end: the output layer runs only on the answer positions.
    Validation uses TRL's usual loss (the teacher saw only training examples)."""
    import torch
    from trl import SFTTrainer
    from training.qlora_financial.teacher_logprobs import example_key

    class KDTrainer(SFTTrainer):
        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            if not model.training:  # validation: TRL's usual loss (batches of 4; comparable with earlier runs)
                return super().compute_loss(model, inputs, return_outputs=return_outputs,
                                            num_items_in_batch=num_items_in_batch)
            ids, labels = inputs["input_ids"], inputs["labels"]
            assert ids.shape[0] == 1, "--teacher needs one example per batch (--batch-size 1)"
            n = answer_length(labels[0])
            # all inputs but the labels: with --flash-attn (padding-free) that includes position_ids
            out = model(**{k: v for k, v in inputs.items() if k != "labels"}, use_cache=False,
                        logits_to_keep=n + 1)
            logits = out.logits[0, :-1]                     # the n positions that predict the answer
            loss = torch.nn.functional.cross_entropy(logits.float(), labels[0, -n:], reduction="sum")
            hit = teacher.get(example_key(ids[0].tolist()))
            if hit is not None:
                t_ids, t_lp = (torch.as_tensor(x, device=logits.device) for x in hit)
                assert t_ids.shape[0] == n, f"teacher has {t_ids.shape[0]} answer tokens, the example {n}"
                kd = kd_sum(logits, t_ids, t_lp)
                loss = (1 - weight) * loss + weight * kd
                self._metrics["train"]["kd"].append(kd.item() / n)
            else:
                raise KeyError("a training example the teacher didn't see: teacher and data don't match")
            loss = loss / (num_items_in_batch if num_items_in_batch is not None else n)
            return (loss, out) if return_outputs else loss

    return KDTrainer


def load_init_adapter(model, adapter_dir) -> None:
    """Copy a trained adapter's weights into the fresh one TRL just made, so the QLoRA set-up
    (4-bit base, casts) stays exactly as in a normal run; only the starting values change.
    Refuses an adapter on other layers (a different rank fails in torch's own size check)."""
    from peft import set_peft_model_state_dict
    from peft.utils import load_peft_weights
    result = set_peft_model_state_dict(model, load_peft_weights(str(adapter_dir), device="cpu"))
    missing = [k for k in result.missing_keys if "lora_" in k]
    if missing or result.unexpected_keys:
        raise ValueError(f"{adapter_dir} is not the same layers: {len(missing)} missing, "
                         f"{len(result.unexpected_keys)} unexpected adapter weights")


def load_split(data_dir: str, name: str, longest: int = None):
    """One JSONL split as a conversational prompt-completion dataset:
    prompt = [system, user], completion = [assistant]. TRL computes the
    loss on the completion only for this format, so the model is trained
    on answers, not on reproducing the report text. `source`/`group` are
    dropped (bookkeeping, not model input). longest=N keeps only the N
    longest examples (by character count, a cheap proxy for tokens).
    """
    from datasets import load_dataset
    ds = load_dataset("json", data_files=str(Path(data_dir) / f"{name}.jsonl"), split="train")
    ds = ds.map(lambda ex: {"prompt": ex["messages"][:2], "completion": ex["messages"][2:]},
                remove_columns=ds.column_names)
    if longest:
        sizes = [len(p[1]["content"]) for p in ds["prompt"]]
        ds = ds.select(sorted(range(len(ds)), key=lambda i: -sizes[i])[:longest])
    return ds


def qlora_configs():
    """The canonical QLoRA recipe: frozen base weights stored in 4-bit
    NF4 (double-quantized scales save ~0.4 bits/param more), matmuls run
    in bf16; small trainable LoRA adapters on all 7 Llama projection
    layers -- attention (q/k/v/o) and MLP (gate/up/down).
    """
    import torch
    from peft import LoraConfig
    from transformers import BitsAndBytesConfig
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_compute_dtype=torch.bfloat16,
                               bnb_4bit_use_double_quant=True)
    lora = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                      "gate_proj", "up_proj", "down_proj"])
    return quant, lora


CHAT_TOKENS = ("<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>")  # the markers Instruct's layout uses


def init_chat_rows(model, tokenizer) -> None:
    """For fine-tuning the BASE model (or a model made from it): its rows for Instruct's chat markers
    were never trained (near zero), so it may never learn to end a turn. The end-of-turn marker takes
    the end-of-document marker's rows (input and output layer): the base model predicts that one
    whenever a text ends, so it can end an answer from the start. The two speaker-name markers (input
    only) start from the average of the ordinary word rows. A copy, nothing trained: TRL 1.19 can't
    train the output layer (it reads lm_head.weight directly). Deterministic, so merging redoes it."""
    import torch
    emb, head = model.get_input_embeddings().weight, model.get_output_embeddings().weight
    eot, eod = tokenizer.convert_tokens_to_ids("<|eot_id|>"), tokenizer.convert_tokens_to_ids("<|end_of_text|>")
    words = min(eot, eod, *(tokenizer.convert_tokens_to_ids(t) for t in CHAT_TOKENS))  # special ids come last
    with torch.no_grad():
        for w in (emb, head):
            w[eot] = w[eod]
        for t in CHAT_TOKENS[:2]:
            emb[tokenizer.convert_tokens_to_ids(t)] = emb[:words].float().mean(0).to(emb.dtype)


def make_ckpt_skip_callback(k: int):
    """Partial gradient checkpointing: turn it off on the first k decoder layers. In transformers
    5.17 each LlamaDecoderLayer recomputes only if its own `gradient_checkpointing` flag is set, and
    Trainer.train() enables all layers (trainer.py ~1468) before on_train_begin (~1595), so a
    switch made here sticks. `skipped` = layers actually left without checkpointing."""
    from transformers import TrainerCallback

    class CkptSkip(TrainerCallback):
        skipped = 0

        def on_train_begin(self, args, state, control, model=None, **kw):
            layers = [m for m in model.modules()
                      if type(m).__name__.endswith("DecoderLayer") and hasattr(m, "gradient_checkpointing")]
            for m in layers[:k]:
                m.gradient_checkpointing = False
            self.skipped = sum(not m.gradient_checkpointing for m in layers)
    return CkptSkip()


def sft_config(args):
    """Batch size 1 x 16 accumulation = effective batch 16 (~2,134
    optimizer steps for one epoch); batch size 1 means the 3,200-token
    examples never pad their short neighbours. Smoke mode: 2 steps, eval
    and save after every step, so every code path runs once in minutes.
    """
    import torch
    from trl import SFTConfig
    every = 1 if args.smoke else 250
    # getattr defaults = v1, so callers built before these options (profile_train.py) still work.
    run_name = "smoke" if args.smoke else getattr(args, "run_name", "full")
    grouped = getattr(args, "group_by_length", False)
    flash = getattr(args, "flash_attn", False)
    # SDPA falls back to its memory-efficient kernel whenever a batch has padding (a mask is needed);
    # padding-free batches + FlashAttention-2's varlen kernel need no mask at all.
    # @v2: the default (v3, one "stable ABI" build) crashed in backward on torch 2.11; v2 has a torch211 build.
    attn = {"attn_implementation": "kernels-community/flash-attn2@v2"} if flash else {}
    # --full: every weight trains, so they're kept in fp32 (bf16 compute), at the usual full-fine-tune
    # rate; on GPUs FSDP splits them over the GPUs and does its own checkpointing (as in pretrain.py).
    # 16 examples per update on any number of GPUs; one save at the end (a restart point is ~90 GB).
    import os
    full, gpus = getattr(args, "full", False), int(os.environ.get("WORLD_SIZE", 1))
    fsdp = dict(fsdp="full_shard auto_wrap", fsdp_config={
        "transformer_layer_cls_to_wrap": ["LlamaDecoderLayer"], "activation_checkpointing": True}) \
        if full and torch.cuda.is_available() else {}
    return SFTConfig(
        output_dir=str(Path(args.output_dir) / run_name),
        model_init_kwargs={"dtype": torch.float32 if full else torch.bfloat16, **attn},  # TRL's default is float32
        **fsdp,  # bf16 compute: TRL's default
        padding_free=flash,
        # TRL's default 1024 would cut answers off. Padding-free: TRL requires None (it can't truncate there);
        # nothing changes, since the longest example (3,197 tokens) is under 3,200 anyway.
        max_length=None if flash else args.max_length,
        num_train_epochs=1, max_steps=2 if args.smoke else getattr(args, "max_steps", -1),
        per_device_train_batch_size=getattr(args, "batch_size", 1),
        gradient_accumulation_steps=max(1, getattr(args, "grad_accum", 16) // gpus) if full else getattr(args, "grad_accum", 16),
        train_sampling_strategy="group_by_length" if grouped else "random",
        use_liger_kernel=getattr(args, "liger", False),
        use_cpu=not torch.cuda.is_available(),  # CPU smoke runs only (the loader machine); no effect on GPUs
        # DDP only (ignored on 1 GPU): transformers auto-disables this just for a plain PreTrainedModel;
        # ours is a PeftModel, so it would default to True, which clashes with gradient checkpointing.
        ddp_find_unused_parameters=False,
        per_device_eval_batch_size=4,
        # on by default (TRL's default too); FSDP's own replaces it
        gradient_checkpointing=not getattr(args, "no_grad_ckpt", False) and not fsdp,
        learning_rate=1e-5 if full else 2e-4, lr_scheduler_type="cosine", warmup_steps=50,
        logging_steps=1 if args.smoke else 10,
        eval_strategy="steps", eval_steps=every,
        save_strategy="no" if full else "steps", save_steps=every, save_total_limit=2,
        report_to="mlflow", run_name=run_name,
        seed=getattr(args, "seed", 42),  # repeat runs with other seeds: is a small difference just luck?
    )


def main():
    args = parse_args()
    import os
    import torch
    from trl import SFTTrainer

    # MLflow's file store (./mlruns) is deprecated since 3.6; SQLite is the
    # current default. One db for smoke + full runs, separate experiments.
    out = Path(args.output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MLFLOW_TRACKING_URI", f"sqlite:///{out / 'mlflow.db'}")
    os.environ.setdefault("MLFLOW_EXPERIMENT_NAME",
                          "qlora-financial-smoke" if args.smoke else "qlora-financial")

    train_ds = load_split(args.data_dir, "train", longest=32 if args.smoke else None)
    val_ds = load_split(args.data_dir, "val", longest=16 if args.smoke else None)
    print(f"train={len(train_ds)} val={len(val_ds)}")

    quant, lora = qlora_configs()
    if args.bf16_base:
        quant = None  # plain LoRA: base loads in bf16 via sft_config's model_init_kwargs
    config = sft_config(args)
    print(f"base={'bf16 (LoRA)' if args.bf16_base else '4-bit NF4 (QLoRA)'} "
          f"batch={config.per_device_train_batch_size}x{config.gradient_accumulation_steps} "
          f"order={config.train_sampling_strategy} out={config.output_dir} "
          # 4-bit base: TRL itself casts adapters to bf16; bf16 base: PEFT keeps fp32 unless --bf16-adapters
          f"adapters={'bf16' if args.bf16_adapters or not args.bf16_base else 'fp32'} "
          f"liger={'on' if config.use_liger_kernel else 'off'} "
          f"attn={config.model_init_kwargs.get('attn_implementation', 'sdpa')}")
    tokenizer = None  # None: TRL loads --model's own tokenizer (Instruct already has the layout)
    if args.chat_template_from:  # a base model: borrow Instruct's layout (the marker rows: below)
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(args.model)
        tokenizer.chat_template = AutoTokenizer.from_pretrained(args.chat_template_from).chat_template
        print(f"chat layout from {args.chat_template_from}")
    if args.full:  # every weight trains: no add-on, no 4-bit, no partial-checkpointing trick
        quant, lora, args.ckpt_skip_layers, args.bf16_adapters = None, None, 0, False
    callbacks = [make_ckpt_skip_callback(args.ckpt_skip_layers)] if args.ckpt_skip_layers else []
    if args.teacher:  # Liger's fused loss never builds the word probabilities that matching needs
        assert not (args.liger or args.full) and config.per_device_train_batch_size == 1, \
            "--teacher works with one example per batch, without --liger / --full"
        teacher = load_teacher(args.teacher)
        print(f"teacher: {len(teacher)} examples from {args.teacher}, weight {args.kd_weight}")
        SFTTrainer = make_kd_trainer(teacher, args.kd_weight)
    trainer = SFTTrainer(model=args.model, args=config, train_dataset=train_ds, eval_dataset=val_ds,
                         quantization_config=quant, peft_config=lora, callbacks=callbacks,
                         processing_class=tokenizer)  # saved next to the adapter, layout included
    if args.chat_template_from:
        init_chat_rows(trainer.model if args.full else trainer.model.get_base_model(), tokenizer)
        # both end markers stop an answer (merge.py does the same for an adapter)
        trainer.model.generation_config.eos_token_id = [tokenizer.convert_tokens_to_ids(t)
                                                        for t in ("<|end_of_text|>", "<|eot_id|>")]
    if args.init_adapter:  # e.g. the retraining pipeline's mini fine-tune from the champion
        load_init_adapter(trainer.model, args.init_adapter)
        print(f"init adapter={args.init_adapter}")
    if args.bf16_adapters:  # TRL's own QLoRA-path cast, before train() builds the optimizer
        for p in trainer.model.parameters():
            if p.requires_grad:
                p.data = p.data.to(torch.bfloat16)
    trainer.train(resume_from_checkpoint=True if args.resume else None)
    if args.full:  # all GPUs gather the pieces into one model folder (fp32, ~30 GB; merge.py makes bf16)
        if trainer.is_fsdp_enabled:
            trainer.accelerator.state.fsdp_plugin.set_state_dict_type("FULL_STATE_DICT")
        trainer.save_model(str(Path(config.output_dir) / "model"))  # + tokenizer with the chat layout
        # The other GPUs only queue their pieces for the first one and would exit before the hand-over
        # finishes: it then waits forever (seen Dec 2, stuck on the 2nd weight). Wait for everyone.
        trainer.accelerator.wait_for_everyone()
        print(f"Saved model to {Path(config.output_dir) / 'model'}")
        print(f"Peak GPU memory: {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
        return
    adapter_dir = Path(config.output_dir) / "adapter"
    trainer.save_model(str(adapter_dir))  # LoRA adapter only, not a merged model
    print(f"Saved adapter to {adapter_dir}")
    print(f"Peak GPU memory: {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")


if __name__ == "__main__":
    main()
