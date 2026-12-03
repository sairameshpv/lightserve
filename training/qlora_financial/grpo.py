"""RL on the fine-tuned model with GRPO (TRL's GRPOTrainer): for each question the model writes
8 answers; answers scoring above their group's average are made more likely, the others less.

Reward: 1 if the answer is right under the fair checker AFTER the calculator redoes its own
steps / formula (the exams' fair_calc column), else 0; working cut off before 'Answer:' gets 0.
Questions: numeric ones from the v3 training split (rl_data: each source's share kept, test
documents never used). Trains a fresh add-on (train.py's LoRA settings) on a merged bf16 model.

torchrun --nproc-per-node 8 -m training.qlora_financial.grpo --model ~/models/mix50-sft --max-steps 10
"""

from transformers import TrainerCallback

from training.qlora_financial.official_eval import grade
from training.qlora_financial.verify_finetune import _final_answer

_LAST_BATCH = {"prompt_chars": []}  # this GPU's latest questions' lengths, for the guard's log


def rl_score(answer: str, label: str) -> float:
    if ("Step " in answer or "Formula:" in answer) and "Answer:" not in answer:
        return 0.0  # cut off: a step's own number must not be read as the answer
    return float(grade(answer, _final_answer(label))["fair_calc"])


def reward(prompts, completions, label, **kwargs) -> list:
    """TRL reward function: completions are chat messages (or plain text); `label` is the dataset column."""
    texts = [c[-1]["content"] if isinstance(c, list) else c for c in completions]
    _LAST_BATCH["prompt_chars"] = sorted({len(str(p)) for p in prompts or []})
    return [rl_score(t, g) for t, g in zip(texts, label)]


class NonFiniteGradGuard(TrainerCallback):
    """Drops an update whose gradients hold NaN/inf (the whole update, on every GPU alike: the
    gradients are already averaged across GPUs here), so one bad batch can't break the weights;
    counts and logs each skip. First full run: NaN gradient at update 9, broken weights at 10."""

    def __init__(self):
        self.skipped = 0

    def on_pre_optimizer_step(self, args, state, control, model=None, **kwargs):
        import torch
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        if all(torch.isfinite(g).all() for g in grads):
            return
        for p in model.parameters():
            p.grad = None  # the optimizer skips parameters without a gradient
        self.skipped += 1
        step = state.global_step + 1 if state else "?"
        print(f"[guard] update {step}: non-finite gradient, skipped ({self.skipped} so far); "
              f"question lengths (chars) {_LAST_BATCH['prompt_chars']}", flush=True)


def practice_rows(rows_file, data_dir: str, n: int) -> list:
    """GRPO's questions as {prompt, label}: the rows in `rows_file` (e.g. rl_filter's pick) if given,
    else n numeric questions sampled from the training split (rl_data)."""
    import json
    from pathlib import Path
    from training.qlora_financial.rl_data import numeric_rows, stratified_sample
    rows = ([json.loads(line) for line in open(rows_file)] if rows_file
            else stratified_sample(numeric_rows(Path(data_dir) / "train.jsonl"), n))
    return [{"prompt": r["messages"][:2], "label": r["messages"][2]["content"]} for r in rows]


def main():
    import argparse
    from pathlib import Path
    import torch
    from datasets import Dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer
    from training.qlora_financial.train import qlora_configs
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="merged fine-tuned model (bf16 folder)")
    ap.add_argument("--data-dir", default="training/qlora_financial/data/v3")
    ap.add_argument("--n-train", type=int, default=4000)
    ap.add_argument("--rows", help="practise on these rows instead (rl_filter.py's output)")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--lr", type=float, default=5e-5, help="October's sweep pick for the add-on")
    ap.add_argument("--beta", type=float, default=0.0, help="KL penalty to the starting model (TRL default 0)")
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--prompts-per-gpu", type=int, default=2, help="x 8 answers each per update")
    args = ap.parse_args()

    data = Dataset.from_list(practice_rows(args.rows, args.data_dir, args.n_train))
    tok = AutoTokenizer.from_pretrained(args.model)
    tok.pad_token = tok.pad_token or tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16)
    config = GRPOConfig(
        output_dir=args.output_dir, learning_rate=args.lr, beta=args.beta, max_steps=args.max_steps,
        num_generations=8, per_device_train_batch_size=8 * args.prompts_per_gpu, gradient_accumulation_steps=1,
        max_completion_length=512, temperature=1.0, mask_truncated_completions=True,
        num_train_epochs=args.epochs, bf16=True, gradient_checkpointing=True, logging_steps=1, save_steps=100,
        log_completions=True, report_to="none", seed=42)
    trainer = GRPOTrainer(model=model, reward_funcs=reward, args=config, train_dataset=data,
                          processing_class=tok, peft_config=qlora_configs()[1], callbacks=[guard := NonFiniteGradGuard()])
    trainer.train()
    print(f"[guard] {guard.skipped} updates skipped in all", flush=True)
    trainer.save_model(str(Path(args.output_dir) / "adapter"))


if __name__ == "__main__":
    main()
