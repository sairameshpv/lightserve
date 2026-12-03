"""RL on the fine-tuned model with GRPO (TRL's GRPOTrainer): for each question the model writes
8 answers; answers scoring above their group's average are made more likely, the others less.

Reward: 1 if the answer is right under the fair checker AFTER the calculator redoes its own
steps / formula (the exams' fair_calc column), else 0; working cut off before 'Answer:' gets 0.
Questions: numeric ones from the v3 training split (rl_data: each source's share kept, test
documents never used). Trains a fresh add-on (train.py's LoRA settings) on a merged bf16 model.

torchrun --nproc-per-node 8 -m training.qlora_financial.grpo --model ~/models/mix50-sft --max-steps 10
"""

from training.qlora_financial.official_eval import grade
from training.qlora_financial.verify_finetune import _final_answer


def rl_score(answer: str, label: str) -> float:
    if ("Step " in answer or "Formula:" in answer) and "Answer:" not in answer:
        return 0.0  # cut off: a step's own number must not be read as the answer
    return float(grade(answer, _final_answer(label))["fair_calc"])


def reward(prompts, completions, label, **kwargs) -> list:
    """TRL reward function: completions are chat messages (or plain text); `label` is the dataset column."""
    texts = [c[-1]["content"] if isinstance(c, list) else c for c in completions]
    return [rl_score(t, g) for t, g in zip(texts, label)]


def main():
    import argparse
    from pathlib import Path
    import torch
    from datasets import Dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer
    from training.qlora_financial.rl_data import numeric_rows, stratified_sample
    from training.qlora_financial.train import qlora_configs
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="merged fine-tuned model (bf16 folder)")
    ap.add_argument("--data-dir", default="training/qlora_financial/data/v3")
    ap.add_argument("--n-train", type=int, default=4000)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--lr", type=float, default=5e-5, help="October's sweep pick for the add-on")
    ap.add_argument("--beta", type=float, default=0.0, help="KL penalty to the starting model (TRL default 0)")
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--prompts-per-gpu", type=int, default=2, help="x 8 answers each per update")
    args = ap.parse_args()

    rows = stratified_sample(numeric_rows(Path(args.data_dir) / "train.jsonl"), args.n_train)
    data = Dataset.from_list([{"prompt": r["messages"][:2], "label": r["messages"][2]["content"]} for r in rows])
    tok = AutoTokenizer.from_pretrained(args.model)
    tok.pad_token = tok.pad_token or tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16)
    config = GRPOConfig(
        output_dir=args.output_dir, learning_rate=args.lr, beta=args.beta, max_steps=args.max_steps,
        num_generations=8, per_device_train_batch_size=8 * args.prompts_per_gpu, gradient_accumulation_steps=1,
        max_completion_length=512, temperature=1.0, mask_truncated_completions=True,
        num_train_epochs=1, bf16=True, gradient_checkpointing=True, logging_steps=1, save_steps=100,
        log_completions=True, report_to="none", seed=42)
    trainer = GRPOTrainer(model=model, reward_funcs=reward, args=config, train_dataset=data,
                          processing_class=tok, peft_config=qlora_configs()[1])
    trainer.train()
    trainer.save_model(str(Path(args.output_dir) / "adapter"))


if __name__ == "__main__":
    main()
