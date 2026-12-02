"""Mix two models of the same shape by averaging their weights ("weight averaging"):
mix = alpha x reader + (1 - alpha) x original. No training. A common way to keep much of what
continued pretraining learned while getting back what it made the model forget.

    python -m training.cpt_financial.average --reader ~/models/cpt-bf16 \
        --original ~/models/Meta-Llama-3-8B --alpha 0.5 --out ~/models/mix50
"""

import argparse


def average(reader_dir, original_dir, alpha: float, out_dir, dtype=None):
    """Save alpha x reader + (1 - alpha) x original (math in fp32) to out_dir, with the reader's
    tokenizer if it has one. dtype: what to save (default bf16)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dtype = dtype or torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(reader_dir, dtype=torch.float32)
    other = AutoModelForCausalLM.from_pretrained(original_dir, dtype=torch.float32).state_dict()
    with torch.no_grad():
        for name, w in model.state_dict().items():
            w.mul_(alpha).add_(other[name], alpha=1 - alpha)
    model.to(dtype).save_pretrained(out_dir)
    try:
        AutoTokenizer.from_pretrained(reader_dir).save_pretrained(out_dir)
    except (OSError, ValueError):  # a test model without a tokenizer
        pass


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reader", required=True, help="the continued-pretraining model")
    ap.add_argument("--original", required=True, help="the model it started from")
    ap.add_argument("--alpha", type=float, required=True, help="share of the reader (0..1)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    average(args.reader, args.original, args.alpha, args.out)
    print(f"{args.alpha} x {args.reader} + {1 - args.alpha} x {args.original} -> {args.out} (bf16)")


if __name__ == "__main__":
    main()
