"""Make one complete bf16 model folder, for a fresh fine-tune (qlora_financial/train.py --model
<this folder>) or for serving (vLLM). A new LoRA can't be trained on top of another LoRA that is
still attached; merged, it's just a model.

  - with --adapter: fold the add-on into --base's weights (weights += LoRA's B x A). A fine-tune
    of a BASE model (its adapter folder carries Instruct's chat layout) first gets the same
    chat-marker rows train.py gave it (init_chat_rows), and both end markers become stop tokens.
  - without --adapter: just a bf16 copy of --base (the main read saves fp32, ~32 GB -> 16 GB).

    python3 -m training.cpt_financial.merge --adapter training/cpt_financial/outputs/run/adapter \
        --out /home/ubuntu/cpt_merged
    python3 -m training.cpt_financial.merge --base ~/cpt/main/model --out ~/models/cpt-bf16
    python3 -m training.cpt_financial.merge --base ~/models/cpt-bf16 --adapter ~/sft/cpt/adapter --out ~/models/cpt-sft
"""

import argparse

END_MARKERS = ("<|end_of_text|>", "<|eot_id|>")  # end of document, end of a chat turn


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", help="model the adapter was trained on (default: Llama-3-8B-Instruct)")
    ap.add_argument("--adapter", help="the trained add-on folder (none: bf16 copy of --base)")
    ap.add_argument("--out", required=True, help="where to save the merged model (~16 GB)")
    args = ap.parse_args()
    import torch
    from pathlib import Path
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from training.cpt_financial.pretrain import MODEL
    base = args.base or MODEL
    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16)
    tokenizer = AutoTokenizer.from_pretrained(base)
    if args.adapter:
        from peft import PeftModel
        if (Path(args.adapter) / "chat_template.jinja").exists() and not tokenizer.chat_template:
            from training.qlora_financial.train import init_chat_rows
            tokenizer = AutoTokenizer.from_pretrained(args.adapter)  # the borrowed chat layout
            init_chat_rows(model, tokenizer)  # the rows the fine-tune started from (not in the adapter)
            model.generation_config.eos_token_id = [tokenizer.convert_tokens_to_ids(t) for t in END_MARKERS]
        model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload()
    model.save_pretrained(args.out)
    tokenizer.save_pretrained(args.out)  # train.py and vLLM load the tokenizer from the model folder
    print(f"{base} + {args.adapter or 'no adapter'} -> {args.out} (bf16); "
          f"stop tokens {model.generation_config.eos_token_id}")


if __name__ == "__main__":
    main()
