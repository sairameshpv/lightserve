"""The 70B's next-word probabilities for every answer word of the 8B's training data, for
"matching the teacher" training (train.py --teacher): for each answer token, the teacher's 20 most
likely next tokens and their log-probabilities (fp16), from one pass over the gold answer.

The 70B and the 8B split text into the same token numbers (they differ only in unused reserved-token
names), so the answer tokens are identical; each model sees the question in its own chat layout.
Examples are keyed by the hash of the 8B's full token sequence, which train.py recomputes.

CUDA_VISIBLE_DEVICES=0,1 python -m training.qlora_financial.teacher_logprobs --shard 0 --num-shards 2 ...
"""

import hashlib

K = 20


def example_key(ids) -> str:
    return hashlib.sha1(",".join(map(str, ids)).encode()).hexdigest()


def _ids(out) -> list:
    """apply_chat_template's token ids: transformers 5 returns a dict ({input_ids, attention_mask})."""
    return list(out["input_ids"] if hasattr(out, "keys") else out)


def split_answer(tok, prompt: list, completion: list) -> tuple:
    """(full token ids, answer ids) as TRL builds them for a prompt-completion example: the prompt
    with the assistant header, then whatever the full conversation adds (answer + end marker)."""
    p = _ids(tok.apply_chat_template(prompt, add_generation_prompt=True, tokenize=True))
    full = _ids(tok.apply_chat_template(prompt + completion, tokenize=True))
    assert full[: len(p)] == p, "prompt is not a prefix of the full conversation"
    return full, full[len(p):]


def teacher_topk(model, prompt_ids: list, answer_ids: list, k: int = K) -> tuple:
    """Top-k next-token ids [n, k] (int32) and log-probabilities (fp16) at the n positions that
    predict each answer token; the output layer runs only at those positions."""
    import torch
    device = next(model.parameters()).device
    ids = torch.tensor([prompt_ids + answer_ids], device=device)
    with torch.no_grad():
        hidden = model.model(input_ids=ids).last_hidden_state[0]
        start = len(prompt_ids) - 1
        h = hidden[start: start + len(answer_ids)].to(model.lm_head.weight.device)
        lp = torch.log_softmax(model.lm_head(h).float(), -1)
        top = lp.topk(k, -1)
    return top.indices.int().cpu().numpy(), top.values.half().cpu().numpy()


def main():
    import argparse, json, time
    from pathlib import Path
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--teacher", required=True, help="the fine-tuned 70B (merged bf16 folder)")
    ap.add_argument("--student-tokenizer", required=True, help="the 8B being trained (its chat layout)")
    ap.add_argument("--data", default="training/qlora_financial/data/v3/train.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--chunk", type=int, default=1000, help="examples per saved file (a restart resumes)")
    ap.add_argument("--limit", type=int, help="first N examples only (trial)")
    args = ap.parse_args()
    rows = [json.loads(line) for line in open(args.data)][: args.limit]
    mine = list(range(args.shard, len(rows), args.num_shards))
    s_tok, t_tok = AutoTokenizer.from_pretrained(args.student_tokenizer), AutoTokenizer.from_pretrained(args.teacher)
    # 70B in bf16 = 141 GB on 2 GPUs of 80 GB: "auto" alone keeps a margin and could put layers on the CPU
    model = AutoModelForCausalLM.from_pretrained(
        args.teacher, dtype=torch.bfloat16, device_map="auto",
        max_memory={i: "79GiB" for i in range(torch.cuda.device_count())}).eval()
    assert "cpu" not in set(map(str, model.hf_device_map.values())), "part of the teacher landed on the CPU"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for c in range(0, len(mine), args.chunk):
        path = out / f"part{args.shard}_{c // args.chunk:03d}.npz"
        if path.exists():
            continue
        t0, keys, offsets, all_ids, all_lp, agree, n_tok = time.time(), [], [0], [], [], 0, 0
        for i in mine[c: c + args.chunk]:
            prompt, completion = rows[i]["messages"][:2], rows[i]["messages"][2:]
            full, answer = split_answer(s_tok, prompt, completion)
            t_prompt = _ids(t_tok.apply_chat_template(prompt, add_generation_prompt=True, tokenize=True))
            ids, lp = teacher_topk(model, t_prompt, answer)
            keys.append(example_key(full))
            all_ids.append(ids)
            all_lp.append(lp)
            offsets.append(offsets[-1] + len(answer))
            agree += int((ids[:, 0] == np.array(answer)).sum())
            n_tok += len(answer)
        np.savez(path.with_suffix(".tmp.npz"), keys=np.array(keys), offsets=np.array(offsets, dtype=np.int64),
                 ids=np.concatenate(all_ids), lp=np.concatenate(all_lp))
        path.with_suffix(".tmp.npz").rename(path)
        print(f"{path.name}: {len(keys)} examples, {n_tok} answer tokens, teacher's top word = gold "
              f"{100 * agree / n_tok:.1f}%, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
