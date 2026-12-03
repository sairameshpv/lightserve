"""Serving-study prompts: 400 official exam questions (seeded, the three exams' shares kept), in the
70B's own chat layout, each with output_tokens = the length of the fine-tuned 70B's own answer to it
(so every server configuration generates exactly the same amount, with --ignore-eos).

~/venv/bin/python make_bench_data.py ~/exams/llama70b_v3/official/answers.jsonl ~/bench_prompts.jsonl
"""
import json, random, sys
from pathlib import Path
from transformers import AutoTokenizer
from training.qlora_financial.official_eval import BUILDERS

answers = {r["id"]: r["answer"] for r in map(json.loads, open(sys.argv[1])) if "error" not in r}
tok = AutoTokenizer.from_pretrained(str(Path.home() / "models/llama70b_v3-sft"))
official = Path("training/corpus_prep/data/official")
questions = [q for name, build in BUILDERS.items() for q in build(json.loads((official / name).read_text()))]
questions = [q for q in questions if q["id"] in answers]
random.Random(42).shuffle(questions)
picked = questions[:400]
with open(sys.argv[2], "w") as f:
    for q in picked:
        prompt = tok.apply_chat_template(q["messages"], tokenize=False, add_generation_prompt=True)
        out = len(tok(answers[q["id"]], add_special_tokens=False).input_ids) + 1  # + the end marker
        f.write(json.dumps({"prompt": prompt, "output_tokens": out, "source": q["source"]}) + "\n")
lens_in = [len(tok(json.loads(l)["prompt"], add_special_tokens=False).input_ids) for l in open(sys.argv[2])]
lens_out = [json.loads(l)["output_tokens"] for l in open(sys.argv[2])]
print(f"{len(picked)} prompts; prompt tokens mean {sum(lens_in)/len(lens_in):.0f} max {max(lens_in)}; "
      f"answer tokens mean {sum(lens_out)/len(lens_out):.1f} max {max(lens_out)}")
