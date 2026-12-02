"""Same three text openings on the base model and the read model; greedy, 150 new tokens, 1 GPU."""
import json, sys, torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PROMPTS = [
    "Occidental Petroleum Corporation\nItem 7. Management's Discussion and Analysis of Financial Condition "
    "and Results of Operations\n\nOverview\n\nNet sales for 2019 increased",
    "Occidental Petroleum Corporation\nLiquidity and Capital Resources\n\nOccidental's principal sources of revenue are",
    "Occidental Petroleum Corporation\nResults of Operations\n\nOccidental's revenue decreased in 2015 primarily due to",
]
MODELS = {"base": "/home/ubuntu/models/Meta-Llama-3-8B", "read": "/home/ubuntu/cpt/main/model"}

out = {}
for name, path in MODELS.items():
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).to("cuda").eval()
    for i, p in enumerate(PROMPTS):
        ids = tok(p, return_tensors="pt").to("cuda")
        with torch.no_grad():
            gen = model.generate(**ids, max_new_tokens=150, do_sample=False, pad_token_id=tok.eos_token_id)
        out.setdefault(i, {"prompt": p})[name] = tok.decode(gen[0, ids["input_ids"].shape[1]:], skip_special_tokens=True)
    del model
    torch.cuda.empty_cache()
json.dump(out, open(sys.argv[1], "w"), indent=1)
for i, r in out.items():
    print(f"\n######## PROMPT {i + 1}: ...{r['prompt'][-60:]!r}")
    for name in MODELS:
        print(f"--- {name}:\n{r[name]}")
