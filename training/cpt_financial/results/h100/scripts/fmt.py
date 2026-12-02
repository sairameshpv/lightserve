import json, re, statistics as st
def load(m): return {r["id"]: r for r in map(json.loads, open(f"/home/ubuntu/exams/{m}/official/answers.jsonl")) if "error" not in r}
a, f = load("control"), load("full_control")
def final(x): m = re.findall(r"Answer:\s*(.*)", x["answer"]); return m[-1].strip() if m else x["answer"][-40:]
def decimals(s): m = re.search(r"-?\d+(?:\.(\d+))?", s.replace(",", "")); return len(m.group(1) or "") if m else None
for name, d in (("add-on control", a), ("all-weights control", f)):
    dec = [decimals(final(r)) for r in d.values() if r["numeric"]]
    dec = [x for x in dec if x is not None]
    print(f"{name:20s} answer chars {st.mean(len(r['answer']) for r in d.values()):5.0f}  median decimals {st.median(dec)}  "
          f"share with >=2 decimals {sum(x >= 2 for x in dec) / len(dec):.0%}  has 'Answer:' {sum('Answer:' in r['answer'] for r in d.values()) / len(d):.0%}")
both = [i for i in a if i in f and a[i]["official"] and not f[i]["official"] and f[i]["fair_calc"]]
print(f"\n{len(both)} questions: add-on exact-right, all-weights exact-wrong but fair+calc right. Examples:")
for i in both[:6]:
    print(f"  gold {a[i]['gold']:>10s} | add-on {final(a[i]):>12s} | all-weights {final(f[i]):>12s}")
