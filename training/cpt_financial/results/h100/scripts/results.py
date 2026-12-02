import json, math, statistics as st
G = {"add-on control": ["control"] + [f"control_s{i}" for i in range(1, 5)],
     "add-on reader": ["reader"] + [f"reader_s{i}" for i in range(1, 5)],
     "add-on mix50": ["mix50", "mix50_s1", "mix50_s2"],
     "all-weights control": ["full_control", "full_control_s1", "full_control_s2"],
     "all-weights reader": ["full_reader", "full_reader_s1", "full_reader_s2"],
     "all-weights mix50": ["full_mix50"], "v3 (reference)": ["v3"]}
SETS = ("ConvFinQA", "FinQA", "TAT-QA")
def scores(m):
    r = json.load(open(f"/home/ubuntu/exams/{m}/official/summary.json"))["results"]
    n = sum(r[s]["n"] for s in SETS)
    d = {s: r[s]["fair_calc"] for s in SETS}
    d["official fair+calc"] = sum(r[s]["fair_calc"] * r[s]["n"] for s in SETS) / n
    d["official exact"] = sum(r[s]["official"] * r[s]["n"] for s in SETS) / n
    calc = [l for l in open(f"/home/ubuntu/exams/calc_{m}.log") if l.startswith("ALL")]
    d["ours 1404"] = float(calc[-1].split()[2].rstrip("%"))
    return d
cols = list(SETS) + ["official fair+calc", "official exact", "ours 1404"]
print(f"{'group':22s} n " + " ".join(f"{c:>13s}" for c in cols))
per = {}
for g, ms in G.items():
    rows = [scores(m) for m in ms]
    per[g] = rows
    cells = []
    for c in cols:
        v = [r[c] for r in rows]
        cells.append(f"{st.mean(v):6.1f}±{st.stdev(v):4.1f}" if len(v) > 1 else f"{v[0]:6.1f}      ")
    print(f"{g:22s} {len(ms)} " + " ".join(f"{x:>13s}" for x in cells))
def welch(a, b):
    ma, mb, va, vb = st.mean(a), st.mean(b), st.variance(a), st.variance(b)
    t = (ma - mb) / math.sqrt(va / len(a) + vb / len(b))
    return ma - mb, t
print("\nreader - control (mean difference, Welch t):")
for kind in ("add-on", "all-weights"):
    for c in ("official fair+calc", "official exact", "ours 1404"):
        a = [r[c] for r in per[f"{kind} reader"]]; b = [r[c] for r in per[f"{kind} control"]]
        d, t = welch(a, b)
        print(f"  {kind:12s} {c:20s} {d:+5.2f}  t={t:+.2f}")
print("all-weights - add-on, control:", end=" ")
for c in ("official fair+calc", "official exact", "ours 1404"):
    d, t = welch([r[c] for r in per["all-weights control"]], [r[c] for r in per["add-on control"]])
    print(f"{c} {d:+.2f} (t={t:+.2f});", end=" ")
print()
