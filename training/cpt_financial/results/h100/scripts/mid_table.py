import json, os, statistics as st
H = os.path.expanduser("~/exams")
groups = {"E": ["midE", "midE_s1", "midE_s2"], "P": ["midP", "midP_s1", "midP_s2"]}
tot = {}
for g, names in groups.items():
    for n in names:
        r = json.load(open(f"{H}/{n}/official/summary.json"))["results"]
        all_ = sum(v["n"] * v["fair_calc"] for v in r.values()) / sum(v["n"] for v in r.values())
        tot.setdefault(g, []).append(all_)
        print(f"{n:12s} all {all_:5.1f}  " + "  ".join(f"{k} {v['fair_calc']:5.1f}" for k, v in r.items()))
for g, xs in tot.items():
    print(f"{g}: mean {st.mean(xs):.2f} sd {st.stdev(xs):.2f}")
