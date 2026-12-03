# Paired sign test (exact two-sided binomial on the discordant questions), per seed pair and pooled.
import json, os, math
H = os.path.expanduser("~/exams")
def load(n):
    return {(r["source"], r["id"]): r["fair_calc"] for r in map(json.loads, open(f"{H}/{n}/official/answers.jsonl"))}
def p2(a, b):
    n, k = a + b, min(a, b)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)
T = [0, 0]
for base, kd in [("mix50", "kd_mix50"), ("mix50_s1", "kd_mix50_s1"), ("mix50_s2", "kd_mix50_s2")]:
    A, B = load(base), load(kd)
    fixed = sum(1 for q in A if B[q] and not A[q]); broke = sum(1 for q in A if A[q] and not B[q])
    same = sum(1 for q in A if A[q] == B[q])
    T[0] += fixed; T[1] += broke
    print(f"{kd:12s} vs {base:9s} fixed +{fixed} broke -{broke} p={p2(fixed, broke):.3f} (n={len(A)})")
print(f"pooled (not independent questions; indicative only): +{T[0]} -{T[1]} p={p2(*T):.4f}")
