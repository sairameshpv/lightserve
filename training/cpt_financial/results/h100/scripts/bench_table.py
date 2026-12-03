import json, sys
d0 = sys.argv[1]
for cfg in ["tp4_bf16", "tp4_fp8", "tp2_fp8", "tp4_bf16_spec"]:
    for c in [1, 8, 32, 128]:
        try:
            d = json.load(open(f"{d0}/{cfg}_c{c}.json"))
        except Exception:
            print(cfg, c, "missing"); continue
        print(f"{cfg:14s} c={c:<4d} req/s {d['request_throughput']:6.2f}  out tok/s {d['output_throughput']:6.0f}  "
              f"ttft p50 {d['median_ttft_ms']:5.0f}  tpot p50 {d['median_tpot_ms']:5.1f}  "
              f"e2e p50 {d['median_e2el_ms']:6.0f} p99 {d['p99_e2el_ms']:6.0f}  ok {d['completed']}")
