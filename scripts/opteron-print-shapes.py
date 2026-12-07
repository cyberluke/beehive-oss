#!/usr/bin/env python3
import json
for tag in ("gcc13", "clang23"):
    d = json.load(open(f"/home/nai-os/beellama-campaign/results/final_shapes_{tag}.json"))
    print(f"=== FINAL SHAPES N=5 ({tag}) ===")
    for r in d["cases"]:
        print(
            f"{r['name']:28s} med={r['median_ms']:7.3f}ms iqr={r['iqr_ms']:.3f} "
            f"{r['median_gib_s']:6.2f}GiB/s {r['cyc_per_weight']:.3f}c/w"
        )
