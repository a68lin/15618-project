#!/usr/bin/env python3
"""Print per-shape speedup tables from a results CSV written by tcomp --csv."""
import csv
import sys
from collections import OrderedDict

path = sys.argv[1] if len(sys.argv) > 1 else "results.csv"
shapes = OrderedDict()
with open(path) as f:
    for row in csv.DictReader(f):
        key = (int(row["rows"]), int(row["cols"]))
        shapes.setdefault(key, []).append(row)

for (R, C), rows in shapes.items():
    mb = R * C * 4 / 1e6
    by = {r["impl"]: r for r in rows}
    base = float(by["cpu_serial"]["kernel_ms"]) if "cpu_serial" in by else None
    print(f"\n=== {R} x {C}  ({mb:.1f} MB fp32)")
    print(f"{'impl':<16}{'compute ms':>11}{'+xfer ms':>10}{'DRAM GB/s':>10}{'vs serial':>11}{'decomp ms':>11}{'dec GB/s':>9}")
    codec = None
    for r in rows:
        name = r["impl"]
        if name.startswith("codec"):
            codec = r
            continue
        k = float(r["kernel_ms"]); e = float(r["end2end_ms"]); d = float(r["decomp_ms"])
        k_eff = k if k > 0 else e   # pipelined rows only have end-to-end time
        # bandwidth on the minimum bytes moved (input read once + frames written once)
        gbps = float(r["gbps"]) if r.get("gbps") else mb / k_eff
        dgb = float(r["dec_gbps"]) if r.get("dec_gbps") else 0
        print(f"{name:<16}{(f'{k:.3f}' if k > 0 else '-'):>11}{e:>10.3f}{gbps:>10.1f}"
              f"{(f'{base / k_eff:.1f}x' if base else '-'):>11}"
              f"{(f'{d:.3f}' if d > 0 else '-'):>11}{(f'{dgb:.0f}' if dgb > 0 else '-'):>9}")
    if codec:
        enc, dec = float(codec["end2end_ms"]), float(codec["decomp_ms"])
        print(f"H.265 encode {enc:.1f} ms, decode {dec:.1f} ms  ({codec['device']})")
        pre = min((float(r["end2end_ms"]) for r in rows if not r["impl"].startswith("codec")), default=0)
        if enc > 0:
            print(f"fastest preprocessing incl. transfers = {pre:.3f} ms = {100 * pre / (pre + enc):.2f}% of preprocess+encode")
