#!/usr/bin/env python3
"""Condense `ncu --csv --metrics ...` output to one line per kernel launch."""
import csv
import io
import sys
from collections import OrderedDict

text = open(sys.argv[1]).read()
start = text.find('"ID"')          # skip program stdout printed before the CSV
rows = list(csv.DictReader(io.StringIO(text[start:])))
launches = OrderedDict()
for r in rows:
    key = r["ID"]
    d = launches.setdefault(key, {"kernel": r.get("Kernel Name", "?"), "block": r.get("Block Size", ""),
                                  "grid": r.get("Grid Size", "")})
    d[r["Metric Name"]] = (r["Metric Value"].replace(",", ""), r.get("Metric Unit", ""))

def val(d, m, scale_to=None):
    if m not in d:
        return float("nan")
    v, u = d[m]
    try:
        v = float(v)
    except ValueError:
        return float("nan")
    mult = {"byte": 1, "Kbyte": 1e3, "Mbyte": 1e6, "Gbyte": 1e9, "KB": 1e3, "MB": 1e6, "GB": 1e9,
            "nsecond": 1e-3, "usecond": 1, "msecond": 1e3, "ns": 1e-3, "us": 1, "ms": 1e3}
    return v * mult.get(u, 1)

print(f"{'kernel':<44}{'block':>14}{'grid':>18}{'time us':>9}{'DRAM rd MB':>11}{'DRAM wr MB':>11}"
      f"{'DRAM %pk':>9}{'L2 hit%':>8}{'warps%':>8}{'regs':>6}")
seen = set()
for d in launches.values():
    kn = d["kernel"].replace("void ", "").replace("(int)", "")
    name = kn[:kn.index(">") + 1] if "<" in kn.split("(")[0] else kn.split("(")[0]
    name = name[:43]
    sig = (name, d["block"], d["grid"])
    if sig in seen:           # warm-up and timed launch are identical; show once
        continue
    seen.add(sig)
    print(f"{name:<44}{d['block']:>14}{d['grid']:>18}"
          f"{val(d, 'gpu__time_duration.sum'):>9.1f}"
          f"{val(d, 'dram__bytes_read.sum') / 1e6:>11.1f}{val(d, 'dram__bytes_write.sum') / 1e6:>11.1f}"
          f"{val(d, 'dram__throughput.avg.pct_of_peak_sustained_elapsed'):>9.1f}"
          f"{val(d, 'lts__t_sector_hit_rate.pct'):>8.1f}"
          f"{val(d, 'sm__warps_active.avg.pct_of_peak_sustained_active'):>8.1f}"
          f"{val(d, 'launch__registers_per_thread'):>6.0f}")
