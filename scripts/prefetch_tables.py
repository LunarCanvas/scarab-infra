#!/usr/bin/env python3
"""Build the DCACHE and MLC prefetcher tables for the CSE220 final project.

For every configuration and workload (SimPoint-weighted), it reports:

  IPC          weighted IPC (identical in both tables)
  Speedup      IPC / baseline IPC - 1
  Misses       on-path demand misses at that level
  Coverage     (baseline misses - misses) / baseline misses
               share of the baseline's misses the prefetcher removed;
               negative when prefetching causes extra misses (pollution)
  Accuracy     used / issued   share of issued prefetches a demand later hit
  Timeliness   used / (used + late)   share of useful prefetches that arrived
                                      before the demand needed the line

  misses = DCACHE_MISS / MLC_MISS (DCACHE counts every missing load/store,
           so it is compared only against itself, never against used)
  used   = PREF_<LVL>_TOTAL_USED (first demand hit on a prefetched line)
  issued = PREF_DL0REQ_QUEUE_SENTREQ / PREF_UMLC_REQ_QUEUE_SENTREQ
           (prefetches that missed the target cache and were sent down;
           PREF_<LVL>_TOTAL_SENT is NOT used: it counts only DRAM-bound ones)
  late   = <LVL>_PREF_LATE (demand merged into a still in-flight prefetch)

The "Overall (k/n)" row covers only the k workloads where both the config and
the baseline finished: summed counts and the geometric-mean speedup. Workloads
with no data show n/a instead of being counted as zero misses.
Writes dcache_table.{csv,md} and mlc_table.{csv,md}.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set

INFRA_ROOT = Path(__file__).resolve().parents[1]
if str(INFRA_ROOT) not in sys.path:
    sys.path.insert(0, str(INFRA_ROOT))

from scarab_stats import stat_aggregator  # noqa: E402

DEFAULT_STATS = Path(
    "/home/linden2/simulations/spec2017_rate_int_v2_top3_prefetch/collected_stats.csv"
)

LEVELS = {
    "dcache": {"miss": "DCACHE_MISS", "used": "PREF_DCACHE_TOTAL_USED",
               "sent": "PREF_DL0REQ_QUEUE_SENTREQ", "late": "DCACHE_PREF_LATE"},
    "mlc": {"miss": "MLC_MISS", "used": "PREF_MLC_TOTAL_USED",
            "sent": "PREF_UMLC_REQ_QUEUE_SENTREQ", "late": "MLC_PREF_LATE"},
}
COLUMNS = ["Config", "Workload", "IPC", "Speedup", "Misses", "Coverage", "Accuracy", "Timeliness"]


def counter_name(available: Set[str], base: str) -> Optional[str]:
    for candidate in (f"{base}_count", base):
        if candidate in available:
            return candidate
    return None


def num(value: object) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return math.nan
    return result if math.isfinite(result) else math.nan


def ratio(a: float, b: float) -> float:
    return a / b if b > 0 and math.isfinite(a) else math.nan


def metrics(c: Dict[str, float], base_miss: float) -> Dict[str, float]:
    return {
        "Misses": c["miss"],
        "Coverage": ratio(base_miss - c["miss"], base_miss),
        "Accuracy": ratio(c["used"], c["sent"]),
        "Timeliness": ratio(c["used"], c["used"] + c["late"]),
    }


def fmt(col: str, v: object) -> str:
    if isinstance(v, str):
        return v
    if not math.isfinite(v):
        return "n/a"
    if col == "IPC":
        return f"{v:.3f}"
    if col == "Misses":
        return f"{v:,.0f}"
    return f"{100 * v + 0.0:.1f}%".replace("-0.0%", "0.0%")


def write(rows: List[Dict[str, object]], base: Path, title: str) -> None:
    with base.with_suffix(".csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    lines = [f"### {title}", "", "| " + " | ".join(COLUMNS) + " |",
             "|" + "---|" * len(COLUMNS)]
    lines += ["| " + " | ".join(fmt(c, r[c]) for c in COLUMNS) + " |" for r in rows]
    base.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print(f"wrote {base.with_suffix('.md')}")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("stats_csv", nargs="?", type=Path, default=DEFAULT_STATS)
    p.add_argument("--configs", nargs="+")
    p.add_argument("--baseline", default="Baseline",
                   help="config that coverage is measured against")
    p.add_argument("--workloads", nargs="+", help="subset of workloads (short names ok)")
    p.add_argument("--output-dir", type=Path)
    args = p.parse_args()

    path = args.stats_csv.expanduser().resolve()
    if not path.is_file():
        print(f"ERROR: {path} not found", file=sys.stderr)
        return 1
    out = (args.output_dir or path.parent).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)

    exp = stat_aggregator().load_experiment_csv(str(path))
    available = set(exp.get_stats())
    configs = args.configs or sorted(exp.get_configurations())
    workloads = sorted(exp.get_workloads())
    if args.workloads:
        workloads = [w for w in workloads if w in args.workloads
                     or w.rsplit("/", 1)[-1] in args.workloads]

    if "IPC" not in available:
        print("ERROR: IPC missing; rerun ./sci --collect-stats", file=sys.stderr)
        return 1
    names: Dict[str, str] = {}
    for spec in LEVELS.values():
        for base in spec.values():
            name = counter_name(available, base)
            if name is None:
                print(f"ERROR: stat {base} not in {path}", file=sys.stderr)
                return 1
            names[base] = name

    if args.baseline not in exp.get_configurations():
        print(f"ERROR: baseline config {args.baseline} not in {path}", file=sys.stderr)
        return 1
    if args.baseline in configs:  # list the baseline first
        configs = [args.baseline] + [c for c in configs if c != args.baseline]
    queried = configs if args.baseline in configs else [args.baseline, *configs]
    agg = exp.retrieve_stats(queried, ["IPC", *names.values()], workloads,
                             aggregation_level="Workload")
    if agg is None:
        print("ERROR: stat aggregation failed", file=sys.stderr)
        return 1

    def ipc_of(config: str, wl: str) -> float:
        return num(agg[f"{config} {wl} IPC"])

    def has_data(config: str, wl: str) -> bool:
        # A run with no IPC never finished (or never ran); its counters are
        # missing too and must not be read as "0 misses".
        return ipc_of(config, wl) > 0

    def counts_for(config: str, wl: str, spec: Dict[str, str]) -> Dict[str, float]:
        raw = {k: num(agg[f"{config} {wl} {names[b]}"]) for k, b in spec.items()}
        # A counter absent from a finished run means the event never happened.
        return {k: (0.0 if math.isnan(v) else v) for k, v in raw.items()}

    nan_counts = {"Misses": math.nan, "Coverage": math.nan,
                  "Accuracy": math.nan, "Timeliness": math.nan}
    for level, spec in LEVELS.items():
        rows: List[Dict[str, object]] = []
        for config in configs:
            totals = {k: 0.0 for k in spec}
            base_total = 0.0
            ratios: List[float] = []
            missing: List[str] = []
            for wl in workloads:
                short = wl.rsplit("/", 1)[-1]
                ipc = ipc_of(config, wl)
                base_ipc = ipc_of(args.baseline, wl)
                if not (has_data(config, wl) and has_data(args.baseline, wl)):
                    missing.append(short)
                    rows.append({"Config": config, "Workload": short,
                                 "IPC": ipc if ipc > 0 else math.nan,
                                 "Speedup": math.nan, **nan_counts})
                    continue
                counts = counts_for(config, wl, spec)
                base_miss = counts_for(args.baseline, wl, spec)["miss"]
                for k in totals:
                    totals[k] += counts[k]
                base_total += base_miss
                ratios.append(ipc / base_ipc)
                rows.append({"Config": config, "Workload": short, "IPC": ipc,
                             "Speedup": ipc / base_ipc - 1, **metrics(counts, base_miss)})
            # Overall covers only workloads where both this config and the
            # baseline finished, so every config is compared like for like.
            speedup = math.exp(sum(map(math.log, ratios)) / len(ratios)) - 1 if ratios else math.nan
            rows.append({"Config": config, "Workload": f"Overall ({len(ratios)}/{len(workloads)})",
                         "IPC": math.nan, "Speedup": speedup, **metrics(totals, base_total)})
            if missing and level == "dcache":
                print(f"WARNING: {config}: no data for {', '.join(missing)}", file=sys.stderr)
        write(rows, out / f"{level}_table", f"{level.upper()} prefetching")
    return 0


if __name__ == "__main__":
    sys.exit(main())
