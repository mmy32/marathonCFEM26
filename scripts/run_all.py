#!/usr/bin/env python3
"""Rerun every analysis step in order, from data/final_dataset/FINAL_DATASET.csv: rewrites every
chart and table in outputs/ behind the final report, presentation and poster (about 75 minutes).
Each step is a script that can also be run on its own (README.md lists them with what they need).
A step whose inputs are missing is skipped with a note: plot_data_coverage.py needs the parsed
filings (data/ixbrl/combined/wide_all.csv, 1.8 GB), which are in the optional pipeline-data zip. Stops at the first step
that fails.

usage: python scripts/run_all.py              every step
       python scripts/run_all.py --from NAME  start at step NAME (e.g. after a failure)
       python scripts/run_all.py --list       list the steps
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "1_data_processing"))
from paths import EDA_PLOTS_DIR, FINAL_DIR, INDEX_PLOTS_DIR, IXBRL_WIDE_ALL_CSV, METADATA_CSV, MODEL_DIR, \
    PRESENTATION_DIR, REFERENCE_DIR, RISK_MONITOR_DIR, UNIVERSE_DIR  # noqa: E402

DATASET = FINAL_DIR / "FINAL_DATASET.csv"
UNIVERSE = UNIVERSE_DIR / "BDC_filings_2001_present.csv"

# (name, script and arguments, files it needs, about how many minutes, what it writes)
STEPS = [
    ("model", ["scripts/run_model.py"], [DATASET, UNIVERSE], 15,
     "the early-warning model: outputs/model/, data/model/"),
    ("horizons", ["scripts/run_horizons.py"], [DATASET], 20,
     "the model at 3- and 4-quarter windows: outputs/model/horizons/"),
    ("risk_monitor", ["scripts/run_risk_monitor.py"], [DATASET], 3,
     "warning signs and BDC exposure: outputs/risk_monitor/signals/"),
    ("case_studies", ["scripts/run_distress_event_study.py"], [DATASET, UNIVERSE, REFERENCE_DIR / "case_studies.csv"], 3,
     "case studies: outputs/risk_monitor/distress/"),
    ("index", ["src/2_index_construction/index_construction.py"], [DATASET, REFERENCE_DIR / "cdli.csv"], 2,
     "the BDC loan index against the CDLI: outputs/index_construction_plots/"),
    ("company_list", ["scripts/run_company_list.py", "--check"], [DATASET], 20,
     "the 2026Q2 watch list, each company once, and the duplicate-name check: outputs/model/"),
    ("bdc_growth", ["src/1_data_processing/bdc_growth.py"], [DATASET], 1,
     "BDC growth: outputs/eda_plots/"),
    ("dataset_overview", ["src/1_data_processing/dataset_overview.py"], [DATASET], 1,
     "dataset summary: outputs/eda_plots/"),
    ("data_coverage", ["src/1_data_processing/plot_data_coverage.py"], [METADATA_CSV, IXBRL_WIDE_ALL_CSV], 1,
     "filing coverage: outputs/index_construction_plots/"),
    ("presentation_charts", ["scripts/run_presentation_charts.py"], [], 1,
     "the presentation's and the poster's charts: outputs/final_presentation/"),
    ("look_ahead", ["scripts/check_look_ahead.py"], [DATASET], 8,
     "the look-ahead check: outputs/model/look_ahead_check.csv"),
]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--from", dest="start", choices=[s[0] for s in STEPS], help="start at this step")
    ap.add_argument("--list", action="store_true", help="list the steps and stop")
    a = ap.parse_args()
    if a.list:
        for name, cmd, _, minutes, what in STEPS:
            print(f"{name:20s} about {minutes:2d} min  python {' '.join(cmd)}\n{'':20s} {what}")
        return
    for d in (EDA_PLOTS_DIR, INDEX_PLOTS_DIR, RISK_MONITOR_DIR, MODEL_DIR, PRESENTATION_DIR):
        d.mkdir(parents=True, exist_ok=True)        # some steps expect their output folder to exist
    first = [s[0] for s in STEPS].index(a.start) if a.start else 0
    t0, done, skipped = time.time(), [], []
    for name, cmd, needs, minutes, what in STEPS[first:]:
        missing = [str(p.relative_to(ROOT)) for p in needs if not p.exists()]
        if missing:
            print(f"\n=== {name}: skipped, missing {', '.join(missing)}", flush=True)
            skipped.append(name)
            continue
        print(f"\n=== {name} (about {minutes} min): python {' '.join(cmd)}", flush=True)
        t = time.time()
        r = subprocess.run([sys.executable, *cmd], cwd=ROOT)
        if r.returncode != 0:
            sys.exit(f"\n{name} failed (exit {r.returncode}); fix it, then rerun with --from {name}")
        print(f"=== {name}: done in {(time.time() - t) / 60:.1f} min", flush=True)
        done.append(name)
    print(f"\nAll done in {(time.time() - t0) / 60:.0f} min: {len(done)} steps run"
          + (f", skipped: {', '.join(skipped)}" if skipped else ""))


if __name__ == "__main__":
    main()
