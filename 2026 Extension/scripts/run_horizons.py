#!/usr/bin/env python3
"""The scorecard at longer outcome windows: non-accrual within 3 and within 4 quarters instead of 2
(the final report's section 7.8 and appendix A's four-quarter timing table). Only config.HORIZON
changes; the four signs, caps, sample rules and logistic regression are the model's. For each window
it rebuilds the model panel and scores every quarter out of sample the rolling way of docs/14 (by a
fit on the windows closed by then), then compares the windows with each other and with the mark
alone, above all on 2024Q4-2025Q2, the quarters all three windows can score. The 2-quarter rows read
the panel and rolling scores scripts/run_model.py saves in data/model/, so run that first.

Writes data/model/horizons/ (the 3- and 4-quarter panels and rolling scores, about 3 minutes each)
and outputs/model/horizons/ (five tables). About 20 minutes; `--cached` reuses the saved panels and
scores. See docs/14_early_warning_model.md, section 4, "Longer horizons".

usage: python scripts/run_horizons.py [--cached]
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
import warnings
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "1_data_processing"))
from paths import FINAL_DIR, MODEL_DATA_DIR, MODEL_DIR, add_code_dirs_to_path  # noqa: E402
add_code_dirs_to_path()

DATA = MODEL_DATA_DIR / "horizons"
OUT = MODEL_DIR / "horizons"
HS = [2, 3, 4]                      # outcome windows, in quarters; 2 is the model's own
LONGER = [3, 4]
LAST_Q = "2026Q2"                   # the last quarter in the data
KEYS = ["borrower", "qsort"]
t0 = time.time()

warnings.filterwarnings("ignore")
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)


def log(*a):
    print(f"[{time.time() - t0:5.0f}s]", *a, flush=True)


def build(h: int) -> None:
    """The model panel with an outcome window of h quarters, and its rolling out-of-sample scores.
    Runs in its own process: common, evaluation, targets and analysis bind config.HORIZON when they
    are imported, so it is set before any of them is."""
    import config
    config.HORIZON = h
    import analysis as A
    import common
    import evaluation
    import targets
    from common import q_sort
    from monitor_panel import build_monitor_panel
    from panel import build_model_panel
    assert common.HORIZON == evaluation.HORIZON == targets.HORIZON == A.HORIZON == h, "HORIZON not set"

    DATA.mkdir(parents=True, exist_ok=True)
    panel = DATA / f"panel_h{h}.csv"
    log(f"h={h}: tranche panel ...")
    tr, rows = build_monitor_panel(FINAL_DIR / "FINAL_DATASET.csv")
    log(f"h={h}: model panel ...")
    m, _ = build_model_panel(tr, rows)
    del tr, rows
    m.to_csv(panel, index=False)
    m = pd.read_csv(panel, float_precision="round_trip")      # as run_model.py --cached reads its panel
    log(f"h={h}: {len(m):,} rows -> {panel}")

    last_q = q_sort(LAST_Q) - h                 # the last signal quarter whose window closes in the data
    log(f"h={h}: window of the last quarter scored:", m.loc[m["qsort"] == last_q, "outcome_q"].iloc[0])
    roll = A.rolling(m, last_q)                 # every spec; quarter q fitted on signals <= q - h
    roll.to_csv(DATA / f"rolling_h{h}.csv", index=False)
    log(f"h={h}: rolling quarters:", sorted(roll["cal_q"].unique()))
    print(roll[roll["spec"] == "scorecard"].groupby("cal_q").agg(
        n=("y", "size"), events=("y", "sum"), train_last_q=("train_last_q", "first")), flush=True)


def load(h: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    if h == 2:
        files = [MODEL_DATA_DIR / "model_panel.csv", MODEL_DATA_DIR / "rolling_predictions.csv"]
    else:
        files = [DATA / f"panel_h{h}.csv", DATA / f"rolling_h{h}.csv"]
    for f in files:
        if not f.exists():
            sys.exit(f"{f} not found: run scripts/run_model.py first" if h == 2 else f"{f} not found")
    return tuple(pd.read_csv(f, float_precision="round_trip") for f in files)


def evaluate() -> None:
    """The five tables, from the saved panels and rolling scores of every window."""
    import analysis as A
    from common import q_sort
    from config import HALF_LIFE, MIN_GAIN
    from evaluation import auc_gain, ratio_ci
    from features import PREDICTOR_CAPS
    from frames import model_frame
    from models.logit import fit_predict
    from specs import CANDIDATES, SCORECARD, SIGN_NAMES

    common_qs = (q_sort("2024Q4"), q_sort("2025Q2"))       # the rolling quarters every window has
    OUT.mkdir(parents=True, exist_ok=True)
    panels, rolls = {}, {}
    for h in HS:
        panels[h], rolls[h] = load(h)
    log("loaded")

    # ---- checks: the signs and the sample do not depend on the window; outcomes nest
    signs = ["price", "fall_1q", "max_drawdown", "pik_past_year", "pik_switch", "in_sample", "na_risk_set", "na_status"]
    for h in LONGER:
        j = panels[2][KEYS + signs + ["y_event"]].merge(panels[h][KEYS + signs + ["y_event", "outcome_q"]], on=KEYS,
                                                        how="outer", suffixes=("", "_h"), indicator=True)
        assert (j["_merge"] == "both").all(), f"h={h}: rows differ"
        for c in signs:
            a, b = j[c], j[c + "_h"]
            same = (a == b) | (a.isna() & b.isna())
            assert same.all(), f"h={h}: {c} differs in {(~same).sum()} rows"
        both = j["y_event"].notna() & j["y_event_h"].notna()
        assert (j.loc[both, "y_event_h"] >= j.loc[both, "y_event"]).all(), f"h={h}: outcomes do not nest"
        lost = (j["y_event"] == 1) & j["y_event_h"].isna() & (j["qsort"] <= q_sort(LAST_Q) - h)
        log(f"h={h}: signs identical in all {len(j):,} rows; outcomes nest; window e.g. "
            f"{j.loc[j['qsort'] == q_sort('2025Q2'), 'outcome_q'].iloc[0]}; 2-quarter events unlabelled here: {lost.sum()}")

    # ---- events per window
    rows = []
    for h in HS:
        m = panels[h]
        last = q_sort(LAST_Q) - h
        r = m[m["na_risk_set"].astype(bool) & m["window_complete"].astype(bool) & (m["qsort"] <= last)]
        lab = r[r["y_event"].notna()]
        ex = r["y_event"].isna() & r["exited"].astype(bool)
        ev = lab[lab["y_event"] == 1]
        first = ev["event_q"] - ev["qsort"]
        rows.append({"horizon": h, "signal_quarters": f"{r['cal_q'].min()}-{r['cal_q'].max()}",
                     "accruing_in_sample": len(r), "labelled": len(lab), "labelled_share": len(lab) / len(r),
                     "events": len(ev), "event_rate": len(ev) / len(lab), "borrowers_with_event": ev["borrower"].nunique(),
                     "exited_no_label": int(ex.sum()), "status_unknown": int((r["y_event"].isna() & ~ex).sum()),
                     **{f"events_first_t+{k}": int((first == k).sum()) for k in range(1, h + 1)}})
    counts = pd.DataFrame(rows)
    counts.to_csv(OUT / "event_counts_by_horizon.csv", index=False)
    log("events per window\n" + counts.round(4).to_string(index=False))

    # ---- the windows: one row per labelled borrower-quarter, scorecard (pred) and mark alone (mark)
    def windows(h):
        roll, m = rolls[h], panels[h]
        card, mark = roll[roll["spec"] == "scorecard"], roll[roll["spec"] == "mark alone"]
        p = (card[KEYS + ["cal_q", "y", "pred", "train_last_q"]]
             .merge(mark[KEYS + ["pred"]].rename(columns={"pred": "mark"}), on=KEYS, validate="one_to_one")
             .merge(m[KEYS + ["event_q"]], on=KEYS, validate="one_to_one"))
        last = p["qsort"].max()
        return {"all rolling quarters": p, "common 2024Q4-2025Q2": p[p["qsort"].between(*common_qs)],
                "latest quarter": p[p["qsort"] == last]}

    W = {h: windows(h) for h in HS}
    bm_rows = []
    for h in HS:
        bm = A.benchmark_comparison(W[h]).assign(horizon=h)
        cal = []
        for w, p in W[h].items():
            lo, hi = ratio_ci(p["y"], p["pred"], p["borrower"])
            top = p[A.score_decile(p) == 10]
            cal.append({"window": w, "model": "scorecard", "realized_to_predicted": p["y"].sum() / p["pred"].sum(),
                        "ratio_lo": lo, "ratio_hi": hi, "top_decile_event_rate": top["y"].mean(),
                        "train_last_q": ", ".join(sorted({str(x) for x in p["train_last_q"]}))})
        bm_rows.append(bm.merge(pd.DataFrame(cal), on=["window", "model"], how="left"))
        log(f"benchmarks h={h} done")
    bm = pd.concat(bm_rows, ignore_index=True)
    bm.to_csv(OUT / "benchmarks_by_horizon.csv", index=False)
    show = ["horizon", "window", "quarters", "model", "n", "events", "roc_auc", "roc_auc_lo", "roc_auc_hi", "pr_auc",
            "card_auc_gain", "card_auc_gain_lo", "card_auc_gain_hi", "card_pr_gain", "card_pr_gain_lo", "card_pr_gain_hi",
            "caught_10pct", "caught_20pct", "card_gain_20pct", "card_gain_20pct_lo", "card_gain_20pct_hi",
            "realized_to_predicted", "top_decile_event_rate"]
    log("scorecard against the mark alone\n" + bm[show].round(3).to_string(index=False))

    # ---- by when the event first shows (each group against the borrowers with no event)
    rows = []
    for h in HS:
        for w, p in W[h].items():
            if w == "latest quarter":
                continue
            ev, none = p["y"] == 1, p["y"] == 0
            first = p["event_q"] - p["qsort"]
            kinds = {"all events": ev, **{f"first at t + {k}": ev & (first == k) for k in range(1, h + 1)}}
            if h == 4:
                kinds["first at t + 3 or t + 4"] = ev & (first >= 3)
            for kind, k in kinds.items():
                d = p[k | none]
                g, lo, hi = auc_gain(d, d.assign(pred=d["mark"]))
                rows.append({"horizon": h, "window": w, "events": kind, "n_events": int(k.sum()),
                             "scorecard": A.roc_auc_score(d["y"], d["pred"]),
                             "mark_alone": A.roc_auc_score(d["y"], d["mark"]),
                             "gain": g, "gain_lo": lo, "gain_hi": hi})
        log(f"timing h={h} done")
    timing = pd.DataFrame(rows)
    timing.to_csv(OUT / "auc_by_event_timing.csv", index=False)
    log("by timing of the event\n" + timing.round(3).to_string(index=False))

    # ---- does the training window matter? the 2-quarter scorecard as it stood at q (fit on signals <= q - 2),
    # scored against the h-quarter outcome, against the scorecard refitted for h (fit on signals <= q - h)
    d2 = model_frame(panels[2], SCORECARD)
    rows = []
    for h in LONGER:
        dh = model_frame(panels[h], SCORECARD)
        for w, p in W[h].items():
            if w == "latest quarter":
                continue
            s = []
            for q in sorted(p["qsort"].unique()):
                train, test = d2[d2["qsort"] <= q - 2], dh[dh["qsort"] == q]
                s.append(test[KEYS].assign(pred2=fit_predict(train, test, SCORECARD, PREDICTOR_CAPS, HALF_LIFE)))
            j = p.merge(pd.concat(s), on=KEYS, validate="one_to_one")
            g, lo, hi = auc_gain(j.assign(pred=j["pred2"]), j)
            g2, lo2, hi2 = auc_gain(j.assign(pred=j["pred2"]), j.assign(pred=j["mark"]))
            rows.append({"horizon": h, "window": w, "n": len(j), "events": int(j["y"].sum()),
                         "refit_for_h": A.roc_auc_score(j["y"], j["pred"]),
                         "two_quarter_card": A.roc_auc_score(j["y"], j["pred2"]),
                         "mark_alone_refit_for_h": A.roc_auc_score(j["y"], j["mark"]),
                         "two_q_minus_refit": g, "lo": lo, "hi": hi,
                         "two_q_minus_mark": g2, "lo_mark": lo2, "hi_mark": hi2,
                         "two_q_realized_to_predicted": j["y"].sum() / j["pred2"].sum()})
    cross = pd.DataFrame(rows)
    cross.to_csv(OUT / "two_quarter_card_on_longer_outcomes.csv", index=False)
    log("the 2-quarter scorecard on the longer outcomes\n" + cross.round(3).to_string(index=False))

    # ---- the frozen sign rule, applied to each window's rolling quarters up to 2025Q2 (a check only)
    rows = []
    for h in HS:
        dev = rolls[h][rolls[h]["qsort"] <= q_sort("2025Q2")]
        base = dev[dev["spec"] == "baseline"]
        for k in list(CANDIDATES) + ["scorecard"]:
            spec = "scorecard" if k == "scorecard" else f"baseline + {SIGN_NAMES[k]}"
            p = dev[dev["spec"] == spec]
            g, lo, hi = auc_gain(p, base)
            rows.append({"horizon": h, "spec": spec, "quarters": f"{p['cal_q'].min()}-{p['cal_q'].max()}",
                         "events": int(p["y"].sum()), "roc_auc": A.roc_auc_score(p["y"], p["pred"]),
                         "baseline_auc": A.roc_auc_score(base["y"], base["pred"]),
                         "gain": g, "gain_lo": lo, "gain_hi": hi, "kept": (g >= MIN_GAIN) if k != "scorecard" else None})
        log(f"sign rule h={h} done")
    sr = pd.DataFrame(rows)
    sr.to_csv(OUT / "sign_rule_by_horizon.csv", index=False)
    log("the sign rule at each window (development quarters up to 2025Q2)\n" + sr.round(4).to_string(index=False))
    log(f"Done: {OUT}")


def main(cached: bool = False) -> None:
    for h in LONGER:
        if cached and (DATA / f"panel_h{h}.csv").exists() and (DATA / f"rolling_h{h}.csv").exists():
            log(f"h={h}: reusing {DATA}")
            continue
        subprocess.run([sys.executable, __file__, "--build", str(h)], check=True)
    evaluate()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cached", action="store_true", help="reuse the saved panels and rolling scores")
    ap.add_argument("--build", type=int, choices=LONGER, help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.build:
        build(a.build)
    else:
        main(a.cached)
