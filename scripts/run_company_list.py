#!/usr/bin/env python3
"""The latest ranked list with each company once, and a check that duplicate names do not drive the
results. Lenders name one company in different ways (a brand, its legal name, a holding company),
so FINAL_DATASET holds some companies under several borrower names. Their loans are split: the
company can be ranked more than once, and a name can look like it is still accruing while another
lender, under another name, has the company on non-accrual. src/9_prediction/borrower_aliases.csv
lists the names that are one company (docs/14, "Duplicate names").

Merges those names, rebuilds the borrower-quarter panel in memory as run_model.py does, and ranks
the companies of the latest quarter with the scorecard's signs, refitted on the merged data. Writes
outputs/model/scorecard_2026Q2_companies.csv. run_model.py, its test and the saved blind-test
scores do not use the merged names.

--check also reruns the fit, the sign rule, the out-of-sample test, the index and the midterm's
warning signs on the merged data, beside the saved results (run run_model.py, run_risk_monitor.py
and index_construction.py first), and writes outputs/model/duplicate_check.csv. It shows how far
the duplicates move the results. It is not a second test: the names were matched using every
quarter, including the test's. About 3 minutes, or 10 to 20 with --check."""
from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "1_data_processing"))
from paths import FINAL_DIR, INDEX_PLOTS_DIR, MODEL_DATA_DIR, MODEL_DIR, REFERENCE_DIR, RISK_MONITOR_DIR, \
    add_code_dirs_to_path  # noqa: E402
add_code_dirs_to_path()

import analysis as A  # noqa: E402
import index_construction as I  # noqa: E402
import signal_tails as S  # noqa: E402
from common import company_names, load_aliases, q_sort  # noqa: E402
from config import HORIZON, SCORE_Q, TEST_QS, TRAIN_END  # noqa: E402
from distress_event_study import borrower_quarter_panel  # noqa: E402
from frames import model_frame  # noqa: E402
from models.logit import coefficient_table, table_probabilities  # noqa: E402
from monitor_panel import build_monitor_panel, merge_names  # noqa: E402
from panel import build_model_panel, event_counts, unlabelled_exits  # noqa: E402
from run_model import CONTEXT  # noqa: E402
from specs import BASELINE, CANDIDATES, SCORECARD, SIGN_NAMES  # noqa: E402
from tranches import PAR_RAW  # noqa: E402

warnings.filterwarnings("ignore")

FINAL_CSV = FINAL_DIR / "FINAL_DATASET.csv"


def names_held(quarter: str) -> list[str]:
    """Every borrower name with debt (par > 0) in the quarter, before any merge."""
    par = pl.col(PAR_RAW).cast(pl.Float64, strict=False)
    return (pl.scan_csv(FINAL_CSV, infer_schema_length=0).filter((pl.col("cal_q") == quarter) & (par > 0))
            .select("borrower_canonical").drop_nulls().unique().collect()["borrower_canonical"].to_list())


def fit(t: pd.DataFrame) -> list[tuple]:
    """The scorecard's odds ratios (per the step in coefficients.csv), as (measure, value, low,
    high). t: the scorecard's rows of models.logit.coefficient_table."""
    return [(f"fit: odds ratio, {r.term} (per {r.per:g})", r.odds_ratio, r.or_ci_low, r.or_ci_high)
            for r in t[t["term"] != "const"].itertuples()]


def refit_effect(m: pd.DataFrame, card: pd.DataFrame, saved_fit: pd.DataFrame) -> list[tuple]:
    """Is the list different because of the merge or because of the refit? Scores the merged
    companies with the saved coefficients too, and counts how much of the list (card) stays the
    same, as (measure, value, low, high). saved_fit: the scorecard's rows of coefficients.csv."""
    d = model_frame(m, SCORECARD, labelled=False)
    d = d[d["qsort"] == q_sort(SCORE_Q)]
    d = d.assign(p=table_probabilities(d, SCORECARD, saved_fit)).sort_values(["p", "price"], ascending=[False, True])
    out = []
    for what, n in (("top 10", 10), ("riskiest tenth", int((card["decile"] == 10).sum()))):
        both = len(set(d["borrower"].head(n)) & set(card["borrower"].head(n)))
        out.append((f"list: share of its {what} also there with the published coefficients", both / n, np.nan, np.nan))
    return out


def measures(sel: pd.DataFrame, perf: pd.DataFrame, bench: pd.DataFrame, kinds: pd.DataFrame) -> list[tuple]:
    """The results the check compares, as (measure, value, low, high), from run_model.py's tables
    (kinds: analysis.auc_by_event)."""
    s, p = sel.set_index("spec"), perf.set_index("model")
    b = bench[bench["model"] == A.BENCHMARK].set_index("window")
    out = [(f"sign rule: ROC-AUC gain from {name} (kept at +0.005)",
            *s.loc[f"baseline + {name}", ["gain_vs_baseline", "gain_lo", "gain_hi"]]) for name in SIGN_NAMES.values()]
    out += [("test: borrowers", p.loc["scorecard", "n"], np.nan, np.nan),
            ("test: borrowers with a credit event", p.loc["scorecard", "events"], np.nan, np.nan)]
    for k in ["scorecard", A.BENCHMARK]:
        out += [(f"test: ROC-AUC, {k}", *p.loc[k, ["roc_auc", "roc_auc_lo", "roc_auc_hi"]]),
                (f"test: share of events in the riskiest 20%, {k}",
                 *p.loc[k, ["recall_top_20pct", "recall_top_20pct_lo", "recall_top_20pct_hi"]])]
    out += [("test: realized / predicted events", *p.loc["scorecard", ["realized_to_predicted", "ratio_lo", "ratio_hi"]]),
            ("test: gain over the mark alone, share of events in the riskiest 20%",
             *b.loc["test", ["card_gain_20pct", "card_gain_20pct_lo", "card_gain_20pct_hi"]])]
    gain = ["card_auc_gain", "card_auc_gain_lo", "card_auc_gain_hi"]
    out += [(f"{w}: ROC-AUC gain over the mark alone", *b.loc[w, gain]) for w in ["test", "all quarters"]]
    e = kinds.set_index(["window", "events"])
    out += [(f"{w}: ROC-AUC gain over the mark alone, {k}", *e.loc[(w, k), gain])
            for w in ["test", "all quarters"] for k in A.EVENT_KINDS[1:]]
    return out


def sample(borrowers: pd.Series, counts: pd.DataFrame) -> list[tuple]:
    """The data and what the list is fitted on, as (measure, value, low, high). borrowers: the
    panel's names; counts: panel.event_counts."""
    t = counts.set_index("cal_q").loc["all"]
    return [("data: borrowers with funded debt, all quarters", borrowers.nunique(), np.nan, np.nan),
            ("fit: borrower-quarters with a known outcome", t["labelled"], np.nan, np.nan),
            ("fit: borrower-quarters with a credit event", t["events"], np.nan, np.nan),
            ("exits with no event (no label)", t["exited"], np.nan, np.nan)]


def exit_shares(x: pd.DataFrame) -> list[tuple]:
    """How the exits with no event are classified (first cutoffs), as (measure, value, low, high).
    x: panel.unlabelled_exits."""
    s = x.set_index("exit_class")["share_primary"]
    return [(f"exits with no event: share {k}", s[k], np.nan, np.nan) for k in ("repaid", "impaired", "unresolved")]


def crowding(dist: pd.DataFrame) -> list[tuple]:
    """Borrowers with two or more lender families (share of BDC-held debt and of borrowers) and with
    six or more (share of debt), in the first and the last quarter, as (measure, value, low, high).
    dist: signal_tails.crowding_distribution."""
    bucket, out = dist["bucket"].astype(str), []
    for what, keep, col in (("debt in borrowers with 2+", bucket != "1", "share_par"),
                            ("borrowers with 2+", bucket != "1", "share_borrowers"),
                            ("debt in borrowers with 6+", bucket == "6+", "share_par")):
        s = dist[keep].groupby("cal_q")[col].sum()
        out += [(f"crowding: share of {what} lender families, {q}", s[q], np.nan, np.nan)
                for q in (s.index.min(), s.index.max())]
    return out


def warning_signs(disp: pd.DataFrame, tail: pd.DataFrame, exposure: pd.DataFrame) -> list[tuple]:
    """Disagreement, PIK and BDC exposure in the quarters the report compares, as (measure, value,
    low, high), from signal_tails.disagreement_percentiles, warning_tail and exposure_by_quarter."""
    gap, e = disp.set_index("cal_q")["p90_dollars"], exposure.set_index("cal_q")
    pik = tail[tail["sign"] == "pik_half"].set_index("cal_q")["share"]
    out = [(f"disagreement: 90th-percentile gap by debt, {q}", gap[q]) for q in ("2025Q4", "2026Q2")]
    out += [(f"PIK: share of borrowers paying over half in kind, {q}", pik[q]) for q in ("2023Q1", "2026Q2")]
    out += [(f"exposure: {what}, {q}", e[col][q]) for what, col, qs in
            (("a BDC's median share in flagged borrowers", "median_exposure", ("2026Q2",)),
             ("share of BDCs above 20% in flagged borrowers", "share_over_line", ("2024Q4", "2025Q4", "2026Q2")),
             ("share of BDCs above 5% in one flagged borrower", "share_single_name_over", ("2024Q1", "2026Q2")))
            for q in qs]
    return [(k, v, np.nan, np.nan) for k, v in out]


def index_stats(aliases: dict[str, str]) -> pd.DataFrame:
    """index_vs_cdli_stats.csv (all loans against the CDLI, senior loans against the CDLI-S), built
    as index_construction.py builds it, with the names merged."""
    df = I.compute_final_interest_rates(merge_names(I.load_and_prepare_investment_data(str(FINAL_CSV)), aliases))
    flows = I.compute_position_level_flows(df, I.qsort_expr, I.safe_div)
    senior = flows.filter(pl.col("instrument_seniority").is_in(I.SENIOR_LOANS))
    return pd.DataFrame([I.benchmark_stats(I.compute_flow_based_market_index(I.compute_market_weights(f, I.safe_div)),
                                           str(REFERENCE_DIR / bench), "", "")
                         for f, bench in ((flows, "cdli.csv"), (senior, "cdli-s.csv"))])


def index_rows(t: pd.DataFrame) -> list[tuple]:
    """The index's fit with its benchmarks, as (measure, value, low, high). t: index_stats."""
    return [(f"index: {what}, {loans}", t[col].iloc[i], np.nan, np.nan)
            for i, loans in enumerate(("all loans and the CDLI", "senior loans and the CDLI-S"))
            for what, col in (("correlation", "correlation"), ("tracking error a year", "tracking_error_ann"))]


def check(m: pd.DataFrame, card: pd.DataFrame, signs: dict, index: pd.DataFrame, aliases: dict[str, str]) -> pd.DataFrame:
    """The saved results (names) beside the same results with the names merged (companies): the
    list, the sample, the fitted scorecard, the exits, the sign rule, the test, crowding and the
    other warning signs, and the index. m: the merged panel; card, signs and index: its list, its
    warning-sign tables (main) and its index_stats."""
    train_end, score_q = q_sort(TRAIN_END), q_sort(SCORE_Q)
    roll = A.rolling(m, score_q - HORIZON)
    sel = A.sign_selection(roll, train_end)
    perf, _, preds = A.oos_test(m, train_end, [q_sort(q) for q in TEST_QS])
    win = A.oos_windows(m, roll, train_end, preds)
    d = model_frame(m, SCORECARD)
    coef = coefficient_table(d[d["qsort"] <= score_q - HORIZON], SCORECARD, {})
    spec = sel.set_index("spec")
    kept = [k for k in CANDIDATES if spec.loc[f"baseline + {SIGN_NAMES[k]}", "kept"]]
    same_signs = set(BASELINE + sum((CANDIDATES[k] for k in kept), [])) == set(SCORECARD)
    print(f"The sign rule keeps {'the same signs' if same_signs else 'DIFFERENT signs: ' + ', '.join(kept)}.")

    names = pd.read_csv(MODEL_DIR / f"scorecard_{SCORE_Q}.csv")["borrower"]
    company = names.map(lambda n: aliases.get(n, n))
    now = m[m["qsort"] == score_q].set_index("borrower")["na_status"]
    nan = (np.nan, np.nan)
    saved = [("list: rows", len(names), *nan),
             ("list: names that repeat a company already on it", len(names) - company.nunique(), *nan),
             ("list: names whose company is already on non-accrual", int((company.map(now) == 1).sum()), *nan)]
    merged = [("list: rows", len(card), *nan), (saved[1][0], 0, *nan), (saved[2][0], 0, *nan)]
    saved += sample(pd.read_csv(MODEL_DATA_DIR / "model_panel.csv", usecols=["borrower"], keep_default_na=False)["borrower"],
                    pd.read_csv(MODEL_DIR / "event_counts.csv"))
    merged += sample(m["borrower"], event_counts(m[m["qsort"] <= score_q]))
    c = pd.read_csv(MODEL_DIR / "coefficients.csv")
    c = c[c["spec"] == "scorecard"]
    same = refit_effect(m, card, c)
    saved += [(k, *nan, np.nan) for k, *_ in same] + fit(c)
    merged += same + fit(coef)
    saved += exit_shares(pd.read_csv(MODEL_DIR / "exits_unlabelled.csv"))
    merged += exit_shares(unlabelled_exits(m[m["qsort"] <= score_q]))
    saved += measures(*[pd.read_csv(MODEL_DIR / f"{f}.csv")
                        for f in ("sign_selection", "oos_performance", "oos_benchmarks", "oos_auc_by_event")])
    merged += measures(sel, perf, A.benchmark_comparison(win), A.auc_by_event(win))
    old = {k: pd.read_csv(RISK_MONITOR_DIR / "signals" / f"{f}.csv") for k, f in
           (("crowd", "crowding_distribution"), ("disp", "disagreement_percentiles"), ("tail", "warning_tail_summary"),
            ("exposure", "bdc_exposure_by_quarter"))}
    for out, t in ((saved, old), (merged, signs)):
        out += crowding(t["crowd"]) + warning_signs(t["disp"], t["tail"], t["exposure"])
    saved += index_rows(pd.read_csv(INDEX_PLOTS_DIR / "index_vs_cdli_stats.csv"))
    merged += index_rows(index)
    cols = ["measure", "{}", "{}_lo", "{}_hi"]
    a, b = [pd.DataFrame(r, columns=[c.format(k) for c in cols]) for r, k in ((saved, "names"), (merged, "companies"))]
    return a.merge(b, on="measure", validate="one_to_one")


def main(run_check: bool = False):
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.max_colwidth", 80)
    aliases = load_aliases()
    print(f"Merging {len(aliases):,} extra names into {len(set(aliases.values())):,} companies and rebuilding the panel ...")
    tr, rows = build_monitor_panel(FINAL_CSV, aliases)
    m, _ = build_model_panel(tr, rows)
    card = A.scorecard(m, q_sort(SCORE_Q), CONTEXT)
    card = card.merge(company_names(names_held(SCORE_Q), aliases), left_on="borrower", right_index=True, how="left",
                      validate="one_to_one")
    out = MODEL_DIR / f"scorecard_{SCORE_Q}_companies.csv"
    card.to_csv(out, index=False)
    print(f"{len(card):,} companies ranked, {(card['names'] > 1).sum():,} of them under several names -> {out.name}")
    print(card.head(15)[["rank", "borrower", "probability", "price", "fv_debt", "names", "also_named"]].round(3).to_string(index=False))
    if run_check:
        print("Warning signs, index, fit, sign rule and test on the merged data ...")
        b = borrower_quarter_panel(tr, rows)
        flags, _ = S.warning_flags(b)
        signs = {"crowd": S.crowding_distribution(b), "disp": S.disagreement_percentiles(b), "tail": S.warning_tail(flags),
                 "exposure": S.exposure_by_quarter(S.bdc_exposure(rows, flags))}
        del tr, rows, b
        t = check(m, card, signs, index_stats(aliases), aliases)
        t.to_csv(MODEL_DIR / "duplicate_check.csv", index=False)
        print(t.round(4).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="also compare the results with and without the merge (10 to 20 minutes in all)")
    main(ap.parse_args().check)
