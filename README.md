# Cornell x Marathon Capstone: Early Warning Signals in Private Credit

This repo builds a loan-level dataset of what BDCs (business development companies) hold, read
from the schedules of investments in their SEC 10-K and 10-Q filings, 2023Q1 to 2026Q2, and draws
from it every chart and table in the project's three final deliverables (December 2026): the final
report, the final presentation (with its appendix) and the poster.

- **The background** (the report's sections 1-6): BDC growth, a BDC loan index against the CDLI,
  borrower warning signals (lender valuations, PIK history, crowding, disagreement on value) and
  each BDC's exposure to flagged borrowers.
- **The early-warning model** (the subject of all three): ranks borrowers by the chance of a credit
  event within the next two quarters (a BDC puts the borrower's debt on non-accrual), from four
  signs (a low mark, a fall this quarter and over the past year, a switch to paying interest in
  kind in the three quarters before), tests it out of sample, ranks the Q2 2026 watch list and
  follows eight case studies. A markdown is only ever an input, never the outcome, and a lender's
  concession (a switch to paying interest in kind, a debt-for-equity swap, a write-down) is
  counted beside the outcome, not in it. Start with [docs/14](docs/14_early_warning_model.md).

All analysis reads one file: `data/final_dataset/FINAL_DATASET.csv`.

## Quick start

Use Python 3.11 (the pinned pandas 2.0.2 does not install on 3.12 or later):

```
pip install -r requirements.txt
```

The data is not in the repo; it is shared separately. Put `FINAL_DATASET.csv` (291 MB) in
`data/final_dataset/`, and the small `data/universe/` and `data/reference/` files (in the shared
input files table below) at their paths. `run_model.py` stops without
`data/universe/BDC_filings_2001_present.csv`. Then run from the project root:

```
python scripts/run_model.py                                 # early-warning scorecard (docs/14), about 15 minutes
python scripts/run_horizons.py                              # the scorecard at 3- and 4-quarter windows, about
                                                            # 20 minutes; needs the model run
python scripts/run_risk_monitor.py                          # warning signs and BDC exposure, about 3 minutes
python scripts/run_distress_event_study.py                  # case studies, about 3 minutes
python src/2_index_construction/index_construction.py       # loan index vs CDLI
python scripts/run_company_list.py --check                  # ranked list with each company once (docs/14), 10-20 minutes; needs the
                                                            # model, risk monitor and index runs (without --check: 3 minutes, needs none)
python src/1_data_processing/bdc_growth.py                  # BDC growth
python src/1_data_processing/dataset_overview.py            # dataset summary
python scripts/run_presentation_charts.py                   # the presentation's and the poster's charts (most also in
                                                            # the report), about 10 seconds; needs the model,
                                                            # case-study, ranked-list and index runs
```

`plot_data_coverage.py` (filing coverage) also needs `cache/all_metadata.csv` and
`data/ixbrl/combined/wide_all.csv`. No step needs the network or an API key.

## Layout

```
├── src/                           one folder per stage
│   ├── 1_data_processing/         SEC download, iXBRL parsing, cleaning, labels; paths.py
│   ├── 2_index_construction/      flow-based BDC loan index
│   ├── 3_concentration_crowding/  lender families per borrower (used by 8 and 9)
│   ├── 4_val_dispersion/          disagreement between lenders' marks (used by 8 and 9)
│   ├── 5_pik/                     PIK switches (used by 8 and 9)
│   ├── 8_risk_monitor/            warning signs, BDC exposure, borrower panel, case studies
│   └── 9_prediction/               early-warning model
├── scripts/                       run_*.py entry points
├── tests/                         unit tests
├── docs/                          one write-up per stage
├── outputs/                       every chart and table in the report, presentation and poster
├── data/, cache/                  datasets and SEC downloads (not committed)
└── requirements.txt               exact pins: outputs reproduce byte for byte
```

`src/1_data_processing/paths.py` holds every path. Scripts add that folder to `sys.path` and call
`paths.add_code_dirs_to_path()` to import from the other `src/` folders.

## Where each result comes from

Paths are in `outputs/` unless they start with `data/`. The report and the slides give no file paths.

The final report, by section:

| Section | Figures | Tables and numbers | Script |
|---|---|---|---|
| 1 Introduction | `eda_plots/private_credit_growth.png` | `eda_plots/private_credit_growth.csv`, `bdc_growth.csv` | `src/1_data_processing/bdc_growth.py` |
| 2 Problem Statement | | Blackstone Private Credit Fund's Medallia loan, Q1 2025: `data/final_dataset/FINAL_DATASET.csv` | |
| 3 Data Pipeline | `index_construction_plots/filings_by_type.png`, `parsing_coverage.png` | 2,021 filings parsed: printed by the script; 1,986 filings, 196 BDCs, 502,299 rows: `eda_plots/dataset_overview.csv` | `src/1_data_processing/plot_data_coverage.py`, `dataset_overview.py` |
| 4 Exploratory Data Analysis | `eda_plots/bdc_growth.png`, `dataset_overview.png` | `eda_plots/bdc_growth.csv`, `dataset_overview.csv`, `dataset_overview_sectors.csv` | `src/1_data_processing/bdc_growth.py`, `dataset_overview.py` |
| 5 Index Construction and Results | `index_construction_plots/index_vs_cdli_panels.png` | `index_construction_plots/index_vs_cdli_stats.csv` | `src/2_index_construction/index_construction.py` |
| 6 Warning Signals | `final_presentation/event_profile.png`, `pik_by_mark.png`; `risk_monitor/signals/warning_pik.png`, `warning_crowding.png`, `warning_disagreement.png`, `bdc_exposure.png` | `model/event_profile.csv`, `pik_switch_hypotheses.csv`, `restructuring_events.csv`, `restructuring_vs_nonaccrual.csv`; the CSVs in `risk_monitor/signals/` | `scripts/run_model.py`, `run_risk_monitor.py`, `run_presentation_charts.py` |
| 7.1-7.3 Target, variables, logistic regression | | `model/outcome_breakdown.csv`, `exits_unlabelled.csv`, `sign_selection.csv`, `coefficients.csv` | `scripts/run_model.py` |
| 7.4-7.7 Out-of-sample test, calibration, robustness | `final_presentation/test_design.png`, `riskiest_tenth.png`, `gain_by_quarter.png` | `model/event_counts.csv`, `filing_lags.csv`, `look_ahead_check.csv`, `oos_performance.csv`, `oos_deciles.csv`, `oos_benchmarks.csv`, `oos_capture.csv`, `rolling_by_quarter.csv`, `robustness_summary.csv` | `scripts/run_model.py`, `check_look_ahead.py`, `run_presentation_charts.py` |
| 7.8 Longer horizons | | `model/horizons/benchmarks_by_horizon.csv`, `event_counts_by_horizon.csv`, `two_quarter_card_on_longer_outcomes.csv`, `sign_rule_by_horizon.csv` | `scripts/run_horizons.py` |
| 7.9 Q2 2026 watch list | `final_presentation/sectors.png` | `model/scorecard_2026Q2_companies.csv` | `scripts/run_company_list.py`, `run_presentation_charts.py` |
| 8 Case Studies | `final_presentation/medallia.png`, `athletico.png`, `first_brands.png`, `premier_imaging.png` | `model/case_study_ranks.csv`, `oos_list_disagreement.csv`; `risk_monitor/distress/case_studies/`; Computer Data Source: `data/model/oos_predictions.csv`, `model_panel.csv` | `scripts/run_distress_event_study.py`, `run_model.py`, `run_presentation_charts.py` |
| 9 Implications and Limitations | | `model/scorecard_2026Q2_companies.csv`, `rolling_by_quarter.csv` | |
| Appendix A | `model/event_rate_by_predictor.png` | `model/sample_waterfall.csv`, `event_counts.csv`, `predictor_correlations.csv`, `rolling_by_quarter.csv`, `oos_deciles.csv`, `oos_auc_by_event.csv`, `restructuring_events.csv`, `exits_unlabelled.csv`, `oos_ranks_by_outcome.csv`, `robustness_summary.csv`, `caps_comparison.csv`, `duplicate_check.csv`; the four-quarter timing table: `model/horizons/auc_by_event_timing.csv` | `scripts/run_model.py`, `run_company_list.py --check`, `run_horizons.py` |
| Appendix B | `risk_monitor/distress/case_studies/webpt_marks.png`, `bvi_medical_marks.png`, `logrhythm_marks.png` | each case's `_lenders.csv` there | `scripts/run_distress_event_study.py` |

The figures under `final_presentation/` are the presentation's charts, used in the report as well.
Not from the filings: the private-credit totals of the Alternative Credit Council and the Federal
Reserve, typed into `bdc_growth.py` with their sources, and the case studies' news (Medallia's
announcements, First Brands' bankruptcy).

| Poster | Script | Output in `outputs/` |
|---|---|---|
| Data: filings, BDCs, holdings, borrowers | `src/1_data_processing/dataset_overview.py` | `eda_plots/dataset_overview.csv` |
| BDC fair value, $241B (2023Q1) to $528B (2026Q2) | `src/1_data_processing/bdc_growth.py` | `eda_plots/bdc_growth.csv` |
| Model sample, events, exits, the PIK callout | `scripts/run_model.py` | `model/sample_waterfall.csv`, `outcome_breakdown.csv`, `exits_unlabelled.csv`, `restructuring_vs_nonaccrual.csv` |
| The four signs and the AUC gains that kept or dropped them | `scripts/run_model.py` | `model/sign_selection.csv` |
| Medallia chart | `scripts/run_distress_event_study.py` | `risk_monitor/distress/case_studies/medallia_marks_poster.png` |
| Medallia's rank each quarter | `scripts/run_model.py` | `model/case_study_ranks.csv` |
| Score decile chart | `scripts/run_presentation_charts.py` | `final_presentation/poster_deciles.png`, drawn from `model/oos_deciles.csv` |
| Results table | `scripts/run_model.py` | `model/oos_benchmarks.csv`, `oos_capture.csv`, `oos_auc_by_event.csv`, `rolling_by_quarter.csv` |

`scripts/run_presentation_charts.py` draws every chart in the final presentation (18 slides shown as 40
steps, where most topics take two or three steps that highlight one part at a time, then a thank-you
page and a five-slide appendix: 47 pages in the PDF):

| Final presentation pages (one per step) | Chart in `outputs/final_presentation/` | Drawn from these files in `outputs/` |
|---|---|---|
| 3-5 Case study: Medallia | `medallia.png` | `risk_monitor/distress/case_studies/medallia_quarterly.csv`, `model/case_study_ranks.csv` |
| 6-8 Headline result: the riskiest tenth | `riskiest_tenth.png` | `model/oos_deciles.csv` |
| 12-14 Signal 1: lender valuations | `event_profile.png` | `model/event_profile.csv` |
| 15-16 Case study: Athletico | `athletico.png` | `risk_monitor/distress/case_studies/athletico_management_quarterly.csv`, `model/case_study_ranks.csv` |
| 17-19 Signal 2: PIK switches at the same mark | `pik_by_mark.png` | `model/pik_switch_hypotheses.csv` (no switch, marked 90 or above = no switch less no switch below 90) |
| 22 Out-of-sample test: design | `test_design.png` | `model/`: `event_counts.csv`, `filing_lags.csv` |
| 23-24 Test results: AUC and PR-AUC, side by side | `auc.png`, `pr_auc.png` | `model/oos_performance.csv` |
| 28-30 Out-of-sample test: seven quarters | `gain_by_quarter.png` | `model/rolling_by_quarter.csv` |
| 31-33 Limitation: First Brands | `first_brands.png` | `risk_monitor/distress/case_studies/first_brands_group_quarterly.csv`, `model/case_study_ranks.csv` |
| 35 2026Q2 watch list by sector | `sectors.png` | `model/scorecard_2026Q2_companies.csv` |
| 36-37 Case study: Premier Imaging | `premier_imaging.png` | `risk_monitor/distress/case_studies/premier_imaging_quarterly.csv`, `model/case_study_ranks.csv` |
| 43 Appendix: our data against the CDLI | `index_vs_cdli.png` | `index_construction_plots/index_vs_cdli_returns.csv` |
| 45 Appendix: logistic regression summary | `odds_ratios.png` | `model/coefficients.csv` |

Slides without a chart: slides 9-11's loan row is Blackstone Private Credit Fund's Medallia loan in
its Q1 2025 10-Q (`data/final_dataset/`), and their 1,986 filings from 196 BDCs are in
`eda_plots/dataset_overview.csv`. Slides 20-21's
logistic regression example is Medallia's Q1 2025 row in `model/case_study_ranks.csv`, and its
11-point comparison comes from `model/coefficients.csv`. Slides 25-27's Computer Data Source
quarters and ranks, and slide 33's count of missed non-accruals, come from `data/model/oos_predictions.csv`,
`data/model/model_panel.csv` and `data/final_dataset/FINAL_DATASET.csv`. Slide 34's top ten (with this quarter's fall) and
slides 38-40's figures come from `model/scorecard_2026Q2_companies.csv`. In the appendix, page 43's
0.95 correlation with the CDLI is in `index_construction_plots/index_vs_cdli_stats.csv` and its
counts in `eda_plots/dataset_overview.csv`; page 45's table is `model/coefficients.csv`; page 46's
correlations and VIFs are `model/predictor_correlations.csv`; page 47's seven ranks are in
`model/case_study_ranks.csv`.

The poster's and the presentation's charts are drawn in Arial at the size they are placed (the
slides' at twice that resolution), so they are inserted at 100%; the scripts' docstrings give the
sizes. On a computer without Arial, matplotlib's DejaVu Sans stands in and the PNGs differ from the
committed ones.

## Rebuilding FINAL_DATASET.csv from the filings

| Step | Command | Writes |
|---|---|---|
| 1. BDC universe | `python scripts/run_bdc_universe.py` | `data/universe/` |
| 2. Download 10-K / 10-Q filings | `python scripts/run_downloader.py` | `cache/` |
| 3. Parse iXBRL | `python scripts/run_ixbrl_parser.py` | `data/ixbrl/combined/wide_all.csv` |
| 4. One row per position | `python scripts/run_preprocessor.py` | `data/parsed/ixbrl_clean.csv` |
| 5. Base rates | `python src/1_data_processing/augment_rates.py` | `data/reference/SOFR_augmented.csv` |
| 6. Clean rates, currencies, values | `python scripts/run_ixbrl_pipeline.py` | `data/cleaned/ixbrl_cleaned_out.csv` |
| 7. Borrower, seniority, sector labels | `python src/1_data_processing/build_final_enriched.py` | `data/enriched/` |
| 8. Validated labels and rate fixes | `python src/1_data_processing/build_final_dataset.py` | `data/final_dataset/FINAL_DATASET.csv` |

Steps 4 and 6-8 take about 11 minutes from the shared files below and reproduce
`FINAL_DATASET.csv` byte for byte. Steps 1-3 and 5 call the SEC and the central banks, whose data
keeps changing. Steps 2-3 take hours, and a rebuild would pick up filings after 2026Q2 that have no
validated labels, so step 8 would stop. `run_downloader.py`, `run_ixbrl_parser.py` and
`run_preprocessor.py` have a small `test` mode (set `mode = "test"` in `main()`). [docs/6](docs/6_final_dataset.md) covers steps 7-8, including how
`bdc_type`, `non_accrual` and HTML maturities are rebuilt.

Shared input files, each at the path shown:

| File | What it is |
|---|---|
| `data/reference/` (9 files) | CDLI / CDLI-S, FX, base rates, `bdc_type.csv`, hand-made `case_studies.csv` |
| `data/universe/`, `cache/all_metadata.csv` | BDC universe and filing metadata |
| `data/ixbrl/combined/wide_all.csv` (1.5 GB) | Parsed filings |
| `data/parsed/nonaccrual/`, `data/parsed/maturity_html/` | Non-accrual footnotes and HTML maturities |
| `data/cleaned/rate_swap_fixes_2026-10-19.csv` | Rate fixes replayed in step 8 |
| `data/enriched/borrower_name_cleaned.csv`, `_seniority_sector_llm_checkpoint.csv` | Borrower lookup and cached LLM sector answers |
| `data/final_dataset/labels_by_identifier.csv` (+ `labels_validated.json`, `AUDIT_SUMMARY.md`) | Validated borrower, seniority and sector labels |

No step above calls an LLM: the earlier sector answers and the validated labels are saved. Only
labeling the identifiers of a quarter after 2026Q2 (`label_new_identifiers.py`, step 7b in
[docs/6](docs/6_final_dataset.md)) calls Claude and needs `ANTHROPIC_API_KEY`. Never commit a key;
`claude_api_key.txt` is git-ignored.

## Tests

```
python tests/test_model.py
python tests/test_tranches.py
python tests/test_pik_metrics.py
python tests/test_position_matching.py
python tests/test_nonaccrual_bdc_type.py
```

## Docs

1. [Pipeline overview](docs/1_pipeline_overview.md): download, parse, preprocess
2. [iXBRL cleaning](docs/2_ixbrl_cleaning.md): rate, currency and value rules
4. [Index construction](docs/4_index_construction.md)
6. [Building FINAL_DATASET.csv](docs/6_final_dataset.md): labels, flags and the LLM steps
7. [Crowding](docs/7_concentration_crowding.md)
11. [Tranche matching and manager families](docs/11_tranche_matching.md)
12. [Risk monitor](docs/12_risk_monitor.md): warning signs and BDC exposure
13. [Borrower panel and case studies](docs/13_distress_event_study.md)
14. [Early-warning model](docs/14_early_warning_model.md)

(Numbers 3, 5, 8, 9 and 10 were retired.)

## Archive

The repo keeps only the code and outputs behind the final deliverables and the dataset they rest
on. Earlier analyses, outputs, charts and fuller versions of these docs are in
`ORIE 5220/miscellaneous/` (files moved out on 2026-10-24 are in `../just in case/`). Each
archive's `MOVES.txt` lists, by date, where every file came from and why it moved. The git
history has every earlier version, including the model's earlier outcomes and estimators;
[docs/14](docs/14_early_warning_model.md) lists the choices made after the test had been seen.
