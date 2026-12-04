# Cornell x Marathon Capstone: Early Warning Signals in Private Credit

This repo builds a loan-level dataset of what BDCs (business development companies) hold, read
from the schedules of investments in their SEC 10-K and 10-Q filings, 2023Q1 to 2026Q2. It uses
the dataset for two things:

- **The midterm deck** (*Examining Early Warning Signals in Private Credit*, 5 Nov 2026): BDC
  growth, a BDC loan index against the CDLI, borrower warning signs (crowding, disagreement on
  value, PIK), each BDC's exposure to flagged borrowers, case studies and data-center lending.
- **The early-warning scorecard** (after the midterm): ranks borrowers by the chance of a credit
  event within the next two quarters (a BDC puts the borrower's debt on non-accrual), from four
  signs (a low mark, a fall this quarter and over the past year, a switch to paying interest in
  kind in the three quarters before). A markdown is only ever an input, never the outcome, and a
  lender's concession (a switch to paying interest in kind, a debt-for-equity swap, a write-down)
  is counted beside the outcome, not in it. Start with [docs/14](docs/14_early_warning_model.md).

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
python scripts/run_risk_monitor.py                          # warning signs and BDC exposure, about 3 minutes
python scripts/run_distress_event_study.py                  # case studies, about 3 minutes
python src/2_index_construction/index_construction.py       # loan index vs CDLI
python scripts/run_company_list.py --check                  # ranked list with each company once (docs/14), 10-20 minutes; needs the
                                                            # model, risk monitor and index runs (without --check: 3 minutes, needs none)
python src/1_data_processing/bdc_growth.py                  # BDC growth
python src/1_data_processing/dataset_overview.py            # dataset summary
python scripts/run_presentation_charts.py                   # the final presentation's charts, about 15 seconds; needs
                                                            # every run above except the dataset summary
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
├── outputs/                       the tables and charts behind the deck and the model
├── data/, cache/                  datasets and SEC downloads (not committed)
└── requirements.txt               exact pins: outputs reproduce byte for byte
```

`src/1_data_processing/paths.py` holds every path. Scripts add that folder to `sys.path` and call
`paths.add_code_dirs_to_path()` to import from the other `src/` folders.

## Where each result comes from

| Midterm slides | Script | Output in `outputs/` |
|---|---|---|
| 3-4 BDC growth | `src/1_data_processing/bdc_growth.py` | `eda_plots/private_credit_growth.png`, `bdc_growth.png` |
| 6 Filings collected and kept | `src/1_data_processing/plot_data_coverage.py` | `index_construction_plots/filings_by_type.png`, `parsing_coverage.png`, `par_retention.csv` |
| 7 Dataset summary | `src/1_data_processing/dataset_overview.py` | `eda_plots/dataset_overview.png` |
| 8 Index vs CDLI | `src/2_index_construction/index_construction.py` | `index_construction_plots/index_vs_cdli_panels.png`, `index_vs_cdli_stats.csv`, `index_vs_cdli_returns.csv` |
| 9-10, 13, 24 Case studies | `scripts/run_distress_event_study.py` | `risk_monitor/distress/case_studies/` |
| 11-15 Warning signs, BDC exposure | `scripts/run_risk_monitor.py` | `risk_monitor/signals/` |
| Early-warning model | `scripts/run_model.py` | `model/` |
| Final presentation: ranked list with each company once, and the check on duplicate names | `scripts/run_company_list.py --check` | `model/scorecard_2026Q2_companies.csv`, `duplicate_check.csv` |

Not produced by code: slide 2 (the Federal Reserve's chart), slide 7's "~96% private" (a separate
LLM check) and slide 24's news sources. On slide 6, "2,021 read" is the parsed-filings total
that `plot_data_coverage.py` prints.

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
| Next step: the blind test, scored now with today's coefficients | `scripts/run_model.py` | `model/blind_test_2026Q1_scores.csv` |

The two poster charts are drawn at the size they are placed on the poster, in Arial, the poster's
typeface, so they are inserted at 100%: the Medallia chart with every label at 7.5 pt, the decile
chart (463 x 174 px on the 1920 px slide) with labels of 13 to 14 px, like the poster's chart notes.
On a computer without Arial, matplotlib's DejaVu Sans stands in and those two PNGs differ from the
committed ones.

`scripts/run_presentation_charts.py` draws every chart in the final presentation (51 slides; most
topics take two or three slides that highlight one part at a time):

| Final presentation slides | Chart in `outputs/final_presentation/` | Drawn from these files in `outputs/` |
|---|---|---|
| 3-5 Case study: Medallia | `medallia.png` | `risk_monitor/distress/case_studies/medallia_quarterly.csv`, `model/case_study_ranks.csv` |
| 6-8 Headline result: the riskiest tenth | `riskiest_tenth.png` | `model/oos_deciles.csv` |
| 12 Data: our index vs the CDLI | `index_vs_cdli.png` | `index_construction_plots/index_vs_cdli_returns.csv` |
| 13-15 Signal 1: lender valuations | `event_profile.png` | `model/event_profile.csv` |
| 16-18 Case study: Athletico | `athletico.png` | `risk_monitor/distress/case_studies/athletico_management_quarterly.csv`, `model/case_study_ranks.csv` |
| 19-21 Signal 2: PIK switches at the same mark | `pik_by_mark.png` | `model/pik_switch_hypotheses.csv` (no switch, marked 90 or above = no switch less no switch below 90) |
| 26-28 Out-of-sample test: design | `test_design.png` | `model/`: `event_counts.csv`, `filing_lags.csv` |
| 29-30 Ranking accuracy: AUC | `auc.png` | `model/oos_performance.csv` |
| 31-32 Finding the events: PR-AUC | `pr_auc.png` | `model/oos_performance.csv` |
| 36-38 Out-of-sample test: seven quarters | `gain_by_quarter.png` | `model/rolling_by_quarter.csv` |
| 39-41 Limitation: First Brands | `first_brands.png` | `risk_monitor/distress/case_studies/first_brands_group_quarterly.csv`, `model/case_study_ranks.csv` |
| 45-46 2026Q2 watch list by sector | `sectors.png` | `model/scorecard_2026Q2_companies.csv` |
| 47-48 Case study: Premier Imaging | `premier_imaging.png` | `risk_monitor/distress/case_studies/premier_imaging_quarterly.csv`, `model/case_study_ranks.csv` |

Slides without a chart: slides 9-11's loan row is Blackstone Private Credit Fund's Medallia loan in
its Q1 2025 10-Q (`data/final_dataset/`); slide 12's counts follow the midterm (slides 6-7 above)
and its 0.95 correlation is in `index_construction_plots/index_vs_cdli_stats.csv`. Slides 24-25's
logistic regression example is Medallia's Q1 2025 row in `model/case_study_ranks.csv`, and its
11-point comparison comes from `model/coefficients.csv`. Slides 33-35's Computer Data Source
quarters and ranks, and slide 41's count of missed non-accruals, come from `model/oos_predictions.csv`,
`model/model_panel.csv` and `data/final_dataset/FINAL_DATASET.csv`. Slide 42's case-study ranks come
from `model/case_study_ranks.csv`, and slides 43-44's top ten and 49-51's figures from
`model/scorecard_2026Q2_companies.csv`.

The script also still draws the charts of the presentation's longer earlier version, which no slide
uses now: `term_changes.png`, `odds_ratios.png`, `fair_value.png`, `signs_now.png`, `signs_past.png`,
`sign_selection.png`, `watch_list.png`, `deciles.png`, `correlations.png` and the three
`midterm_*.png`.

These charts are also drawn in Arial at their size on the slide (1920 x 1080 px), at twice that
resolution, so each image is placed at half its width and height in pixels.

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

The LLM step (`get_seniority_debttype.py`) needs
`ANTHROPIC_API_KEY`, but its answers are cached, so nothing above needs a key. Never commit a
key; `claude_api_key.txt` is git-ignored.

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
3. [Seniority and sector](docs/3_seniority_sector.md)
4. [Index construction](docs/4_index_construction.md)
6. [Building FINAL_DATASET.csv](docs/6_final_dataset.md)
7. [Crowding](docs/7_concentration_crowding.md)
11. [Tranche matching and manager families](docs/11_tranche_matching.md)
12. [Risk monitor](docs/12_risk_monitor.md): warning signs and BDC exposure
13. [Borrower panel and case studies](docs/13_distress_event_study.md)
14. [Early-warning model](docs/14_early_warning_model.md)

(Numbers 5, 8, 9 and 10 were retired.)

## History

The repo keeps only current work. Earlier analyses, outputs and fuller versions of these docs
(sector sub-indices, HHI concentration, the stress events built on `val_ret`, reproducibility logs)
are in `ORIE 5220/miscellaneous/`, and its `MOVES.txt` lists where each file came from. The main
steps:

- 2026-10-24: old and duplicate files moved to `../just in case/`.
- 2026-11-08: everything outside the midterm deck moved out.
- 2026-11-12: `val_ret` and the stress events removed; the early-warning model added.
- 2026-11-13 to 11-16: the model rebuilt to the sponsor's rules: one outcome (a credit event
  within two quarters: non-accrual or a lender's concession), one small logistic scorecard tested
  out of sample, the other term changes and the exits counted beside the outcome. Earlier
  versions (other outcomes, ridge, lasso, trees, a neural network) are in the git history; the
  version with non-accrual alone as the outcome is in
  `ORIE 5220/miscellaneous/model_before_credit_event_outcome_2026-11-16/`.
- 2026-11-23: a PIK switch in the past year added as a fifth sign (after the test had been seen);
  pairwise interactions and recency weighting tested and left out; two filing artifacts removed
  from the model's PIK switch (`pik_metrics.pik_switch_clean`; the risk monitor keeps
  `is_distress_amendment`); the scorecard is benchmarked against the mark alone. Files not
  covered by the poster or the sponsor's agenda moved out: the data-center study (`src/6_data_center/`,
  docs/10) and two superseded model scripts (`run_simple_models.py`, `run_calibration_eval.py`).
- 2026-12-03: the outcome back to non-accrual alone (a lender's concession is counted beside it,
  and the wider outcome is a robustness row); the sign rule and caps applied unchanged to the same
  five candidates kept four signs (the PIK switch this quarter dropped). Every output, the
  presentation charts and the look-ahead check rerun. The poster's results chart is now the score
  deciles (`poster_deciles.png`, from `scripts/run_presentation_charts.py`) in place of the capture
  curve.
