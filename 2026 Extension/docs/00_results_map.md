# Where Each Result Comes From

Every figure, table and number in the three final deliverables (in `deliverables/`), with the file
that holds it and the script that writes it. Paths are in `outputs/` unless they start with
`data/`; scripts are run from the project folder (see the README). The report and the slides give
no file paths.

## The final report (`deliverables/1_Final_Report.pdf`), by section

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
| 8 Case Studies | `final_presentation/medallia.png`, `athletico.png`, `first_brands.png`, `premier_imaging.png`; `risk_monitor/distress/case_studies/medallia_marks.png`, `first_brands_group_marks.png`, `premier_imaging_marks.png` | `model/case_study_ranks.csv`, `oos_list_disagreement.csv`; `risk_monitor/distress/case_studies/`; Computer Data Source: `data/model/oos_predictions.csv`, `model_panel.csv` | `scripts/run_distress_event_study.py`, `run_model.py`, `run_presentation_charts.py` |
| 9 Implications and Limitations | | `model/scorecard_2026Q2_companies.csv`, `rolling_by_quarter.csv` | |
| Appendix A | `model/event_rate_by_predictor.png` | `model/sample_waterfall.csv`, `event_counts.csv`, `predictor_correlations.csv`, `rolling_by_quarter.csv`, `oos_deciles.csv`, `oos_auc_by_event.csv`, `restructuring_events.csv`, `exits_unlabelled.csv`, `oos_ranks_by_outcome.csv`, `robustness_summary.csv`, `caps_comparison.csv`, `duplicate_check.csv`; the four-quarter timing table: `model/horizons/auc_by_event_timing.csv` | `scripts/run_model.py`, `run_company_list.py --check`, `run_horizons.py` |
| Appendix B | `risk_monitor/distress/case_studies/webpt_marks.png`, `bvi_medical_marks.png`, `logrhythm_marks.png` | each case's `_lenders.csv` there | `scripts/run_distress_event_study.py` |

The figures under `final_presentation/` are the presentation's charts, used in the report as well.
Not from the filings: the private-credit totals of the Alternative Credit Council and the Federal
Reserve, typed into `bdc_growth.py` with their sources, and the case studies' news (Medallia's
announcements, First Brands' bankruptcy).

## The poster (`deliverables/3_Poster.pdf`)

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

## The final presentation (`deliverables/2_Final_Presentation.pdf`)

`scripts/run_presentation_charts.py` draws every chart in the final presentation (18 slides shown as
40 steps, where most topics take two or three steps that highlight one part at a time, then a
thank-you page and a five-slide appendix: 47 pages in the PDF):

| Pages (one per step) | Chart in `outputs/final_presentation/` | Drawn from these files in `outputs/` |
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
`eda_plots/dataset_overview.csv`. Slides 20-21's logistic regression example is Medallia's Q1 2025
row in `model/case_study_ranks.csv`, and its 11-point comparison comes from `model/coefficients.csv`.
Slides 25-27's Computer Data Source quarters and ranks, and slide 33's count of missed
non-accruals, come from `data/model/oos_predictions.csv`, `data/model/model_panel.csv` and
`data/final_dataset/FINAL_DATASET.csv`. Slide 34's top ten (with this quarter's fall) and slides
38-40's figures come from `model/scorecard_2026Q2_companies.csv`. In the appendix, page 43's 0.95
correlation with the CDLI is in `index_construction_plots/index_vs_cdli_stats.csv` and its counts
in `eda_plots/dataset_overview.csv`; page 45's table is `model/coefficients.csv`; page 46's
correlations and VIFs are `model/predictor_correlations.csv`; page 47's seven ranks are in
`model/case_study_ranks.csv`.

The poster's and the presentation's charts are drawn in Arial at the size they are placed (the
slides' at twice that resolution), so they are inserted at 100%; the scripts' docstrings give the
sizes. On a computer without Arial, matplotlib's DejaVu Sans stands in and the PNGs differ from the
committed ones.
