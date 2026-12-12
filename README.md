# Cornell x Marathon Capstone (2026): Early Warning Signals in Private Credit

A CFEM capstone project with Marathon Asset Management, fall 2026. We built a loan-level dataset of
what BDCs (business development companies) hold, read from the schedules of investments in their
SEC 10-K and 10-Q filings from 2023Q1 to 2026Q2. From it we built an early-warning model that ranks
borrowers by the chance that a lender puts their debt on non-accrual within the next two quarters.
The model uses four signs: a low mark, a fall in the mark this quarter, its fall over the past
year, and a recent switch to paying interest in kind. This folder holds the final deliverables and
the code, documentation and outputs behind every result in them.

## Start here

1. **Read the results** in [`deliverables/`](deliverables/):
   - `1_Final_Report.pdf`: the full write-up (49 pages);
   - `2_Final_Presentation.pdf`: the final presentation, with its appendix (47 pages);
   - `3_Poster.pdf`: the poster.
2. **Find where any figure, table or number comes from** in
   [docs/00_results_map.md](docs/00_results_map.md): the output file and the script behind each one.
3. **Read how it was done** in [`docs/`](docs/), in order (list below). For the model alone, read
   [docs/09](docs/09_early_warning_model.md).
4. **Rerun it** ("Rerun the analysis" below): one command rewrites every chart and table in
   `outputs/`.

## What is in this folder

```
├── deliverables/                  the final report, presentation and poster (PDF)
├── docs/                          00: the results map; 01-09: one write-up per stage, in reading order
├── src/                           the code, one folder per stage
│   ├── 1_data_processing/         SEC download, iXBRL parsing, cleaning and labels -> FINAL_DATASET.csv;
│   │                              also paths.py (every path) and the dataset charts
│   ├── 2_index_construction/      the BDC loan index against the CDLI
│   ├── 3_concentration_crowding/  how many lenders share a borrower (used by 6 and 7)
│   ├── 4_val_dispersion/          disagreement between lenders' marks (used by 6 and 7)
│   ├── 5_pik/                     switches to paying interest in kind (used by 6 and 7)
│   ├── 6_risk_monitor/            warning signs, BDC exposure, the borrower panel, case studies
│   └── 7_prediction/              the early-warning model
├── scripts/                       the commands to run; run_all.py runs every analysis step
├── tests/                         unit tests
├── outputs/                       every chart and table in the deliverables
│   ├── eda_plots/                 the dataset and BDC growth
│   ├── index_construction_plots/  the index against the CDLI, filing coverage
│   ├── risk_monitor/              warning signs (signals/) and case studies (distress/case_studies/)
│   ├── model/                     the model's tables (horizons/: 3- and 4-quarter windows)
│   └── final_presentation/        the presentation's and the poster's charts, also used in the report
└── requirements.txt               exact package versions
```

The data (`data/`, `cache/`) is not in this folder: see step 2 below.

## Rerun the analysis

**1. Install Python 3.11** (the pinned pandas 2.0.2 does not install on 3.12 or later). Then, from
this folder:

```
python -m venv .venv
.venv\Scripts\activate              (on macOS or Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

**2. Add the input data.** It is shared beside this folder, as `CFEM_x_Marathon_Capstone_2026_Data.zip`
(about 300 MB unzipped). Unzip it and put its `data/` and `cache/` folders in this folder, next to
`src/`; each file is then at the path the code expects:

| File | What it is |
|---|---|
| `data/final_dataset/FINAL_DATASET.csv` | The dataset every analysis reads: one row per BDC position per quarter, 2023Q1-2026Q2 (502,299 rows; columns in [docs/03](docs/03_final_dataset.md)) |
| `data/universe/` | The BDC universe and its filings |
| `data/reference/` | The CDLI and CDLI-S benchmarks, FX and base rates, BDC types, the case-study list |
| `cache/all_metadata.csv` | Filing dates, for the filing lags |

**3. Run every step** from this folder:

```
python scripts/run_all.py
```

It takes about 75 minutes, runs the steps below in order and rewrites `outputs/`. With the pinned
packages it reproduces the committed outputs byte for byte (the charts need the Arial font; without
it, matplotlib uses another font and the PNGs differ). No step needs the network or an API key.
Each step can also be run on its own, after the steps it needs. `python scripts/run_all.py --from NAME`
resumes at a step.

| Step | Command | About | Writes |
|---|---|---|---|
| model | `python scripts/run_model.py` | 15 min | `outputs/model/`, and `data/model/` for the steps below |
| horizons | `python scripts/run_horizons.py` (needs model) | 20 min | `outputs/model/horizons/` |
| risk_monitor | `python scripts/run_risk_monitor.py` | 3 min | `outputs/risk_monitor/signals/` |
| case_studies | `python scripts/run_distress_event_study.py` | 3 min | `outputs/risk_monitor/distress/` |
| index | `python src/2_index_construction/index_construction.py` | 2 min | `outputs/index_construction_plots/` |
| company_list | `python scripts/run_company_list.py --check` (needs model, risk_monitor, index) | 10-20 min | `outputs/model/scorecard_2026Q2_companies.csv`, `duplicate_check.csv` |
| bdc_growth | `python src/1_data_processing/bdc_growth.py` | 1 min | `outputs/eda_plots/` |
| dataset_overview | `python src/1_data_processing/dataset_overview.py` | 1 min | `outputs/eda_plots/` |
| data_coverage | `python src/1_data_processing/plot_data_coverage.py` | 1 min | `outputs/index_construction_plots/` (needs the parsed filings, in the pipeline data below; without them run_all.py skips it) |
| presentation_charts | `python scripts/run_presentation_charts.py` (needs model, case_studies, company_list, index) | 1 min | `outputs/final_presentation/` |
| look_ahead | `python scripts/check_look_ahead.py` (needs model) | 8 min | `outputs/model/look_ahead_check.csv` |

**Tests** (about 2 minutes; they use small made-up examples, not the data):

```
python tests/test_model.py
python tests/test_tranches.py
python tests/test_pik_metrics.py
python tests/test_position_matching.py
python tests/test_nonaccrual_bdc_type.py
```

## Rebuilding FINAL_DATASET.csv from the SEC filings

Not needed to rerun the analysis. [docs/01](docs/01_data_pipeline.md) to
[docs/03](docs/03_final_dataset.md) describe each step.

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

Steps 1-3 and 5 call the SEC and the central banks, whose data keeps changing. Steps 2-3 take
hours, and a rebuild would pick up filings after 2026Q2 that have no validated labels, so step 8
would stop. `run_downloader.py`, `run_ixbrl_parser.py` and `run_preprocessor.py` have a small
`test` mode (set `mode = "test"` in `main()`). Steps 4 and 6-8 take about 11 minutes and reproduce
`FINAL_DATASET.csv` byte for byte from the files of step 2 above plus these intermediate files,
shared as `CFEM_x_Marathon_Capstone_2026_Pipeline_Data.zip` (about 2 GB unzipped; put its `data/`
folder in this folder as in step 2):

| File | What it is |
|---|---|
| `data/ixbrl/combined/wide_all.csv` (1.5 GB) | Parsed filings |
| `data/parsed/nonaccrual/`, `data/parsed/maturity_html/` | Non-accrual footnotes and HTML maturities |
| `data/cleaned/rate_swap_fixes_2026-10-19.csv` | Rate fixes replayed in step 8 |
| `data/enriched/borrower_name_cleaned.csv`, `_seniority_sector_llm_checkpoint.csv` | Borrower lookup and cached LLM sector answers |
| `data/final_dataset/labels_by_identifier.csv` (+ `labels_validated.json`, `AUDIT_SUMMARY.md`) | Validated borrower, seniority and sector labels |
| `data/final_dataset/_new_label_answers.jsonl` | Cached answers of step 7b (a new quarter's labels) |

With the parsed filings in place, `plot_data_coverage.py` (the filing-coverage charts) runs too.
The raw SEC downloads (`cache/`, 5 GB) are not shared: step 2 downloads them again.

No step calls an LLM: the earlier sector answers and the validated labels are saved. Only labeling
the identifiers of a quarter after 2026Q2 (`label_new_identifiers.py`, step 7b in
[docs/03](docs/03_final_dataset.md)) calls Claude and needs `ANTHROPIC_API_KEY`. Never commit a
key; `claude_api_key.txt` is git-ignored.

## Docs

0. [Where each result comes from](docs/00_results_map.md): every figure, table and number in the deliverables
1. [Data pipeline](docs/01_data_pipeline.md): download, parse, preprocess
2. [iXBRL cleaning](docs/02_ixbrl_cleaning.md): rate, currency and value rules
3. [Building FINAL_DATASET.csv](docs/03_final_dataset.md): labels, flags and the LLM steps; the columns
4. [Index construction](docs/04_index_construction.md): the BDC loan index against the CDLI
5. [Crowding](docs/05_concentration_crowding.md): how many lenders share a borrower
6. [Tranche matching and manager families](docs/06_tranche_matching.md)
7. [Risk monitor](docs/07_risk_monitor.md): warning signs and BDC exposure
8. [Borrower panel and case studies](docs/08_case_studies.md)
9. [Early-warning model](docs/09_early_warning_model.md): the outcome, the signs, the tests, the watch list

## Notes

- `src/1_data_processing/paths.py` holds every path. Scripts add that folder to `sys.path` and call
  `paths.add_code_dirs_to_path()` to import from the other `src/` folders, so run every command
  from this folder.
- This folder keeps only the code and outputs behind the final deliverables. Earlier analyses,
  outputs and fuller versions of the docs are in the project's git history.
  [docs/09](docs/09_early_warning_model.md) lists the choices made after the test had been seen.
