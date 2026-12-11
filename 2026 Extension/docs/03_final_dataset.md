# Building FINAL_DATASET.csv

## Overview

`data/final_dataset/FINAL_DATASET.csv` is the only dataset the analyses read. It holds one row
per position per quarter (502,299 rows, 2023Q1 to 2026Q2), with cleaned values and rates and
validated borrower, seniority and sector labels.

Two steps build it from the cleaned panel (`data/cleaned/ixbrl_cleaned_out.csv`, see
`02_ixbrl_cleaning.md`). A quarter after 2026Q2 also needs step 7b in between, to label its new
identifiers:

| Step | Script | Output |
|---|---|---|
| 7. Enrich | `src/1_data_processing/build_final_enriched.py` | `data/enriched/data_private_credit_FINAL_enriched_final.csv` |
| 7b. Label new identifiers (a new quarter only) | `src/1_data_processing/label_new_identifiers.py` | new rows in `data/final_dataset/labels_by_identifier.csv` and `labels_validated.json` |
| 8. Validate | `src/1_data_processing/build_final_dataset.py` | `data/final_dataset/FINAL_DATASET.csv` |

```
python src/1_data_processing/build_final_enriched.py
python src/1_data_processing/label_new_identifiers.py   # a new quarter only; calls Claude
python src/1_data_processing/build_final_dataset.py
```

Steps 7 and 8 never call an LLM: both read cached results. Both copy panel values as text, so a
kept column is exactly what the cleaning step wrote.

---

## Step 7: `build_final_enriched.py`

### Inputs

| File | What it is |
|---|---|
| `data/cleaned/ixbrl_cleaned_out.csv` | The cleaned panel |
| `data/enriched/borrower_name_cleaned.csv` | Teammates' borrower lookup: `investment_identifier` -> `borrower_canonical`. Despite its name it is an .xlsx workbook. |
| `data/enriched/_seniority_sector_llm_checkpoint.csv` | Cached LLM sector answers (see "Where the cached sector answers came from" below) |

### What it does

- **Borrower:** an exact join of `investment_identifier` to the lookup. Names go through
  `normalize_borrower_name()`: upper case, no punctuation, and no legal-form words such as LLC,
  Inc or GmbH. That way spelling variants of one borrower share one name. Identifiers the
  lookup does not cover stay blank.
- **Seniority:** `instrument_seniority` comes from keyword rules on `investment_identifier`.
  The rules are copied verbatim from `get_seniority_debttype.py`, the original labeling script
  (removed from the repo on 2026-12-06 and kept in its git history), where they are nested in one
  function and cannot be imported.
- **Sector:** keyword rules first. If they give "Other / Unknown", the script uses the cached LLM
  answer when its confidence is at least 0.70 (`CONF_THRESH`). Otherwise the sector is
  "Other / Unknown / Unresolved". The LLM is never called.
- **Dropped columns:** as-reported values superseded by their `*_normalized` columns, and
  cleaning bookkeeping (`DROP_COLUMNS`). `rate_source`, `check_1`, `principal_cost_check` and
  `check_2` are kept. `5_pik/` needs `check_2` to tell tagged PIK from inferred PIK.

The output is written to a `.partial` file and then re-read next to the panel. The script stops
unless every kept column and the row order are unchanged; only then is the file renamed.

### Coverage on the current data

| | Rows | Share |
|---|---|---|
| Borrower matched | 483,804 | 96.3% |
| Seniority identified (not `OTHER_UNKNOWN`) | 327,038 | 65.1% |
| Sector identified | 397,763 | 79.2% |

Sector source by row: rules 187,733; LLM 210,185; LLM below 0.70 confidence 104,381.

### Where the cached sector answers came from

The original labeling script, `get_seniority_debttype.py`, applied the same keyword rules and sent
only the borrower names the rules left at "Other / Unknown" to Claude (`claude-haiku-4-5`, 32
names a batch), each answer with a confidence. Its answers are cached in
`_seniority_sector_llm_checkpoint.csv`; step 7 uses those at 0.70 or above. The script and its doc
(formerly `docs/3_seniority_sector.md`) are in the git history (removed 2026-12-06). A new
quarter's identifiers go through step 7b instead.

---

## Step 7b: `label_new_identifiers.py` (a new quarter only)

Step 8 stops if an identifier has no validated label, so the identifiers of a quarter after
2026Q2 need labels first. This script takes every `investment_identifier` in step 7's output that
`labels_by_identifier.csv` does not cover and asks Claude (`claude-haiku-5-5` by default) to
confirm, correct or fill its borrower, seniority and sector under the rules in
`final_validation_prompt.md`, the prompt of the original validation (step 8). Batches are grouped
by BDC and carry that BDC's existing borrower names, so a borrower keeps one spelling across
quarters. Answers are checked against the allowed lists and the 0.70 rule, cached in
`data/final_dataset/_new_label_answers.jsonl` (a rerun asks only for what is missing), then
appended to `labels_by_identifier.csv` and `labels_validated.json` with the next ids. A borrower
that already has a validated sector keeps it. Existing labels are never changed.

```
python src/1_data_processing/label_new_identifiers.py            # all new identifiers
python src/1_data_processing/label_new_identifiers.py --limit 50 # a trial: answers cached, nothing appended
```

The API key is read from `ANTHROPIC_API_KEY`, or from the file named in `ANTHROPIC_API_KEY_FILE`.
This is the only step of the pipeline that calls an LLM.

---

## Step 8: `build_final_dataset.py`

### Inputs

| File | What it is |
|---|---|
| `data/enriched/data_private_credit_FINAL_enriched_final.csv` | Step 7 output |
| `data/final_dataset/labels_by_identifier.csv` | One validated decision per distinct `investment_identifier` (221,089) |
| `data/cleaned/rate_swap_fixes_2026-10-19.csv` | Log of the 2026-10-19 rate fix (92 rows) |

The labels come from a one-off LLM validation that ran outside this code. It followed
`src/1_data_processing/final_validation_prompt.md`, and `data/final_dataset/AUDIT_SUMMARY.md`
describes the rules, the judgment calls and the checks. `labels_validated.json` holds the same
decisions in the format that prompt specifies.

### What it does

For every row:

1. Replaces `borrower_canonical`, `instrument_seniority` and `sector` with the validated values.
   The old values go to `borrower_canonical_prev`, `instrument_seniority_prev` and `sector_prev`.
2. Appends `validation_id` (the labels file's `id`) and the decision columns: confidence,
   evidence, action (`keep` / `fill` / `replace` / `blank`) and reason for each label.
3. Applies the logged rate fix to the 92 rows it lists (11 BDCs, 2023Q1 to 2026Q2). In each, the
   reported rate was only the cash part of a cash + PIK coupon:
   - **86 rows:** total = cash + PIK matches base + spread, so the total rate becomes cash + PIK.
   - **6 rows:** one fixed-rate loan whose identifier states "11.00% (7.00% cash + 4.00% PIK)" and
     whose total sat in the spread column; the spread is blanked.

   In both cases the cash rate becomes the old reported rate and `rate_source` becomes `derived`.
4. Appends `bdc_type`: `listed`, `non-traded` or `private` for the row's BDC in that quarter,
   from `data/reference/bdc_type.csv`. `src/1_data_processing/bdc_type.py` builds that table from
   each BDC's EDGAR filing history (data.sec.gov submissions JSON, cached in
   `cache/sec_submissions/`). Financing the Economy 2026 splits BDCs three ways (Figs 25, 27, 39),
   and the CFEM guideline treats type as a confounder (listed BDCs report non-accruals of 4.2%
   against 1.1% for private ones; non-traded BDCs face redemption flows).
   - **listed** from the earliest Form 8-A12B (registration of a class on an exchange), for BDCs
     with an exchange ticker today or a Form 25 / 25-NSE (merged away, so no ticker), until a
     25-NSE after the listing, if any;
   - before listing, or never listed, **non-traded** from the first prospectus (424B, or 497 as
     HMS Income Fund used) after an N-2, when there are at least three (`MIN_PROSPECTUSES`): a
     public continuous offering (BCRED, HLEND, MSIF before its 2025 listing; First Eagle Private
     Credit from 2025);
   - **private** otherwise: Form 10 private placements, or an N-2 that never led to an offering
     (KKR FS Income Trust Select). Fewer 424Bs are usually a notes exchange offer (Blue Owl
     Technology Finance filed 2 before listing).

   Cases the rules cannot settle are set by hand in `OVERRIDES`, with the reason, such as the two
   OTC-traded BDCs (Princeton Capital, Firsthand Technology Value Fund). Types change over time:
   Morgan Stanley Direct Lending, Nuveen Churchill Direct Lending, Palmer Square and Kayne Anderson
   listed in 2024, MSC Income Fund (non-traded since 2012) and Blue Owl Technology Finance in 2025;
   Ares Strategic Income and Golub Capital Private Credit turned non-traded in 2023. At 2026Q2: 48
   listed BDCs ($153bn FV), 24 non-traded ($233bn), 99 private ($142bn).
5. Appends `non_accrual`: `1` when one of the row's XBRL facts links to a non-accrual footnote, `0`
   when not and the filing's non-accrual status is known, blank when unknown (no non-accrual
   footnote in the filing's XBRL: unknown, not zero).
   - BDCs mark non-accrual loans with a footnote in the schedule of investments. In the XBRL
     instance the footnote is a `link:footnote`, attached to facts by `link:footnoteArc` (fact ->
     loc -> footnote); each fact names its context, and FINAL_DATASET keeps every row's
     `context_id`.
   - `src/1_data_processing/nonaccrual_scan.py` (about 20 minutes) reads every XBRL instance in
     `data/ixbrl/raw_xml/` and writes, per filing, to `data/parsed/nonaccrual/`:
     `footnote_texts.csv` (every footnote mentioning non-accrual), `footnote_contexts.csv` (the
     contexts linked to them), `filing_totals.csv` (undimensioned non-accrual facts and net
     assets, `StockholdersEquity` / `AssetsNet`) and `scan_log.csv`.
   - `nonaccrual_flags.py` counts a footnote as a flag when its wording says the marked investment
     is on non-accrual (`POSITIVE`: "loan was on non-accrual status as of ...", "non-accrual
     investment") and nothing in it says the opposite or makes it a general note (`NEGATIVE`:
     "excluding those on non-accrual", "there were no investments on non-accrual", "all debt
     investments are income producing except ..."). A footnote linked to more than half of a
     filing's rows, or a long one (over `LONG_TEXT` characters) linked to more than a quarter, is
     a general note and is dropped.
   - A filing's status is known when it has a flag-type footnote or says no investment is on
     non-accrual: 1,109 of 1,986 filings, 86% of fair value (listed 98%, non-traded 99%,
     private 70% at 2026Q2). Other BDCs mark non-accrual only in the HTML table.
   - Checks: flagged fair value equals the BDC's own tagged non-accrual total in most filings
     that tag one; mean non-accrual at cost across BDCs at 2026Q2 is 4.2% for listed and 1.0%
     for non-traded BDCs, against 4.2% and 1.1% in Financing the Economy 2026 (Fig 39).
   - Some BDCs also footnote preferred equity on non-accrual (non-cash dividends); use debt
     rows (par > 0) for loan outcomes.
6. Fills a blank `InvestmentMaturityDate` from the HTML schedule of investments and appends
   `maturity_source`: `xbrl` (tagged), `html` (filled) or blank (none found).
   - Why: 76 of 190 BDCs, including the largest, show a maturity column in the HTML schedule
     but never tag it, so only 38% of rows (24% of debt FV) had a maturity. The raw XBRL has
     no maturity fact for them, standard or custom.
   - `src/1_data_processing/maturity_html.py download` (needs `SEC_USER_AGENT="Name email"`)
     fetches the primary document of the 1,236 filings with a blank maturity into
     `cache/html_gz/{cik}/{accession}.htm.gz` (~450 MB). `maturity_html.py extract` (~6 minutes)
     writes `data/parsed/maturity_html/maturity_from_html.csv` (accession, context_id,
     maturity_html, maturity_cell).
   - How: each schedule row holds tagged facts whose `contextRef` is the panel row's
     `context_id`, so the row's maturity cell joins to the panel exactly, with no text matching.
     A data row is a `<tr>` with `ix:nonFraction` facts; its context is the most common
     `contextRef`. Header rows (no tagged facts, a cell naming cost, principal or par) set the
     date columns of the schedule that follows; a header without a maturity column clears them,
     and a summary table ("Maturity Year | Fair Value") is not a header.
   - Which date: with as many dates as the header has date columns, the one in the maturity
     column's position. With fewer (an equity row with only its acquisition date, or a loan with
     the acquisition date left blank), the latest date, only if it is after the report date,
     which an acquisition date never is. With more (a date also in the description), the latest.
     In tables without a maturity header, only a date right after "due" / "maturity" counts.
     Month-only dates ("05/2033", "May 2033") are set to the 15th, within 16 days of the true
     date; tranche matching allows 31 days.
   - Result: 295,747 rows filled; 97.0% of all 502,299 rows (was 38.2%), 99.4% of debt rows and
     99.8% of debt FV (was 24%) now have a maturity; every BDC has it on at least half its debt
     rows. Checks: on 46,350 rows that are both tagged and in the HTML, the HTML date is within
     31 days of the tagged one for 99.93%; filled dates fall before the quarter end as rarely
     as tagged ones (0.3% of debt rows vs 0.2%; 0.8% vs 2.0% on rows named as equity).
   - Still blank: 14,919 rows, 2,485 of them debt (par > 0); most of the rest is equity.

7. Appends `sector_report`: the validated `sector` with Software split out of Technology and
   Business Services split out of Industrials (`src/1_data_processing/report_sector.py`).
   - Why: Financing the Economy 2026 compares BDC sector weights to Houlihan Lokey's BDC
     Monitor (Fig 18: business services 25%, software 21%, industrials 17%), which the
     12-sector taxonomy cannot reproduce: it has one Technology bucket and puts business
     services in Industrials.
   - How: keyword rules on each identifier's reported industry text (`sector_evidence`):
     Technology -> "Software" (software, application software, SaaS, ERP, ...) or "Technology
     (ex-software)"; Industrials -> "Business Services" (professional, commercial or business
     services, consulting, staffing, HR, research, testing, unless a goods or transport industry
     is named) or "Industrials (ex-business services)". Then one value per borrower, as for
     `sector`: each identifier votes with its row count and the plurality wins (ties:
     alphabetical). No new labelling: other sectors keep `sector` unchanged, and the split rolls
     back up to `sector` exactly. IT services stay in "Technology (ex-software)"; moving them
     would change the Business Services share by about 1.5 points.
   - Result at 2026Q2 (share of FV): Software 16.2%, Technology (ex-software) 5.6%, Business
     Services 10.3%, Industrials (ex-business services) 10.9%.

### Safety checks

The script stops with an error if:

- an identifier has no validated label;
- a row's old labels differ from the `*_prev` values the labels were validated against, i.e.
  step 7 has changed since the validation;
- a logged rate fix does not match the row's current rate, cash rate, spread and `rate_source`;
- any logged fix is left unapplied.

If step 7 changes, for example a new borrower lookup or new cleaning rules, the validation has
to be redone for the identifiers that changed. Rerunning this script alone is not enough.

### What the validation changed (rows)

From `AUDIT_SUMMARY.md`:

| Field | Kept | Filled | Corrected | Left blank / unresolved |
|---|---|---|---|---|
| Borrower | 473,823 | 18,252 | 10,070 | 397 |
| Seniority | 444,436 | 54,431 | 3,432 | 120,880 `OTHER_UNKNOWN` |
| Sector | 322,241 | 180,058 replaced in total | — | 42,256 unresolved |

Names were kept apart unless the identifier text proved they were one company. About one in five
borrower names with funded debt is an extra name for a company that is also there under another
name. docs/09, "Duplicate names", explains how they were found and how much they matter.

---

## Columns

| Group | Columns |
|---|---|
| Keys | `cik`, `accession` (integer, no leading zeros), `investment_identifier`, `context_id`, `period`, `cal_qe`, `cal_q` |
| Labels | `borrower_canonical`, `instrument_seniority`, `sector`, and their `*_prev` values |
| Amounts (USD) | `InvestmentOwnedAtFairValue_normalized`, `InvestmentOwnedAtCost_normalized`, `InvestmentOwnedBalancePrincipalAmount_normalized`, plus `-unitRef_normalized` |
| Rates (decimals) | `InvestmentInterestRate_normalized`, `..._PaidInCash_normalized`, `..._PaidInKind_normalized`, `InvestmentBasisSpreadVariableRate_normalized`, `InvestmentInterestRateFloor_normalized` |
| Rate flags | `currency`, `RateType`, `is_fixed`, `is_prime`, `rate_source`, `check_2`, `check_1`, `principal_cost_check` (see `02_ixbrl_cleaning.md`) |
| Validation | `validation_id` and the confidence, evidence, action and reason columns |
| BDC | `bdc_type` (`listed` / `non-traded` / `private`, by quarter) |
| Status | `non_accrual` (`1` / `0` / blank = unknown) |
| Maturity | `InvestmentMaturityDate` and `maturity_source` (`xbrl` / `html` / blank) |
| Sector, report-aligned | `sector_report` (Software and Business Services split out) |

`index_construction.load_and_prepare_investment_data()` reads this file into the short names
the analyses use: `FV`, `COST`, `PAR`, `rate_cash`, `interest_rate` and `rate_pik`.
