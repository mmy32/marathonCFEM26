# Distressed Borrowers: Borrower-Quarter Panel and Case Studies

The borrower-quarter panel behind the warning signs (`12_risk_monitor.md`), and the case
studies. (Until 2026-11-12 this step also defined stress events from `val_ret`; they were
replaced by the non-accrual model in `14_early_warning_model.md`, and the old version of this
doc is in `ORIE 5220/miscellaneous/docs/`.)

## What this step produces

```
python scripts/run_distress_event_study.py      # about 3 minutes
```

Code: `src/8_risk_monitor/distress_event_study.py`. Reads only `FINAL_DATASET.csv`.

- `borrower_quarter_panel()` builds one row per borrower and quarter, with every BDC's loans to
  the borrower combined. `run_risk_monitor.py` also uses it for the warning signs. It is not saved
  to disk.
- `case_study_tables()` writes `outputs/risk_monitor/distress/case_studies/`. For each borrower in
  `data/reference/case_studies.csv` (WebPT, BVI Medical, Medallia, LogRhythm, Premier Imaging,
  Athletico Management, First Brands Group) it writes `<name>_quarterly.csv` (signal path by
  quarter), `<name>_lenders.csv` (each BDC's family, type, par, its mark, the loan's weight in
  its book, PIK rate and non-accrual) and `<name>_marks.png`, plus all cases combined. Add a row
  to the reference file to add a case.
- A lender's mark uses only the rows the model would price (`tranches.price_rule`; `fv_px` and
  `par_px` in the lender files). Until 2026-11-30 it used every row, so undrawn commitments, which
  have par but no cost, lowered some marks. In 2026Q2 that made WebPT at Goldman Sachs 80, not 87,
  and at Monroe 80, not 89, and BVI Medical at OHA 77, not 84. The Medallia, Athletico and Premier
  Imaging charts did not change. The chart titles say "same loan" except for First Brands, whose
  lenders hold different mixes of first and second liens (`charts.CASE_MIXED`).
- `medallia_marks_poster.png` is the Medallia chart at the size it is placed on the poster (4.0 x
  1.62 inches, every label at 7.5 pt in Arial, `charts.POSTER_FONT`), with the legend beside the
  plot and no title; insert it at 100%. `charts.POSTER_CASES` lists the cases drawn this way.

**Borrower-quarter columns:**

| Group | Column(s) |
|---|---|
| Price (mark level) | `price`: sum of FV / sum of PAR over priceable funded loans; above 1.5 set to missing (par left in local currency) |
| Crowding | C1 lender families, C2 lender HHI, C3 largest family's share, C4 change in families over four quarters |
| Lender-side concentration | `max_lender_weight`, `mean_lender_weight`: the borrower's cost as a share of each lending BDC's total cost (largest, and cost-weighted mean). Uses cost, so a markdown does not shrink it mechanically |
| Dispersion | Par-weighted over the borrower's loans held by 2+ manager families: V1 (std and range of family marks), V2 (lowest mark minus consensus), each lender's distance from consensus (`mark_distance`) |
| PIK | `pik_share` (PIK share of the coupon), `pik_par_share` (share of par paying PIK), `toggle_par_share` (share of par with a PIK switch that quarter), `acquired_par_share` (share of par on PIK acquired after origination) |
| Non-accrual | `na_cost_share`: share of the borrower's debt cost flagged non-accrual (filings where the flag is known; 86% of fair value) |
| Size | `par`, `fv`, `cost`, `log_borrower_par` |

## Case studies

**WebPT** (healthcare software). This case has the widest lender disagreement in the set. In
2026Q2 Golub marks the shared first-lien loan 68 and has it on non-accrual, while Goldman Sachs and
Monroe mark it 87 and 89 and keep it accruing, a gap of 20 points. Dispersion has widened since late 2024 (std of family marks
0.02 to 0.11, with a dip in 2026Q1). PIK appeared on this loan in 2026Q1, with none before, and is
31% of its coupon. It has four lender families and seven BDCs. The price slid from 0.98 to 0.84.

The largest lender, Ares, holds a different loan: $79m of subordinated debt (13.25%, all PIK),
marked 81. It has held this loan since 2024Q2 and filed it under the name `WEBPT AND WPT
INTERMEDIATE HOLDCO` until 2026Q2. In the `WEBPT` rows it therefore looks like a new $79m position
in 2026Q2, and that quarter's 67% PIK share and 0.84 price mix the two loans (docs/14, "Duplicate
names"). The chart leaves Ares out (`charts.CASE_SKIP`).

**BVI Medical** (healthcare). Lenders crowded in quickly: one lender family in 2024Q3, four
(seven BDCs) by 2026Q2, and BDC exposure up from $23m to $464m. It is 7% of CCS IX Portfolio
Holdings' book, 3.5% of APS BDC's and 2.8% of Diameter's. Marks range from 84 (Ares, and OHA
through APS) to 93 (Crescent, CCS) and have widened for four quarters. Every tranche carries a 5% PIK
component. It is not yet on non-accrual; its price fell from 0.97 to 0.86 in two quarters.

**Medallia** (software; the benchmark case). It had seven lender families, was up to 6% of a
lender's book, and showed rising dispersion and growing acquired PIK for four quarters before
its 2026Q1 markdown. Lenders then declined to extend PIK relief, it moved to non-accrual, and
on 17 June 2026 Medallia announced a recapitalization that hands ownership from Thoma Bravo to a
lender group led by Blackstone, Apollo and FS KKR, expected to close by the end of 2026. Before
non-accrual the marks of the five families on the chart were up to 10 points apart (2025Q1 and
2025Q3); in 2025Q4 they were within 2 points (78 to 79), and at non-accrual they split again. The
scorecard's rank for it each quarter is in docs/14 (`case_study_ranks.csv`).

Also on watch: **LogRhythm** (6 families; dispersion jumped in 2025Q4; PIK appeared in 2026Q2;
price 0.87) and **Premier Imaging** (price 0.78).
