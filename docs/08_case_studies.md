# Distressed Borrowers: Borrower-Quarter Panel and Case Studies

The borrower-quarter panel behind the warning signs (`07_risk_monitor.md`), and the case
studies. The credit events and the scorecard are in `09_early_warning_model.md`.

## What this step produces

```
python scripts/run_distress_event_study.py      # about 3 minutes
```

Code: `src/6_risk_monitor/distress_event_study.py`. Reads only `FINAL_DATASET.csv`.

- `borrower_quarter_panel()` builds one row per borrower and quarter, with every BDC's loans to
  the borrower combined. `run_risk_monitor.py` also uses it for the warning signs. It is not saved
  to disk.
- `case_study_tables()` builds the case studies, which the script writes to
  `outputs/risk_monitor/distress/case_studies/`. For each borrower in
  `data/reference/case_studies.csv` (WebPT, BVI Medical, Medallia, LogRhythm, Premier Imaging,
  Athletico Management, First Brands Group) it writes `<name>_quarterly.csv` (signal path by
  quarter), `<name>_lenders.csv` (each BDC's family, type, par, its mark, the loan's weight in
  its book, PIK rate and non-accrual). For the six cases the final report shows lender by lender
  (Medallia, First Brands Group and Premier Imaging in Section 8; WebPT, BVI Medical and LogRhythm in
  Appendix B; `charts.REPORT_CASES`) it also draws `<name>_marks.png`, Medallia's with a par-weighted
  average across its lenders; the final presentation's case charts (Medallia, Athletico, First Brands
  and Premier Imaging) are drawn from their quarterly files by `scripts/run_presentation_charts.py`. The reference file says why and when each case was added;
  add a row to it to add a case.
- A lender's mark uses only the rows the model would price (`tranches.price_rule`; `fv_px` and
  `par_px` in the lender files), so undrawn commitments, which have par but no cost, do not lower
  it (counting them would put WebPT at Goldman Sachs and Monroe at 80 in 2026Q2, not 87 and 89).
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
marked 81, held since 2024Q2 under another name (`WEBPT AND WPT INTERMEDIATE HOLDCO`) until
2026Q2. The 2026Q2 `WEBPT` rows therefore mix the two loans (67% PIK share, price 0.84; docs/09,
"Duplicate names"). The chart leaves Ares out (`charts.CASE_SKIP`).

**BVI Medical** (healthcare). Lenders crowded in quickly: one lender family in 2024Q3, four
(seven BDCs) by 2026Q2, and BDC exposure up from $23m to $464m. It is 7% of CCS IX Portfolio
Holdings' book, 3.5% of APS BDC's and 2.8% of Diameter's. Marks range from 84 (Ares, and OHA
through APS) to 93 (Crescent, CCS) and have widened for four quarters. Every tranche carries a 5% PIK
component. It is not yet on non-accrual; its price fell from 0.97 to 0.86 in two quarters.

**Medallia** (software; the benchmark case). It had seven lender families, was up to 6% of a
lender's book, and showed rising dispersion and growing acquired PIK for four quarters before
its 2026Q1 markdown. Lenders then declined to extend PIK relief, it moved to non-accrual, and
on 17 June 2026 Medallia announced a recapitalization handing ownership from Thoma Bravo to a
lender group led by Blackstone, Apollo and FS KKR, completed on 3 August 2026. Before
non-accrual the marks of the five families on the chart were up to 10 points apart (2025Q1 and
2025Q3); in 2025Q4 they were within 2 points (78 to 79), and at non-accrual they split again. The
scorecard's rank for it each quarter is in docs/09 (`case_study_ranks.csv`).

**Athletico Management** (a sudden markdown on an already weak loan). Its mark dropped from 75 to
52 in 2026Q1, among the largest 1% of falls that quarter, and the loan went on non-accrual in
2026Q2, marked at 46; in June 2026 the company agreed to a recapitalization. Lenders had marked it
at 69 to 78 through 2025, with no PIK switch. Because the mark was already low, the scorecard put
it among the riskiest 1-3% of borrowers from 2024Q3 to 2025Q4, and 10th of 6,082 in 2026Q1.

**First Brands Group** (auto parts; last year's case, a sudden collapse). It filed for Chapter 11
in September 2025. The average mark slipped from 99 in 2024Q3 to 94-95 over the next three
quarters, with lenders at 91 to 99, and there was no PIK and no non-accrual. In 2025Q2, 16 BDCs
from 15 manager families held $251m of its positions at fair value; Great Elm's $23m, filed under
another name, is not in the marks or the ranks. After the filing the average mark fell to 35 in
2025Q3, 5 in 2025Q4 and 2 by 2026Q2. The scorecard ranked it 737th of 5,404 in 2025Q2 (the
riskiest 14%) and the mark alone 564th (10.4%): hundreds of borrowers looked riskier, and no PIK
switch set it apart.

Also on watch: **LogRhythm** (6 families; dispersion jumped in 2025Q4; PIK appeared in 2026Q2;
price 0.87) and **Premier Imaging** (price 0.78).
