# Early-Warning Scorecard: Which Borrowers Enter Non-Accrual Within Two Quarters

## In 30 seconds

Lenders mark a loan down before they stop booking its interest. The scorecard is a logistic
regression on four signs from each quarter's filings:

| Warning sign | Odds of non-accrual within two quarters |
|---|---|
| It switched to paying interest in kind (PIK) in the three quarters before | about **3.1x** |
| Its loans are marked low | each 10 points lower: about **2.8x** |
| The mark fell this quarter | each 5-point fall: about **1.3x** |
| The mark fell over the past year | each further 5 points: about **1.3x** |

The outcome is **a credit event within the next two quarters: at t + 1 or t + 2 some BDC flags
the borrower's debt non-accrual.** A markdown and a lender's concession (a switch to PIK, a
debt-for-equity swap, a cost write-down) are inputs or context, never the outcome. This is the
outcome since 2026-12-03 ("How the sponsor's definitions are applied").

**Out of sample** (fitted on outcomes through 2025Q4, tested on the borrowers accruing in 2025Q4
and their non-accruals in 2026Q1-Q2): ROC-AUC **0.845** [0.78, 0.89]; the riskiest tenth of
borrowers held 61 of the 87 events and the riskiest fifth 69. The mark alone scores 0.838: the
scorecard's gain is +0.007 [-0.005, 0.020] in ROC-AUC, too small to be sure of, and **+0.050**
[0.015, 0.110] in PR-AUC. Over all seven quarters scored out of sample the ROC-AUC gain is
**+0.018** [0.005, 0.032], 0.827 against 0.809.

**The mark does most of the work.** Borrowers that enter non-accrual are marked at a median of 96
a year before and 85 the quarter before, against 99 to 100 for the rest. What the scorecard adds
is mostly PIK history: in the test, 28 of the 275 borrowers with a PIK switch in the three
quarters before entered non-accrual (10%), against 59 of the other 4,887 (1.2%).

**Deliverables:** `scorecard_2026Q2_companies.csv` (every accruing company ranked once, duplicate
names merged), `oos_performance.csv` (the performance table) and the code that rebuilds both from
`FINAL_DATASET.csv` (itself built from the filings by `src/1_data_processing`):
`scripts/run_company_list.py` for the list and `scripts/run_model.py` for the rest.
`run_model.py` also writes `scorecard_2026Q2.csv`, the list before the merge. "Duplicate names"
below explains the difference.

```
python scripts/run_model.py            # about 15 minutes
python scripts/run_model.py --cached   # reuse the saved panel (2 minutes less)
python scripts/run_company_list.py     # ranked list with each company once, about 3 minutes; --check
                                       # (after run_model.py, run_risk_monitor.py and
                                       # index_construction.py) also compares the results with
                                       # the names merged, 10-20 minutes
python tests/test_model.py             # 46 tests (and tests/test_pik_metrics.py, 3)
python scripts/check_look_ahead.py     # look-ahead check (section 6), about 8 minutes
```

## How the sponsor's definitions are applied

- **A credit event is non-accrual.** The sponsor's definition also allows a restructuring in
  which the lender gives something up. The filings have no restructuring field, so a
  restructuring is read from a change in terms on the same loan at the same BDC from one quarter
  to the next. The sponsor lists five such changes (section 2); three are concessions: a switch
  to PIK (cash interest deferred), a debt-for-equity swap, a cost write-down. From 2026-11-16 to
  2026-12-03 the concessions were in the outcome too. Most of those events were PIK switches, and
  the best predictor of a PIK switch was an earlier one, so the model was largely predicting PIK
  with PIK. Non-accrual is the lender's own judgment that it will not be paid in full. The
  concessions are now counted beside the outcome, and the wider outcome is a labelled robustness
  row (section 4).
- **A PIK switch is read from the schedule, with two filing artifacts removed** (2026-11-23,
  `pik_metrics.pik_switch_clean`): a rise in the PIK share counts only if the PIK rate itself
  rose, not when the total coupon fell (as when the cash part goes missing from a filing); and
  PIK that comes back after one filing at zero, with the total coupon unchanged, is the PIK split
  missing from that filing, not a new switch. This removed 301 of 3,789 loan-level switches. The
  same flag gives the PIK signs.
- **A spread step-up and a maturity extension are counted beside the outcome, not in it.** A
  step-up pays the lender more, and most extensions are routine amend-and-extend deals. With all
  five term changes in the outcome there would be 8,345 events instead of 776, and 3,876 of them
  would be an extension alone on loans marked at par (median 99.9, against 99.5 for borrowers with
  no event). That version is a labelled robustness row (ROC-AUC 0.58).
- **A realized loss is not in the outcome.** A write-down or a swap into equity, which the
  schedule shows while the borrower stays on the books, is a concession counted beside it. When a
  loan simply leaves, the schedule does not say what was recovered, so that loss is reported as an
  impaired exit, as the sponsor asks.
- **Every exit goes in one of four buckets:** repaid, refinanced, impaired, unresolved (section
  2). The cutoffs were fixed before any count was run and every count is shown at a second
  cutoff.
- **The mark is fair value / par**, and fair value / cost for debt reported without par. A partly
  drawn revolver is left out of the mark: its par is the commitment, not what was lent.
- **Only what was public at the time** (`filing_lags.csv`). Every one of the 1,986 filings was
  public within 93 days of its quarter-end: quarterly reports in about 40 days, annual reports
  (the fourth quarter) in about 65. A quarter's scorecard can be made on the day of its last
  filing and uses nothing filed later: its signs come from that quarter's filings, and every fit
  uses only outcome windows that had closed by then. An event at t + 1 becomes public one filing
  later and one at t + 2 two filings later, so the scorecard warns one to two filings ahead.
- **Two quarters is the primary, short-horizon specification,** the short end of the sponsor's
  two to four. Every stage scores one quarter of borrowers, so every scored window is two quarters
  long. Three- and four-quarter windows were run once, outside the repo, with the scorecard
  unchanged (section 4, "Longer horizons"). At four quarters the latest testable signals are
  2025Q2; recent quarters can be tested once 2026Q3 and 2026Q4 are loaded.
- **No look-ahead in the data pipeline** (`scripts/check_look_ahead.py`, section 6): the panel
  rebuilt from data cut after 2025Q2 or 2025Q4 (the end of development and the test quarter)
  gives the same signs, sample, outcomes and scores as the full build.
- **The 2025Q4 test is not untouched:** the sign rule, the caps, the split, the outcome and one
  candidate sign were chosen after a version of it had been seen (weakness 3 lists each choice).
  The data stay at 2023Q1-2026Q2 for now, so this is the final test; a blind test needs 2026Q3
  (section 5).

---

## 1. Events per quarter (`event_counts.csv`)

| Signals in | Window | Borrowers at risk | **Credit events** (non-accrual) | No event | of which a concession | Left the books (no label) | Status unknown |
|---|---|---|---|---|---|---|---|
| 2023Q2 | 2023Q3-Q4 | 3,399 | **48** | 2,908 | 152 | 382 | 61 |
| 2023Q3 | 2023Q4-2024Q1 | 3,584 | **39** | 3,113 | 155 | 381 | 51 |
| 2023Q4 | 2024Q1-Q2 | 4,000 | **60** | 3,480 | 149 | 326 | 134 |
| 2024Q1 | 2024Q2-Q3 | 4,227 | **70** | 3,699 | 171 | 408 | 50 |
| 2024Q2 | 2024Q3-Q4 | 4,491 | **64** | 3,787 | 198 | 575 | 65 |
| 2024Q3 | 2024Q4-2025Q1 | 4,776 | **74** | 4,009 | 202 | 604 | 89 |
| 2024Q4 | 2025Q1-Q2 | 4,852 | **70** | 4,251 | 172 | 460 | 71 |
| 2025Q1 | 2025Q2-Q3 | 5,167 | **70** | 4,580 | 185 | 472 | 45 |
| 2025Q2 | 2025Q3-Q4 | 5,404 | **91** | 4,729 | 192 | 544 | 40 |
| 2025Q3 | 2025Q4-2026Q1 | 5,782 | **103** | 4,958 | 193 | 640 | 81 |
| 2025Q4 | 2026Q1-Q2 | 5,838 | **87** | 5,075 | 189 | 603 | 73 |
| **All** | | 51,520 | **776** | 44,589 | 1,958 | 5,395 | 760 |

45,365 borrower-quarters are labelled (an event, or held and accruing through the window); 1.7%
have a credit event within two quarters, from 1.2% to 2.0% by quarter.

- **Behind the event rows** (`outcome_breakdown.csv`): an event counts in the rows of both
  quarters before it, so the 776 rows are 424 borrowers and 447 entries into non-accrual. 200 of
  them also had a concession in the window.
- **Labelled 0:** of the 44,589 with no event, 1,958 had a concession in the window (1,882 a PIK
  switch, 84 a write-down, 7 a debt-for-equity swap; a row can have several), and 5,332 had only a
  spread step-up or a maturity extension (4,186 an extension, 1,627 a step-up, 481 of them both).
- **No label:** the 5,395 that left the books without an event are split into the four exit
  buckets in section 2.

**Marks fall for a year before non-accrual** (`event_profile.csv`, `event_profile.png`).
Borrowers that enter non-accrual are marked at a median of 96 four quarters before, 92 two
quarters before, 85 the quarter before and 71 in the quarter itself. Borrowers with no event stay
at 99 to 100. A PIK switch usually comes earlier: 900 of the 1,122 labelled borrower-quarters with
a switch (80%) were marked at 90 or above, and 3.4% of those entered non-accrual within two
quarters, against 23% of the switchers marked below 90 (`pik_switch_hypotheses.csv`).

Windows overlap (a borrower's quarters t and t + 1 share a quarter), so standard errors are
clustered and intervals resampled by borrower.

## 2. Term changes and exits

Both are read from how each BDC's schedule changes between consecutive filings
(`src/9_prediction/credit_events.py`). A "loan" is one BDC's tranche followed over time (the tranche
chains of doc 11), for operating borrowers only (no CLO tranches). A loan's mark is fair value /
par.

**Cutoffs**, fixed on 2026-11-16 before any count was run:

| Rule | Primary | Second |
|---|---|---|
| Repaid: last mark at or near par | 95 or above | 98 or above |
| Impaired: last mark well below par | 80 or below | 90 or below |
| Spread step-up | +50 bp | +100 bp |
| Maturity extension | +90 days | +365 days |
| Write-down: cost cut while par stays | 5 points of par | 10 points |
| PIK switch | PIK starts, or the PIK rate rises with its share of the coupon up 10+ points | PIK starts on a cash-pay loan |

At both cutoffs, PIK that comes back after one filing at zero with the total coupon unchanged (within
25 bp) is not a switch: the filing in between dropped the PIK split (added 2026-11-23, with the rule
that the PIK rate itself must rise).

### Term changes (`restructuring_events.csv`, `restructuring_vs_nonaccrual.csv`)

224,672 loans were seen in two consecutive filings (2023Q2-2026Q2). None is in the outcome:

| Term change | A concession | Loans, primary | Loans, second cutoff | Accruing borrowers with it at t | Entered non-accrual within two quarters |
|---|---|---|---|---|---|
| PIK switch | yes | 3,488 | 2,864 | 1,122 | **7.3%** |
| Replaced by equity | yes | 32 | 32 | 4 | 0 of 4 |
| Write-down | yes | 145 | 55 | 46 | 1 of 46 |
| Spread step-up | no | 3,543 | 1,390 | 1,256 | 2.9% |
| Maturity extension | no | 7,099 | 5,805 | 2,367 | 1.6% |
| **Any** | | 12,577 | 9,293 | 4,120 | 3.1% |
| None | | | | 41,245 | 1.6% |

- **A PIK switch is the term change that precedes non-accrual,** at 4.6 times the rate of
  borrowers with no term change, so PIK history is tested as a sign (section 3).
- **A maturity extension says nothing:** extended borrowers enter non-accrual at the same rate
  as the rest, and extensions are the largest type.
- **Swaps and write-downs are rare in the data:** most BDCs' schedules as parsed carry few equity
  rows, and a write-off usually takes the loan out of the schedule (an impaired exit), not down
  in it.

### Exits (`exits_unlabelled.csv`)

Two different things leave. A **loan exit** is one BDC's loan disappearing from its schedule; the
borrower may still be held, by that BDC or another, and then it stays in the sample and gets a
label. A **borrower exit** is a borrower leaving every BDC's books. The 5,395 borrower-quarters in
section 1 are borrower exits without an event. None is dropped: each goes in one bucket, from its
loans that left in the exit quarter (impaired if any was, repaid if all were; the loan rules are in
the backup below).

| Bucket | Exits, primary | Share | Second cutoff | Share |
|---|---|---|---|---|
| Repaid | 4,064 | 75% | 3,629 | 67% |
| Refinanced | 0 | | 0 | |
| Impaired | 208 | 4% | 408 | 8% |
| Unresolved | 1,123 | 21% | 1,358 | 25% |

- **Refinanced is zero for borrowers by construction.** Under the sponsor's rule a refinanced
  loan's borrower is still on some BDC's books, so it is not a borrower exit. Refinancing shows up
  at the loan level: 56% of loan exits (backup).
- **Impaired means a probable loss, not a measured one.** 206 of the 208 are impaired because
  their loans left marked at 80 or below (median of the lowest, 66), and 2 because a loan was
  replaced by equity. The schedule does not report what was recovered, so no exit can be confirmed
  as a realized loss, and none enters the outcome. The scorecard flags them anyway: in the test
  quarter it put all 21 impaired exits in its riskiest tenth, against 8 of the 470 repaid (section
  4). This is partly by construction, since a low mark is its main sign.
- **The unresolved fall into three groups:** the lender skipped its next filing (443), the last
  mark was between 80 and 95 or missing (344), or no loan could be traced to the exit quarter
  (336).
- An exit is counted once per window it falls in, so the 208 borrower-quarters are 121 separate
  exits.

### Backup: every loan exit (`exits.csv`), and two data filters

A loan exits when its chain ends while the data go on. Each loan exit goes in exactly one bucket,
tested in this order:

1. **Impaired:** it was non-accrual at its last filing (or its BDC flagged the borrower the next
   quarter), its last mark was well below par, or the BDC holds new equity in the borrower the
   next quarter.
2. **Refinanced:** the same BDC has a new tranche to the borrower the next quarter, or another
   BDC still holds the borrower.
3. **Repaid:** its last mark was at or near par, and its BDC filed the next quarter (if it did
   not, the loan's absence says nothing).
4. **Unresolved:** everything else.

Where the reported par is a commitment rather than what was lent (a partly drawn revolver or
delayed-draw loan: cost under 80% of par), fair value / par is not a price, and the exit's mark is
fair value / cost (1,081 of the 26,357 exits, 4%).

| Bucket | Loans, primary | Share | Loans, second cutoff | Share |
|---|---|---|---|---|
| Repaid | 8,439 | 32% | 7,525 | 29% |
| Refinanced | 14,841 | 56% | 14,189 | 54% |
| - another BDC, already lending | 8,409 | 32% | 7,954 | 30% |
| - another BDC, new loan that quarter | 5,435 | 21% | 5,279 | 20% |
| - new tranche, same BDC | 997 | 4% | 956 | 4% |
| Impaired | 1,773 | 7% | 2,738 | 10% |
| - non-accrual | 958 | 4% | 958 | 4% |
| - marked well below par | 793 | 3% | 1,759 | 7% |
| - replaced by equity | 22 | 0.1% | 21 | 0.1% |
| Unresolved | 1,304 | 5% | 1,905 | 7% |
| - mark between the cutoffs, or none | 753 | 3% | 1,394 | 5% |
| - BDC did not file the next quarter | 551 | 2% | 511 | 2% |
| **All** | 26,357 | | 26,357 | |

"Another BDC still holds the borrower" is the sponsor's rule as written. It is broad: in 8,409
exits the other BDC was already lending before, so the loan may simply have been repaid while the
borrower's other loans continue. Counting only exits where another BDC started a new loan that
quarter, refinanced would fall to 6,432 (24%), and the rest would be repaid, impaired or
unresolved by their marks.

Two filters guard against filing artifacts in the term changes. Both were added after looking at
examples, and both are the same at either cutoff. A spread step-up counts only if the all-in rate
rose with it (by the step less 75 bp of base-rate movement), because a relabel from prime to SOFR
raises the reported spread by about three points while the all-in rate falls. A write-down counts
only on a loan already marked at least that far below its cost, which is what a realized loss
looks like; a revolver paid down at par also cuts cost while par (the commitment) stays.

## 3. Which signs are kept (`sign_selection.csv`)

Each sign is added alone to the baseline (mark and its change) and kept if it adds at least half
a point of out-of-sample ROC-AUC on the development quarters (signals 2024Q2-2025Q2, 369 events).
The rule was set on 2026-11-13 and applied unchanged on 2026-12-03, when the outcome became
non-accrual alone.

| Model | ROC-AUC | Gain over the baseline [95% CI] | Kept |
|---|---|---|---|
| Baseline: mark and its change | 0.803 | | |
| + PIK switch in the past year (added 2026-11-23) | 0.817 | +0.014 [0.002, 0.028] | **yes** |
| + fall over the past year | 0.810 | +0.007 [-0.0004, 0.016] | **yes** |
| + PIK switch this quarter | 0.807 | +0.004 [-0.003, 0.016] | no |
| + valuation gap | 0.807 | +0.004 [-0.008, 0.016] | no |
| + crowding | 0.802 | -0.001 [-0.006, 0.004] | no |
| Scorecard: the two kept signs | 0.821 | +0.018 [0.006, 0.033] | |

- **Only the past-year PIK switch's gain clears zero.** The fall over the past year passes the
  half point (+0.0068) with an interval that just reaches below zero. The PIK switch this quarter
  (+0.0044) and the valuation gap (+0.0037) fall just short.
- **Why not this quarter's PIK switch:** for non-accrual an earlier switch says more than a new
  one. A switch still counts from the next quarter on, through the past-year sign.
- **PR-AUC, reported beside the rule, does not separate the five:** every gain is within ±0.01
  and every interval includes zero (+0.003 for the past-year PIK switch, +0.003 for the fall over
  the past year, +0.004 for the PIK switch this quarter, -0.008 for the valuation gap, -0.003 for
  crowding).
- **The choice among the near misses is fragile.** With duplicate names merged ("Duplicate
  names"), the past-year PIK switch still passes (+0.017), but the fall over the past year does
  not (+0.003), and the PIK switch this quarter (+0.007) and the valuation gap (+0.006) do. The
  published choice is kept; test ROC-AUC is 0.846 to 0.851 with any one of these three added or
  dropped (`robustness_summary.csv`).
- The mark alone scores 0.800, just below the baseline. It stays because the sponsor's baseline
  is the mark and its recent change; in the full model the fall this quarter is significant
  (p < 0.001).

**Each sign alone** (`event_rates_by_bucket.csv`, `event_rate_by_predictor.png`): the event rate
within two quarters by bucket of each sign, the four kept and the three dropped, with
borrower-resampled 95% intervals. `predictor_summary.csv` gives each candidate's spread (missing
share, mean, 10th, 50th and 90th percentiles) on the labelled rows, overall and by outcome.

**Interactions were tested and left out** (rerun on 2026-12-03 for this outcome). Each of the six
pairwise interactions of the four signs was added to the scorecard and judged by the same rule on
the same quarters. Every one lowers ROC-AUC: the best by 0.0005 (the past-year PIK switch times
the mark, or times the fall this quarter), the worst by 0.0068 (the two falls), and all six
together by 0.005 [-0.0005, 0.011]. The signs overlap, so a product of two adds noise, not
information.

**Weighting recent quarters more was tested and left out** (`config.HALF_LIFE`, rerun on
2026-12-03). Each fit weighted its training quarters by 0.5 ^ (age / half-life), for half-lives
of 8, 4 and 2 quarters, judged by the same rule on the same quarters. None helps: ROC-AUC changes
by -0.0002 to -0.0006 on the development quarters and by less than 0.001 in the two quarters
after. Nor does it bring the predicted level closer to the realized one: realized ÷ predicted
moves from 0.99 to 0.98 on the development quarters and from 1.03 to 1.05 in 2025Q3-Q4 (half-life
2).

**The fitted scorecard** (`coefficients.csv`, spec "scorecard"; `odds_ratios.png`). This fit
uses all 45,365 labelled borrower-quarters with outcomes through 2026Q2 (7,712 borrowers, 776
events). Coefficients are per point of par (0.01 of the mark), so they read directly off a
schedule. The CSV reports them per 10 points (the mark) and per 5 points (the two falls); divide
by 10 and by 5. Standard errors are clustered by borrower. The mark and the falls are capped
(Method).

| Term | Coefficient | SE | z | p | Odds ratio |
|---|---|---|---|---|---|
| Intercept | 5.23 | 0.84 | 6.2 | <0.001 | |
| Mark, per point of par | -0.102 | 0.009 | -11.8 | <0.001 | 0.90 |
| Fall in the mark this quarter, per point (a fall is positive) | 0.056 | 0.010 | 5.8 | <0.001 | 1.06 |
| Fall over the past year, per point | 0.051 | 0.014 | 3.6 | <0.001 | 1.05 |
| Switched to PIK in the three quarters before (0/1) | 1.14 | 0.14 | 8.2 | <0.001 | 3.12 |

McFadden pseudo R² 0.21; on the rows it was fitted on, ROC-AUC 0.832 [0.805, 0.858] and PR-AUC
0.196 [0.167, 0.228] (borrower resamples, the fit held fixed). Per 10 points lower the mark
multiplies the odds by 2.77 (= 1 / 0.361), per 5 points of fall this quarter by 1.32 and per 5
points of fall over the year by 1.29. A past-year PIK switch counts as much as a mark 11 points
lower (1.138 / 0.1018). At par with no other sign, the chance of an event is about 0.7%. The
30-second table rounds these. The three-sign model without the past-year PIK switch is the
robustness row of that name: test ROC-AUC 0.838.

**Multicollinearity** (`predictor_correlations.csv`, `predictor_correlations.png`). On the same
rows, capped as in the fit, no VIF exceeds 1.75 (mark 1.71, fall this quarter 1.28, fall over the
past year 1.75, past-year PIK switch 1.03); the strongest correlation is the mark with the fall
over the past year (-0.62), then the two falls (+0.43) and the mark with the fall this quarter
(-0.41); the PIK sign correlates -0.15 to +0.15 with the others. The quarter's fall moves with the
other signs, not its precision: its standard error stays at 0.009-0.010 per point in every fit,
while its coefficient is 0.077 in the baseline, 0.046 once the fall over the past year is added
(that window contains this quarter's fall) and 0.056 in the scorecard.

## 4. Out-of-sample performance (`oos_performance.csv`, `oos_score_deciles.png`)

Fitted once on outcomes through 2025Q4 (signals up to 2025Q2, 35,142 rows, 586 events); tested
on the 5,162 borrowers accruing in 2025Q4, of which 87 entered non-accrual in 2026Q1-Q2.

| Model | ROC-AUC [95% CI] | PR-AUC [95% CI] | Events caught in the riskiest 10% | in the riskiest 20% |
|---|---|---|---|---|
| **Scorecard** | **0.845 [0.78, 0.89]** | **0.205 [0.14, 0.30]** | **61 of 87** | **69 of 87** |
| Mark and its change | 0.848 [0.79, 0.90] | 0.172 [0.12, 0.25] | 61 of 87 | 68 of 87 |
| Mark alone (the benchmark) | 0.838 [0.78, 0.89] | 0.154 [0.11, 0.22] | 59 of 87 | 67 of 87 |
| Random ranking | 0.50 | 0.017 (the event rate) | 9 of 87 | 17 of 87 |

PR-AUC scores only how well events are found; its random baseline is the event rate, not 0.5. The
scorecard's 0.20 is about 12 times random.

**The scorecard against the mark alone** (`oos_benchmarks.csv`, `oos_capture.csv`; paired 95%
intervals, 500 borrower resamples). The mark alone is a logistic regression on the mark level,
fitted and scored exactly as the scorecard is, so the gain is what the other three signs add:

| Window | Events | ROC-AUC gain | PR-AUC gain | Riskiest 20%, extra share of events |
|---|---|---|---|---|
| Test (2025Q4) | 87 | +0.007 [-0.005, 0.020] | **+0.050 [0.015, 0.110]** | +2.3 pts [-2.3, 7.1] |
| Development (5 quarters, rolling) | 369 | **+0.021 [0.006, 0.039]** | **+0.031 [0.011, 0.058]** | +2.4 pts [-0.8, 5.7] |
| After development (2025Q3-Q4, rolling) | 190 | +0.011 [-0.002, 0.026] | **+0.043 [0.015, 0.086]** | **+3.7 pts [1.0, 7.4]** |
| All seven quarters (rolling) | 559 | **+0.018 [0.005, 0.032]** | **+0.035 [0.018, 0.056]** | **+2.9 pts [0.2, 5.5]** |

Across all seven quarters the scorecard scores 0.827 and the mark alone 0.809. Five of the seven
chose the signs.

**Quarter by quarter** (each scored by a fit on the windows closed by then), the ROC-AUC gain over
the mark alone is +0.026, -0.008, +0.021, +0.050, +0.036 in the five development quarters, then
+0.015 (2025Q3) and +0.007 (2025Q4, the test): ahead in six of seven, by less in the latest two.
With 87 events the test's gain interval is about ±0.013 wide, so one quarter cannot confirm a gain
this small; the seven quarters together can.

**By timing of the event** (`oos_auc_by_event.csv`). Each row ranks one kind of event against the
5,075 borrowers of the test quarter with no event, the other events left out:

| Events (test, 2025Q4) | Events | Scorecard | Mark alone | Gain [95% CI] |
|---|---|---|---|---|
| All | 87 | 0.845 | 0.838 | +0.007 [-0.005, 0.020] |
| First at t + 1 | 47 | 0.859 | 0.859 | +0.001 [-0.011, 0.013] |
| First at t + 2 (none at t + 1) | 40 | 0.827 | 0.814 | +0.014 [-0.009, 0.041] |

- **Events two quarters ahead are harder to find,** for both models (0.83 against 0.86 at t + 1),
  and that is where the scorecard's gain is: +0.014 [-0.009, 0.041] on the test, +0.021 [0.007,
  0.039] over all seven quarters (+0.014 [0.002, 0.032] at t + 1).

| Score decile | Realized event rate [95% CI] | Predicted | Realized ÷ predicted [95% CI] |
|---|---|---|---|
| 10 (riskiest) | 11.8% [9.1, 14.3] | 11.6% | 1.02 [0.80, 1.27] |
| 9 | 1.6% [0.6, 2.5] | 1.5% | 1.04 [0.39, 1.71] |
| 1-8 | 0.4% | 0.7% | 0.59 [0.33, 0.85] |
| All | 1.7% [1.4, 2.1] | 1.9% | **0.89 [0.71, 1.05]** |

Realized ÷ predicted is 1 when the model predicts the right number of events; its interval, like
the others, resamples borrowers with the predictions held fixed. `oos_deciles.csv` gives every
decile, for the scorecard and the mark alone.

- **The scorecard is a systematic ranking, and the mark does most of the work.** On the test it
  beats the mark alone by 0.007 [-0.005, 0.020], and the mark and its change scores 0.003
  [-0.008, 0.014] above it. Its gain is clear in PR-AUC (+0.050 [0.015, 0.110]: the events it
  ranks high sit nearer the top), on the five development quarters (+0.021 [0.006, 0.039]) and
  over all seven quarters (+0.018 [0.005, 0.032]).
- **Watch lists against the mark alone** (`oos_capture.csv`, `oos_list_disagreement.csv`; charts
  `oos_capture_gap.png` and `oos_list_disagreement.png`): on the
  riskiest 20% the scorecard catches 69 events against 67 on the test and 282 against 273 on the
  development quarters. The two 20% lists share 827 of their 1,032 names in the test. Where they
  differ, the scorecard's own picks have more events, but in one quarter too few to tell: 3
  against 1 among 205 names each. Over all seven quarters it is 2.1% against 0.9% (+1.2 points
  [0.1, 2.2]).
- **Calibration: right at the top, high below.** The model expected 98 events and 87 happened
  (0.89 [0.71, 1.05]). The riskiest tenth (1.02) and the ninth decile (1.04) are on target; the
  bottom eight had 0.59 of the predicted events. Use the ranking first.
- **The risk sits in the top tenth:** 70% of the events, at a 12% event rate against 1.6% in the
  ninth decile and 0.4% below. The mark alone predicts too few there: 9.2% against 11.4% realized
  in its riskiest tenth.
- **No overfitting:** ROC-AUC is 0.832 on the rows the test model was fitted on and 0.845 on the
  test, and 0.78 to 0.84 in each of seven quarters scored one at a time, each by a model refitted
  on the windows closed by then (`rolling_by_quarter.csv`, `rolling_auc_by_quarter.png`).
- **Calibration moves around without a trend:** in those seven quarters realized ÷ predicted runs
  from 0.88 (2025Q1) to 1.20 (2025Q3, [1.00, 1.40]); it is 0.89 [0.71, 1.05] in the test quarter
  (`rolling_by_quarter.csv`). Weighting recent quarters more does not help (section 3).
- **Each watch list's share of events caught,** for the scorecard and the mark alone, with
  intervals, is in `oos_capture.csv`. In the test quarter the riskiest 5% catch 54% [42, 64]
  against 53% [41, 63] (+1.1 points [-3.9, 5.9]), the riskiest 10% 70% [60, 78] against 68% [57,
  78] (+2.3 [-4.1, 8.7]) and the riskiest 20% 79% [70, 87] against 77% [67, 85] (+2.3 [-2.3,
  7.1]). `oos_score_deciles.png` sets the two side by side by score decile.

**Every borrower of the test quarter, labelled or not** (`oos_ranks_by_outcome.csv`). The test
scores the 5,162 labelled borrowers, 88% of the 5,838 accruing in 2025Q4. Ranking all of them:

| What happened next | Borrowers | In the riskiest tenth | In the riskiest fifth | ROC-AUC against "no event" |
|---|---|---|---|---|
| Credit event: non-accrual | 87 | **61 (70%)** | 69 (79%) | **0.84** |
| No credit event | 5,075 | 453 (9%) | 981 (19%) | |
| Left the books: impaired | 21 | **21 (100%)** | 21 (100%) | 0.99 |
| Left the books: unresolved | 112 | 33 (29%) | 54 (48%) | 0.64 |
| Left the books: repaid | 470 | 8 (2%) | 30 (6%) | 0.36 |
| Status unknown | 73 | 7 (10%) | 12 (16%) | 0.40 |

- **Unresolved exits rank between repaid and impaired,** as a mix of the two would.
- **Impaired exits are found because their marks are low** (weakness 5).

**Robustness** (`robustness_summary.csv`; each variant's coefficients in
`robustness_coefficients.csv`). Other signs: test ROC-AUC 0.838 to 0.852 across variants (0.838
without the past-year PIK switch or with the market-adjusted mark, 0.852 with borrower size
added), and 0.87 on the 30 events among borrowers with 2+ lender families. Other outcomes,
labelled as such, with the same signs refitted on each: first-ever non-accrual 0.844 on 79 events; non-accrual entered by a lender that reported the
borrower accruing at t 0.844 on 86; non-accrual or a lender's concession (the outcome from
2026-11-16 to 2026-12-03) 0.748 on 283 events, or 0.753 with the five signs the rule kept for it;
non-accrual or any of the five term changes 0.580 on 808 events.

**Longer horizons: three and four quarters** (run once on 2026-12-06, outside the repo; scripts,
tables and logs in `ORIE 5220/miscellaneous/horizon_check_2026-12-06/`; the final report's
Section 7.8 and Table A7). The scorecard was refitted, with the same four signs and caps, to
non-accrual within 3 and within 4 quarters (`config.HORIZON` = 3 or 4). Each quarter is scored by a
fit on the windows closed by then and compared with the mark alone, fitted the same way. Signs and
sample are identical at every horizon, and the outcomes nest. Only 2024Q4-2025Q2 can be scored by
all three windows:

| Non-accrual within | Events | Scorecard | Mark alone | Gain [95% CI] | Riskiest 10% catches | Event rate in riskiest 10% |
|---|---|---|---|---|---|---|
| 2 quarters | 231 | 0.832 | 0.799 | +0.032 [0.010, 0.062] | 62% | 10% |
| 3 quarters | 356 | 0.826 | 0.791 | +0.034 [0.013, 0.060] | 60% | 16% |
| 4 quarters | 477 | 0.813 | 0.786 | +0.027 [0.009, 0.046] | 55% | 21% |

- **The ranking holds at 3 and 4 quarters,** and the gain over the mark alone stays about +0.03
  (PR-AUC +0.03 to +0.04). In the latest quarter each window can score, the gain is +0.018
  [-0.003, 0.040] at 3 quarters (2025Q3 borrowers, 142 events) and +0.026 [0.003, 0.053] at 4
  (2025Q2, 174 events). These quarters flatter every horizon (the 2-quarter gain is +0.032 there,
  against +0.007 in the test), so compare the rows with each other, not with the test. Over all
  the quarters each window can score, the gain looks larger at 3 and 4 quarters (+0.028, +0.027)
  than at 2 (+0.018) only because the longer windows cannot score 2025Q3-Q4.
- **The warning reaches about three quarters ahead.** In the 4-quarter run, by the quarter of the
  first flag: t + 1 +0.028 [0.002, 0.060] (107 events), t + 2 +0.042 [0.013, 0.077] (124), t + 3
  +0.033 [0.008, 0.065] (125) and t + 4 +0.005 [-0.022, 0.031] (121; 0.773 against 0.767). In the
  3-quarter run, events first flagged at t + 3 give 0.799 against 0.758, +0.040 [0.016, 0.066].
- **No separate scorecard is needed to rank.** The 2-quarter scorecard, as it stood each quarter,
  ranks the 3- and 4-quarter outcomes within 0.002 of the refits, but its probabilities run low
  for them (realized ÷ predicted 1.6 at 3 quarters and 2.2 at 4; the refits 0.98 to 1.01).
- **The sign rule keeps all four signs at every horizon.** It would also keep the PIK switch this
  quarter at 3 quarters (+0.006) and at 4 (+0.013 [0.003, 0.026], the only one of these with an
  interval above zero), and the valuation gap at 3 (+0.007). Nothing was changed.
- **Thin and not blind:** 3 scored quarters at 4 quarters and 5 at 3, against 7 at 2, and the signs
  were chosen on the 2-quarter outcome in overlapping quarters. Fewer borrowers get a label (88% at
  2 quarters, 83% at 3, 78% at 4), because more leave the books before a longer window closes.

## 5. The scorecard for 2026Q2

**The delivered list** (`scorecard_2026Q2_companies.csv`) ranks the 5,544 companies accruing in
2026Q2, each once, with their probability, the signs behind it and their other names. Duplicate
names are merged first ("Duplicate names" below), and the same four signs are refitted on the
merged data (41,766 rows, 742 events). About 107 non-accruals are expected in 2026Q3-Q4, 62 of
them in the riskiest tenth (554 companies, $52.4bn of $459.8bn). At the top: Mark Andy (66%:
marked at 62, down 7 points this quarter and 28 over the year, with a PIK switch in the three
quarters before). This list itself is scored once 2026Q4 is filed.

**Before the merge** (`scorecard_2026Q2.csv`): 6,267 names, about 123 events expected, 74 of them in
the riskiest tenth. Use the delivered list instead: 738 of these names repeat a company already on
the list, and 22 belong to a company already on non-accrual.

**The blind test is scored now** (`blind_test_2026Q1_scores.csv`). Every borrower accruing in
2026Q1 (6,082) is ranked with today's coefficients: a fit on outcomes through 2026Q1, all of them
filed, so the coefficients cannot change when 2026Q3 arrives. These borrowers' windows (2026Q2-Q3)
close only when 2026Q3 is loaded. Once it is, a rerun scores these saved probabilities against
their events (`reserved_test_2026Q3.csv`), and stops if a refit no longer reproduces them. The
scores were saved again on 2026-12-03 for the non-accrual outcome.

**The case studies, ranked as they could have been at the time** (`case_study_ranks.csv`). Each
quarter's scorecard, fitted on the windows closed by then, ranks every accruing borrower; the
file gives each case borrower's rank beside its rank by the mark alone, and whether it switched to
PIK that quarter. Medallia, on non-accrual from 2026Q1, was in the riskiest 12% in 2024Q4 (588th
of 4,852), the riskiest 2.4% in 2025Q1 (123rd of 5,167, after a PIK switch in 2024Q4) and 47th of
5,838 in 2025Q4; by the mark alone it was in the riskiest 9%, 5% and 2%. A switch counts from the
next quarter on, so its 2024Q4 switch first shows in 2025Q1. First Brands Group, which collapsed
in 2025Q3 with no PIK switch and no non-accrual before, was 737th of 5,404 (the riskiest 14%) in
2025Q2 (the riskiest 10% by the mark alone): a sudden event, missed. Ranks up to 2025Q2 come from
the quarters that chose the signs.

## Duplicate names (`borrower_aliases.csv`, `duplicate_check.csv`)

Lenders name one company in different ways: a brand (Fortra), a former name (HelpSystems), an
acquisition vehicle (HS Purchaser), or the brand and the legal name together, as Apollo's BDCs
often do (Box Partners BP Purchaser). The label review kept names apart unless the text proved
they were one company, so of the 14,649 borrower names with funded debt, **3,080 (21%) are extra
names** for 2,021 companies. Because the model treats each name as a borrower, the list before the
merge repeats companies (738 of its 6,267 names, and 80 of the 626 in its riskiest tenth;
HelpSystems is 35th, 36th, 42nd and 92nd under four names, and 47th merged) and ranks 22 names of
companies that another lender already has on non-accrual under another name, including three of
the first eight: Signature Brands (4th), RQM+ (6th) and SEKO (8th). Elsewhere, with the names
merged:

- **Outcomes change a little.** 2 of the 87 test events repeat another name of the same company,
  and 10 companies in the test have an event under one name but not under another. 1,500 of the
  5,395 exits (28%) are companies still held under another name; exits have no label, so none was
  used as a 0. The exit split barely moves: 74.8% repaid, 4.2% impaired and 21.0% unresolved,
  against 75.3%, 3.9% and 20.8%.
- **Crowding is too low:** borrowers with two or more lender families carry 58% and 69% of debt
  in 2023Q1 and 2026Q2 with the names merged, against 49% and 61%; the rise is about the same.
  With six or more families it is 14% and 25%, against 9% and 19%, so that share no longer
  doubles.
- **BDC exposure is too low, and one of its trends is wrong** (docs/12). In 2026Q2, 31% of BDCs
  have over 20% of their portfolio in flagged borrowers with the names merged, the highest in the
  sample, against 23%. The share with over 5% in one flagged borrower is 12% in 2024Q1 and 11% in
  2026Q2, so it has not grown (9% and 11% unmerged).
- **The index, disagreement and PIK barely change.** The index's correlation with the CDLI is
  94.4% instead of 94.6%, and its tracking error 0.42% instead of 0.41%. From 2025Q4 to 2026Q2 the
  90th-percentile gap by debt rises from 4.0 to 6.8 cents (3.5 to 6.3 unmerged); from 2023Q1 to
  2026Q2 borrowers paying over half in kind rise from 3.2% to 4.7% (3.1% to 4.5%).
- **Two case studies had wrong lender facts.** First Brands left out Great Elm ($23M, filed as
  "First Brands, Inc."): in 2025Q2, 16 BDCs from 15 families held $251M, not 15, 14 and $228M. For
  WebPT, a change of name made Ares's subordinated loan look like a new $79M position (docs/13).
  The ranks in `case_study_ranks.csv` use each borrower's own name.

**How names were matched.** `src/9_prediction/borrower_aliases.csv` has one row per extra name,
with its company and its strongest match. Names alone never merge two borrowers: the loans must
match too, apart from the last row.

| `match` | Rule | Extra names |
|---|---|---|
| same loan | Similar names or initials, or one name written in the other's filing text. In the quarters both report: the same maturity date and spread (within 1 bp) in at least a quarter of them, or the same date and a spread within 50 bp (filers add credit adjustments of 10-43 bp) in at least half. Typical marks within 6 points | 2,426 |
| loan carried over | One BDC's loan ends under one name and continues under the other within two quarters: same maturity date, spread within 1 bp, par within 3% | 317 |
| same loan to the month | Near-identical names, or one inside the other, and a maturity within 31 days (some filers give only the month) in at least half of the quarters both report | 238 |
| different name, same loan | Found without names, from two or more shared maturities, a shared low mark, or the same interest rate in several quarters, then reviewed one by one | 91 |
| checked by hand | Confirmed from the filing text, a lender's own rename or public sources (TMK Hawk Parent is TriMark) | 8 |

Every pair with weaker evidence was read by hand, as was every group with several names on the
2026Q2 list at the time; a random sample of 80 of the other pairs had no errors. Not merged: CLOs
and securitizations, vehicles that differ only by a number (unless they clearly share one loan),
CoreWeave's separate borrowing vehicles, owners and lenders used as labels (KKR, Blackstone), and
look-alikes (Comprehensive EyeCare Partners and EyeCare Partners). **It is a lower bound:** a
company that lenders name differently and whose loans could not be matched stays split. Candle
Media (199th) may be one: its loan terms match those of Aventine Holdings, which is on
non-accrual, but public sources did not confirm it, so the two stay apart.

**How much it matters to the model** (`duplicate_check.csv`, from `run_company_list.py --check`):

| | Names (published) | Names merged |
|---|---|---|
| Test: borrowers, events | 5,162, 87 | 4,708, 83 |
| Test ROC-AUC: scorecard, mark alone | 0.845, 0.838 | 0.837, 0.836 |
| Gain over the mark, test | +0.007 [−0.005, 0.020] | +0.001 [−0.007, 0.012] |
| Gain over the mark, all seven quarters | +0.018 [0.005, 0.032] | +0.019 [0.006, 0.036] |
| Gain on events first seen at t + 2, test | +0.014 [−0.009, 0.041] | +0.004 [−0.012, 0.021] |
| Share of events in the riskiest fifth: scorecard, mark alone | 79.3%, 77.0% | 77.1%, 75.9% |
| Gain in the riskiest fifth, points | +2.3 [−2.3, 7.1] | +1.2 [−3.3, 5.8] |
| Realized / predicted events | 0.89 | 0.91 |
| Signs kept by the rule | fall over the past year, past-year PIK switch | PIK switch this quarter, valuation gap, past-year PIK switch |
| Odds ratio: past-year PIK switch | 3.12 | 2.98 |
| Odds ratios: mark 10 points higher, 5-point fall this quarter, 5-point fall over the year | 0.36, 1.32, 1.29 | 0.36, 1.29, 1.28 |

**The model is nearly the same; the choice of signs is not.** Refitted on the merged data, no
coefficient moves by more than half of its standard error (the largest, the fall this quarter, by
0.50), and all stay inside their published 95% intervals. Scoring the merged companies with the
published coefficients keeps 9 of the top ten and 99% of the riskiest tenth, so the list changed
because of the merge, not the refit. The results hold in direction, but the sign rule keeps a
different set on the merged data: the past-year PIK switch passes either way, while the three
signs near the half-point line swap places (section 3). The criteria were written down before any
of this was run, though the list of names grew afterwards as the checks found more: fix the data if
repeats were 5% or more of the riskiest tenth or of the test events, or if a headline result moved
by 0.005 ROC-AUC or crossed a significance line. Repeats are 13% of the riskiest tenth and 2% of
the test events, and the test gain moves by 0.006, so the list is fixed.

**What uses the merged names, and what does not:**

- **The delivered list does,** with the same four signs, caps and logistic regression refitted on
  the merged data. By 2026Q2 everything used to match the names was public.
- **The published test and the saved blind-test scores do not.** The names were matched using
  filings from every quarter, including the test window, so the merged test shows how sensitive the
  results are; it does not replace the test. `run_model.py`, its saved fit and its results use the
  names as filed.
- **The blind test should run on the saved scores first.** It stops if a refit no longer reproduces
  them, and merging would change the fit. Afterwards, merge the names in the dataset and rerun
  everything, including the index, the warning signs and the case studies.

## Weaknesses and limitations

The first five matter most; each says how to read the result and what would settle it.

1. **The gain over the mark is small, and not clear in the test.** On the test 0.845 against
   0.838 for the mark alone, +0.007 [-0.005, 0.020]; +0.001 with duplicate names merged. On the
   development quarters it is +0.021 [0.006, 0.039] and over all seven quarters +0.018 [0.005,
   0.032]. Lenders mark a borrower down for about a year before non-accrual, so the scorecard is a
   systematic ranking in which the mark does most of the work and PIK history adds a little:
   clearly in PR-AUC (+0.050 [0.015, 0.110]) and over seven quarters, not in one quarter's
   ROC-AUC. *Settled by* more quarters: the blind test and the list's own check add two.
2. **The choice of signs is fragile.** Only the past-year PIK switch clearly adds. The fall over
   the past year passed the half-point rule by little (+0.0068, with an interval reaching
   -0.0004), and the PIK switch this quarter (+0.0044) and the valuation gap (+0.0037) fell just
   short; with duplicate names merged these three swap places (section 3). The test barely depends
   on it: ROC-AUC 0.846 to 0.851 with any one of the three added or dropped. PIK history is the one
   robust addition.
3. **No blind test in the data used.** Each of these choices was made after a version of the
   2025Q4 test had been seen:
   - 2026-11-13: the rule for keeping signs and the caps, after a test on non-accrual alone;
   - 2026-11-16: the outcome widened to non-accrual or a concession, after that test gave 0.81;
   - 2026-11-18: the split moved from development up to 2025Q1 and a 2025Q3 test to development
     up to 2025Q2 and a 2025Q4 test, after 2025Q4 had been seen in the rolling check;
   - 2026-11-23: the past-year PIK switch added as a candidate, then the PIK clean-up and a check
     of recency weighting;
   - 2026-12-02: impaired exits counted as events, tested and not kept (no real gain);
   - 2026-12-03: the outcome back to non-accrual alone, when its test result was already known
     from a robustness row (0.85 with the five signs then kept). The rule and the caps were
     applied unchanged, on the development quarters only, to the same five candidates.

   With the data held at 2023Q1-2026Q2 there is no other test, so this is an out-of-sample test by
   time, not a blind one. *Settled by* the 2026Q3 test (section 5): a rerun with 2026Q3 loaded
   scores the borrowers of 2026Q1 on their events in 2026Q2-Q3, and nothing in the model should
   change after that run.
4. **Probabilities run high below the top.** In the test quarter the total is 11% high (0.89
   [0.71, 1.05]). The riskiest tenth (1.02) and the ninth decile (1.04) are on target, but the
   bottom eight had 0.59 of the predicted events (section 4). Use deciles and ranks, not
   probabilities.
5. **Impaired exits are not evidence.** All 21 impaired exits of the test quarter fall in the
   riskiest tenth, but an exit is impaired because its last mark was low, and a low mark is the
   main sign, so they do not validate the scorecard.

Further limitations:

- **Sudden events are missed:** 26 of the 87 test events were outside the riskiest tenth. First
  Brands, a case study, is one.
- **Few events:** 776 borrower-quarters from 447 entries into non-accrual in 11 windows; 369 on
  the development quarters that chose the signs, 87 in the test.
- **A lender's concession is not an event.** A PIK switch, swap or write-down counts only as a sign
  (the past-year PIK switch) or through a later non-accrual. 1,958 labelled borrower-quarters had a
  concession and no non-accrual.
- **The past-year PIK switch looks back less far at the start of the data,** which begins in
  2023Q1: signals of 2023Q2-Q4 see one or two earlier quarters, not three. Every fit includes
  these quarters.
- **Longer horizons rest on few quarters:** the scorecard is fitted and tested at two quarters.
  Three- and four-quarter windows were run once, outside the repo (section 4, "Longer horizons"):
  the ranking holds, but on only 5 and 3 scored quarters, and a full year ahead the scorecard adds
  nothing to the mark.
- **Losses at exit are not in the outcome:** a loan sold or written off leaves the schedule
  without a recovery figure. It is counted as an impaired exit when it left marked well below par
  (208 exits, 408 at the second cutoff; section 2).
- **Term changes are inferred,** from loans the matcher links across quarters. A change that the
  matcher reads as a new loan counts as a refinancing instead.
- **Non-accrual is missing** where filings report it only in HTML, and understated for some BDCs.

## 6. Look-ahead check (`scripts/check_look_ahead.py`, `look_ahead_check.csv`)

The check cuts `FINAL_DATASET.csv` after a quarter T, rebuilds the whole panel from it as if the
data ended there, and compares it with the panel built from all the data. Nothing known at T may
change when later quarters are added. The cuts are the end of development and the test quarter
(`config.TRAIN_END` and `config.TEST_QS`: 2025Q2 and 2025Q4). Run on 2026-12-03, with the
non-accrual outcome; all 52 comparisons are identical:

| Cut after | Signs (the four kept and the three dropped), sample flags, non-accrual status at quarters <= T | Outcomes of windows closed by T | Scorecard scores for T |
|---|---|---|---|
| 2025Q2 | 67,625 rows, all identical | 51,321 rows, all identical | 5,404 scores, identical |
| 2025Q4 | 85,333 rows, all identical | 67,625 rows, all identical | 5,838 scores, identical |

**Checked by reading the code:**

- Every sign looks back only (same-loan changes from t - 1 to t, the drawdown over t - 4 to t, a
  PIK switch against the previous filing, the past-year PIK switch over t - 3 to t - 1).
- The valuation gap and crowding use one quarter's filings.
- Non-accrual flags come from each filing's own footnotes.
- No value is filled in from another quarter.
- Each fit's scaler and weights are fitted on its training rows only.
- Each BDC has one filing per quarter, the original: no later amendment replaces it.
- The 25 BDCs that stopped filing stay in for the quarters they filed (no survivorship).

**Not covered by the check:**

- **Labels made once over all quarters.** Borrower names, seniority and sectors were labelled
  over all quarters before FINAL_DATASET, and the BDC-to-manager-family map is today's. These
  decide which rows are one borrower; they do not move a mark or a flag. The merged names of the
  delivered list also use every quarter ("Duplicate names").
- **Exits and debt-for-equity swaps settle late.** The chain linker bridges a gap of up to two
  missed filings, so whether a loan ended, or was replaced by equity, is known only two quarters
  later. Neither is a sign or a label.
- **Choices made after seeing the test** (weakness 3).

---

## Method

Code in `src/9_prediction/`, one job per file: `config.py` (constants), `features.py` (the signs and the
`FEATURES` registry of units, caps and buckets), `targets.py` (the outcomes: credit event, exits,
restructurings), `credit_events.py` (term changes and loan exits), `panel.py` (joins them, sample
rules, event and exit counts), `specs.py` (which signs go in which model), `frames.py` (the rows a
model sees), `models/` (one file per kind of model: `logit.py`, and `ranking.py`, equal-weighted
rankings that `run_model.py` does not run), `evaluation.py` (time splits and metrics),
`analysis.py` (tables) and `plots.py`. Outputs in `outputs/model/`.

- **Unit:** a borrower in a quarter, every BDC's loans pooled. Kept if it is not a CLO vehicle,
  has a mark on at least half its par, holds $1m+ of debt, and its loans were priced the quarter
  before (`sample_waterfall.csv` counts what each rule removes).
- **Outcome** (`y_event`): for a borrower accruing at t, 1 if at t + 1 or t + 2 any BDC flags its
  debt non-accrual; 0 if it is held and known accruing in both quarters; no label if it leaves
  every BDC's books before the window closes without an event, its status is unknown, or the
  window runs past the data. The concessions (`credit_events.CONCESSIONS`: PIK switch,
  debt-for-equity, write-down, at the primary cutoffs) and the other term changes are counted
  beside it; `y_na_or_concession`, the outcome from 2026-11-16 to 2026-12-03, and the other
  variants are robustness rows.
- **Exits and term changes:** section 2; the cutoffs and filters are constants at the top of
  `credit_events.py`.
- **Mark:** fair value / par (fair value / cost for debt without par), capped below at 70.
  **Change (fall this quarter):** on the same loans only, entered as a fall (`fall_1q`: a fall is
  positive, a rise negative, like the fall over the past year), capped at 20 points either way.
  **PIK switch in the past year:** 1 if the borrower had a PIK switch in any of the three quarters
  before t (a quarter it was not held, or its first quarter, counts as none). A PIK switch is a
  loan that paid cash starting to pay in kind, or its PIK rate rising with its share of the coupon
  up 10+ points; PIK back after one filing at zero with the coupon unchanged is not a switch
  (`pik_metrics.pik_switch_clean`). **Fall over the past year:** largest peak-to-trough fall of the
  same-loan mark over four quarters, capped at 20.
- **Tested and dropped:** the PIK switch this quarter, the valuation gap (highest minus lowest
  lender family's mark on the same loan), crowding (number of lender families), the six pairwise
  interactions of the four signs, and weighting recent quarters more (section 3).
- **Fit:** an unpenalized logistic regression; every training quarter weighs the same
  (`config.HALF_LIFE = None`; `models/logit.recency_weights` gives the tested alternative).
- **The caps make little difference to missed events** (`caps_comparison.csv`). Events outside
  each quarter's riskiest 5 / 10 / 20 / 30% of borrowers, capped against uncapped: test (87
  events) 40 / 26 / 18 / 15 against 41 / 30 / 18 / 14; development, rolling (369 events) 200 /
  140 / 87 / 71 against 199 / 151 / 86 / 73. Test ROC-AUC is 0.845 capped and 0.846 uncapped. The
  caps change 95 test borrowers (14 events) and hold the highest probability at 79% instead of
  98%.
- **Stages:** a quarter's window closes two quarters later, so each fit uses only windows closed
  before the quarter it scores. Choosing signs: rolling, each of signals 2024Q2-2025Q2 scored by
  a fit on the windows closed by then; the five rounds' predictions are pooled into one ROC-AUC
  per model. Test: fit on outcomes through 2025Q4, scored on the borrowers of 2025Q4 (events
  2026Q1-Q2); 2025Q3 is a gap, since its window overlaps the last fitted outcomes. Blind test (its
  events need 2026Q3): fit on outcomes through 2026Q1, scored on the borrowers of 2026Q1 (events
  2026Q2-Q3), the scores saved now. Scorecard: fit on outcomes through 2026Q2 (signals
  2023Q2-2025Q4), scored on the borrowers of 2026Q2.

  | Stage | Fitted on (signal quarters) | Rows fitted | Events fitted | Scored |
  |---|---|---|---|---|
  | Choosing signs, first round | 2023Q2-2023Q4 | 9,648 | 147 | borrowers of 2024Q2 |
  | Choosing signs, last round | 2023Q2-2024Q4 | 25,672 | 425 | borrowers of 2025Q2 |
  | Test | 2023Q2-2025Q2 | 35,142 | 586 | borrowers of 2025Q4 (5,162; 87 events) |
  | Scorecard | 2023Q2-2025Q4 | 45,365 | 776 | borrowers of 2026Q2 (6,267) |
- **Intervals:** borrower-resampled bootstrap for every performance measure and rate (AUC,
  recall, event rates), since a borrower appears in several quarters and one event can fall in
  two overlapping windows; borrower-clustered standard errors for coefficients.
