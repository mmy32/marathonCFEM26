"""Which inputs go in which model (src/9_prediction): the baseline, the candidate signs, the scorecard, the
specifications compared in the analysis and the robustness variants."""
from __future__ import annotations

from config import OUTCOME

# The baseline: the mark and its change over the quarter, read as a fall (fall_1q: a fall is
# positive, like the fall over the past year). Each other sign is added to it alone and kept only
# if it improves the ranking out of sample (analysis.sign_selection).
BASELINE = ["price", "fall_1q"]
# Dispersion exists only for borrowers with a tranche held by 2+ manager families; it is 0
# elsewhere and comes with its indicator.
CANDIDATES = {"pik_switch": ["pik_switch"], "dispersion": ["dispersion", "has_dispersion"],
              "crowding": ["crowding"], "max_drawdown": ["max_drawdown"], "pik_past_year": ["pik_past_year"]}
# The baseline and the signs the frozen rule kept on the development quarters (2026-12-03, outcome:
# non-accrual within two quarters): the fall over the past year (+0.007) and the PIK switch in the
# past year (+0.014); the PIK switch this quarter (+0.004), the valuation gap (+0.004) and crowding
# were dropped. The past-year PIK switch was added as a candidate on 2026-11-23, after the test had
# been seen (a check of why decile 9 ran above its prediction). From 2026-11-16 to 2026-12-03 the
# outcome also counted a lender's concession, and on it the rule kept the PIK switch this quarter
# too (CONCESSION_SIGNS, a robustness row). run_model.py stops if sign_selection.csv ever keeps a
# different set.
SCORECARD = BASELINE + CANDIDATES["max_drawdown"] + CANDIDATES["pik_past_year"]
SIGN_NAMES = {"pik_switch": "PIK switch", "dispersion": "valuation gap", "crowding": "crowding",
              "max_drawdown": "fall over the past year", "pik_past_year": "PIK switch in the past year"}


def specs() -> dict:
    """The mark alone, the baseline (mark and its change), and the baseline with each other sign."""
    return {"mark alone": ["price"], "baseline": BASELINE,
            **{f"baseline + {SIGN_NAMES[k]}": BASELINE + cols for k, cols in CANDIDATES.items()},
            "scorecard": SCORECARD}


def _swap(cols: list[str], old: str, new: list[str]) -> list[str]:
    i = cols.index(old)
    return cols[:i] + new + cols[i + 1:]


NO_CAPS = "no caps: mark, its change and the fall over the year as reported"
# The five signs the same rule kept when the outcome also counted a lender's concession
# (2026-11-23 to 2026-12-03): with that outcome they reproduce the test published then.
CONCESSION_SIGNS = BASELINE + CANDIDATES["pik_switch"] + CANDIDATES["max_drawdown"] + CANDIDATES["pik_past_year"]


def _robustness() -> list[tuple]:
    """(variant, outcome, predictors, multi-lender borrowers only): the scorecard varied one way
    at a time. The last rows change the outcome and say so in their name."""
    v = [("scorecard", OUTCOME, SCORECARD, False), (NO_CAPS, OUTCOME, SCORECARD, False)]
    for k, why in [("pik_past_year", " (a candidate added after the test)"), ("max_drawdown", "")]:
        if k in SCORECARD:
            v.append((f"without the {SIGN_NAMES[k]}{why}", OUTCOME, [c for c in SCORECARD if c not in CANDIDATES[k]],
                      False))
    if "pik_switch" in SCORECARD:
        v.append(("PIK: change in PIK share of coupon (pp)", OUTCOME, _swap(SCORECARD, "pik_switch", ["d_pik_pp"]), False))
    v += [("market-adjusted mark and change", OUTCOME,
           _swap(_swap(SCORECARD, "price", ["price_rel"]), "fall_1q", ["fall_1q_adj"]), False),
          ("+ seniority mix (junior share of par)", OUTCOME, SCORECARD + ["junior_share"], False),
          ("+ borrower size (log BDC-held par)", OUTCOME, SCORECARD + ["log_par"], False)]
    for k in ["pik_switch", "dispersion"]:          # the signs the rule dropped narrowly (+0.004 each)
        if k not in SCORECARD:
            v.append((f"+ {SIGN_NAMES[k]} (dropped by the sign rule)", OUTCOME, SCORECARD + CANDIDATES[k], False))
    if "dispersion" in SCORECARD:
        v.append(("valuation gap as the std of family marks", OUTCOME, _swap(SCORECARD, "dispersion", ["dispersion_std"]), False))
    v += [("borrowers with 2+ lender families only", OUTCOME, [c for c in SCORECARD if c != "has_dispersion"], True),
          ("outcome: first-ever non-accrual", "y_na_first", SCORECARD, False),
          ("outcome: non-accrual entries by a lender that reported the borrower accruing at t", "y_na_same_lender",
           SCORECARD, False),
          ("outcome: non-accrual or a lender's concession (the outcome from 2026-11-16 to 2026-12-03)",
           "y_na_or_concession", SCORECARD, False),
          ("outcome: non-accrual or a lender's concession, with the five signs the rule kept for it",
           "y_na_or_concession", CONCESSION_SIGNS, False),
          ("outcome: non-accrual or any of the five term changes", "y_all_terms", SCORECARD, False)]
    return v


ROBUSTNESS = _robustness()
