"""The final report's chart of the early-warning model (src/7_prediction): the event rate by bucket of
each candidate variable, in the style of src/6_risk_monitor/charts.py. The model's other results are
tables in outputs/model/; the final presentation's charts are drawn by scripts/run_presentation_charts.py.
The event throughout is the model's one outcome (config.OUTCOME)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from charts import BLUE, INK, MUTED, SURFACE, _style
from specs import SCORECARD

NAMES = {"price": "Mark level (FV / PAR)", "fall_1q": "Fall in the mark this quarter",
         "max_drawdown": "Fall in the mark over the past year", "pik_switch": "PIK switch",
         "pik_past_year": "PIK switch in the past year", "dispersion": "Valuation gap", "crowding": "Crowding"}
NAMES = {k: v if k in SCORECARD else v + " (tested, not kept)" for k, v in NAMES.items()}
SHORT = {"single lender": "1 lender", "under 0.5": "< 0.5", "over 5": "> 5", "under 1": "< 1",
         "over 10": "> 10"}     # bucket labels that fit under a bar
XLABELS = {"price": "Mark, cents per dollar of par", "fall_1q": "Same loans, points of par (a fall is positive)",
           "max_drawdown": "Largest fall over four quarters, same loans, points", "pik_switch": "",
           "pik_past_year": "A switch in any of the three quarters before t",
           "dispersion": "Highest minus lowest lender family's mark, points", "crowding": "Manager families lending"}


def _title(fig, title: str, subtitle: str | None = None):
    fig.text(0.02, 0.97, title, ha="left", va="top", fontsize=13, color=INK, weight="bold")
    if subtitle:
        fig.text(0.02, 0.915, subtitle, ha="left", va="top", fontsize=9, color=MUTED)


def _rate_bars(ax, x, rate, lo, hi, color=BLUE, width=0.62):
    """Bars of a rate in % with its 95% interval as a whisker."""
    ax.bar(x, rate * 100, width=width, color=color, edgecolor=SURFACE, linewidth=2, zorder=3)
    ax.vlines(x, lo * 100, hi * 100, color=INK, linewidth=1, zorder=4)


def event_rate_by_predictor(t: pd.DataFrame, path, window: str):
    """Event rate within two quarters by bucket of each sign, with borrower-resampled 95% intervals."""
    base = t["base_rate"].iloc[0] * 100
    fig, axes = plt.subplots(2, 4, figsize=(18, 7.4), facecolor=SURFACE)
    for ax in axes.ravel()[len(NAMES):]:
        ax.set_visible(False)
    for ax, col in zip(axes.ravel(), NAMES):
        d = t[t["predictor"] == col]
        _style(ax, NAMES[col], "Event rate within two quarters (%)")
        x = np.arange(len(d))
        _rate_bars(ax, x, d["rate"], d["rate_ci_low"], d["rate_ci_high"])
        ax.axhline(base, color=MUTED, linewidth=1, linestyle=(0, (4, 3)), zorder=2)
        top = max(d["rate_ci_high"].max() * 100, base)
        for xi, (r, hi) in enumerate(zip(d["rate"], d["rate_ci_high"])):
            ax.text(xi, hi * 100 + top * 0.03, f"{r * 100:.1f}%", ha="center", va="bottom", fontsize=8.5, color=INK,
                    zorder=5)
        ax.set_xticks(x, [f"{SHORT.get(b, b)}\n{int(e)} / {int(n):,}" for b, e, n in zip(d["bucket"], d["events"], d["n"])],
                      fontsize=6.8)
        ax.tick_params(axis="x", length=0)
        ax.set_xlabel(XLABELS[col], color=MUTED, fontsize=8.5)
        ax.set_ylim(0, top * 1.2)
    _title(fig, "Borrowers with a credit event within two quarters, by warning sign",
           f"Accruing borrowers, all BDCs' loans pooled; signs from {window}. "
           f"Dashed line: average event rate, {base:.2f}%. Whiskers: 95% intervals")
    fig.subplots_adjust(left=0.06, right=0.98, top=0.86, bottom=0.13, hspace=0.62, wspace=0.2)
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)
