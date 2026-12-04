#!/usr/bin/env python3
"""Draws every chart in the final presentation from the saved results and writes them to
outputs/final_presentation/. README.md lists the slide each chart is on and the files it reads.

Every value, quarter and rank on a chart is read from those files; only the wording and the places
of some labels are set here. Each chart is drawn at its size on the 1920 x 1080 slide, in the deck's
colors, with text of at least 24 px, and saved with two image pixels per slide pixel. The typeface
is Arial, as on the slides; on a computer without it, DejaVu Sans stands in and the PNGs differ.

It also draws the poster's chart of the event rate by score decile, at the size it is placed on the
poster (463 x 174 px), with labels of 13 to 14 px like the poster's chart notes, and saves it with six
image pixels per poster pixel.

Run the other scripts in the README's quick start first. Takes about 10 seconds."""
from __future__ import annotations

import sys
from functools import partial
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgb
from matplotlib.patches import PathPatch, Rectangle
from matplotlib.path import Path as Outline

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "1_data_processing"))
from paths import EDA_PLOTS_DIR, INDEX_PLOTS_DIR, MODEL_DIR, PRESENTATION_DIR, RISK_MONITOR_DIR, \
    add_code_dirs_to_path  # noqa: E402
add_code_dirs_to_path()

from charts import POSTER_FONT  # noqa: E402
from common import q_next, q_sort  # noqa: E402
from config import HORIZON, MIN_GAIN, SCORE_Q, TEST_QS, TRAIN_END  # noqa: E402

SIGNALS_DIR = RISK_MONITOR_DIR / "signals"
CASES_DIR = RISK_MONITOR_DIR / "distress" / "case_studies"
TEST_Q = TEST_QS[0]

SLIDE, CARD = "#F2F6F9", "#E3EAF2"                                    # the slide and a panel on it
POSTER_PANEL = "#FCFCFA"                                              # the panel behind the poster's charts
INK, BODY, MUTED, AXIS, GRID = "#1D243E", "#3A4358", "#5B6476", "#A9B4C2", "#D3DCE6"
BLUE, SOFT = "#2A78D6", "#9CC1EC"                                     # the scorecard; earlier quarters
DEEP, PALE = "#1F5FAF", "#CFDDEE"
ORANGE, SLATE, GRAY = "#DD5A22", "#6B7480", "#8A95A5"                 # slate: the mark alone
PX = 0.72                                                             # one slide px in points (100 px = 1 inch)
STYLE = {"font.family": POSTER_FONT, "font.size": 24 * PX, "figure.dpi": 100, "axes.edgecolor": AXIS,
         "axes.linewidth": 1.7 * PX, "axes.labelcolor": MUTED, "xtick.color": BODY, "ytick.color": MUTED,
         "xtick.major.size": 0, "ytick.major.size": 0, "xtick.major.pad": 8, "ytick.major.pad": 8}


# ---- drawing helpers. Sizes are in slide px
def canvas(w: int, h: int, background: str = SLIDE):
    """A figure of w x h px, and hidden axes over all of it in px from its top left."""
    # matplotlib rounds the saved size down, so without the extra 0.001 px some images lose a pixel
    fig = plt.figure(figsize=((w + 0.001) / 100, (h + 0.001) / 100), facecolor=background)
    page = fig.add_axes([0, 0, 1, 1])
    page.set(xlim=(0, w), ylim=(h, 0))
    page.axis("off")
    return fig, page


def plot_area(fig, left: int, top: int, w: int, h: int):
    """Axes of w x h px, `left` and `top` px into the figure, with horizontal grid lines."""
    W, H = 100 * fig.get_size_inches()
    ax = fig.add_axes([left / W, 1 - (top + h) / H, w / W, h / H], facecolor="none")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.grid(axis="y", color=GRID, linewidth=1.4 * PX)
    ax.set_axisbelow(True)
    return ax


def text(ax, x, y, s, size=24, color=BODY, bold=False, **k):
    weight = "bold" if bold else "normal"
    return ax.text(x, y, s, **{"fontsize": size * PX, "color": color, "fontweight": weight, "va": "center"} | k)


def dots(ax, x, y, color, size):
    """Dots with a ring in the slide's color, so they read where lines cross."""
    ax.plot(x, y, "o", ms=size * PX, color=color, mec=SLIDE, mew=2.4 * PX, zorder=6, clip_on=False)


def line(ax, x, y, color, width=4.0, dot=0.0):
    ax.plot(x, y, color=color, lw=width * PX, solid_capstyle="round", zorder=4)
    if dot:
        dots(ax, x, y, color, dot)


def bar(page, x, y, w, h, color, column=True, r=4, down=False):
    """A bar whose top left is at (x, y), with the corners of its data end rounded: the top of a
    column (the bottom if it hangs `down`, for a negative value), or the right of a row."""
    r = min(r, w / 2, h) if column else min(r, w, h / 2)
    if column and down:
        pts = [(x, y), (x, y + h - r), (x, y + h), (x + r, y + h), (x + w - r, y + h), (x + w, y + h),
               (x + w, y + h - r), (x + w, y)]
    elif column:
        pts = [(x, y + h), (x, y + r), (x, y), (x + r, y), (x + w - r, y), (x + w, y), (x + w, y + r), (x + w, y + h)]
    else:
        pts = [(x, y), (x + w - r, y), (x + w, y), (x + w, y + r), (x + w, y + h - r), (x + w, y + h),
               (x + w - r, y + h), (x, y + h)]
    L, C = Outline.LINETO, Outline.CURVE3
    page.add_patch(PathPatch(Outline(pts + pts[:1], [Outline.MOVETO, L, C, C, L, C, C, L, Outline.CLOSEPOLY]),
                             facecolor=color, linewidth=0))


def columns(page, values, scale, x, w, base, gap, colors, labels=None, bold=()):
    """Columns across w px from x, `scale` px tall per unit, standing on a line at y = base, with
    their labels on top (a negative value hangs below the line, with its label underneath).
    Returns the columns' centers."""
    n = len(values)
    each = (w - gap * (n - 1)) / n
    at = x + each / 2 + np.arange(n) * (each + gap)
    for i, (a, v, color, s) in enumerate(zip(at, values, colors, labels or [""] * n)):
        if v < 0:
            bar(page, a - each / 2, base, each, -v * scale, color, down=True)
            text(page, a, base - v * scale + 8, s, color=INK, bold=i in bold, ha="center", va="top")
            continue
        bar(page, a - each / 2, base - v * scale, each, v * scale, color)
        text(page, a, base - v * scale - 8, s, color=INK, bold=i in bold, ha="center", va="bottom")
    page.plot([x, x + w], [base, base], color=AXIS, lw=2 * PX, solid_capstyle="butt")
    return at


def legend(page, x, y, items):
    """Swatches, each followed by its name, in a row from x. items: (name, how its swatch is drawn)."""
    for name, style in items:
        page.add_patch(Rectangle((x, y - 11), 34, 22, **style))
        x = text(page, x + 46, y, name).get_window_extent().x1 + 32   # in px, because the figure has 100 dpi


def blend(color: str, share: float):
    """`share` of the color mixed into the slide's background."""
    return [a + (b - a) * share for a, b in zip(to_rgb(SLIDE), to_rgb(color))]


def signed(x: float) -> str:
    return f"{x:+.3f}".replace("-", "−")


def interval(lo: float, hi: float, d: int = 3) -> str:
    return f"[{lo:.{d}f}, {hi:.{d}f}]".replace("-", "−")


def model_table(name: str, **k) -> pd.DataFrame:
    return pd.read_csv(MODEL_DIR / name, **k)


# ---- charts, in slide order. Each one returns its figure
def fair_value():
    """Fair value held by BDCs each quarter, in $ billions."""
    d = pd.read_csv(EDA_PLOTS_DIR / "bdc_growth.csv")
    v, q, last = d["aum_usd_bn"], d["cal_q"], len(d) - 1
    fig, page = canvas(1020, 484)
    labels = [f"{x:.0f}" if i in (0, last) or q[i].endswith("Q4") else "" for i, x in enumerate(v)]
    at = columns(page, v, 400 / v.max(), 0, 1020, 448, 16, [SOFT] * last + [BLUE], labels, bold=(0, last))
    for year, rows in q.groupby(q.str[:4]).groups.items():
        text(page, at[rows].mean(), 470, year, ha="center")
    return fig


def index_vs_cdli():
    """Quarterly returns of our loan index and the CDLI."""
    d = pd.read_csv(INDEX_PLOTS_DIR / "index_vs_cdli_returns.csv")
    x = np.arange(len(d))
    fig, _ = canvas(840, 400)
    ax = plot_area(fig, 62, 16, 754, 332)
    for col, color in (("CDLI", ORANGE), ("IndexReturn", BLUE)):
        line(ax, x, 100 * d[col], color, dot=11)
    for at, color, name in ((-0.3, BLUE, "Our BDC loan index"), (5.3, ORANGE, "CDLI")):
        line(ax, [at, at + 0.75], [0.55, 0.55], color)
        text(ax, at + 0.95, 0.55, name)
    ax.set(xlim=(-0.95, len(d) - 0.6), ylim=(0, 4))
    starts = [i for i, q in enumerate(d["cal_q"]) if i == 0 or q.endswith("Q1")]
    ax.set_xticks(starts, d["cal_q"][starts])
    ax.set_yticks(range(5), [f"{v}%" for v in range(5)])
    return fig


def midterm(measure: str):
    """One midterm measure each quarter, with its first and last values (on a card)."""
    if measure == "crowding":                # debt in borrowers with two or more manager families
        d = pd.read_csv(SIGNALS_DIR / "crowding_distribution.csv", dtype={"bucket": str})
        v, show = 100 * d[d["bucket"] != "1"].groupby("cal_q")["share_par"].sum(), "{:.0f}%"
    elif measure == "disagreement":          # gap between marks on one loan, 90th percentile by dollars
        d = pd.read_csv(SIGNALS_DIR / "disagreement_percentiles.csv").set_index("cal_q")
        v, show = 100 * d["p90_dollars"], "{:.1f}¢"
    else:                                    # borrowers paying more than half of their interest in kind
        d = pd.read_csv(SIGNALS_DIR / "warning_tail_summary.csv")
        v, show = 100 * d[d["sign"] == "pik_half"].set_index("cal_q")["share"], "{:.1f}%"
    fig, page = canvas(494, 236, CARD)
    columns(page, v, 160 / v.max(), 0, 494, 202, 6, [SOFT] * (len(v) - 1) + [BLUE])
    for x, ha, i in ((2, "left", 0), (492, "right", -1)):
        text(page, x, 16, show.format(v.iloc[i]), color=INK, bold=True, ha=ha)
        text(page, x, 221, v.index[i], ha=ha)
    return fig


def term_changes():
    """Share of borrowers entering non-accrual within two quarters of each change in loan terms."""
    rows = {"pik": "PIK switch", "spread": "Spread step-up", "maturity": "Maturity extension", "none": "No change"}
    rate = 100 * model_table("restructuring_vs_nonaccrual.csv", index_col="restructuring_at_t")["entry_rate"][list(rows)]
    fig, page = canvas(630, 196)
    for i, (k, name) in enumerate(rows.items()):
        y, w = 2 + 54 * i, 290 * rate[k] / rate.max()
        text(page, 0, y + 15, name)
        bar(page, 236, y, w, 30, BLUE if k == "pik" else GRAY, column=False)
        text(page, 248 + w, y + 15, f"{rate[k]:.1f}%", color=INK, bold=k == "pik")
    return fig


def signs():
    """Share of borrowers with a credit event within two quarters, by the value of each of the
    scorecard's four signs."""
    d = model_table("event_rates_by_bucket.csv").set_index(["predictor", "bucket"])["rate"]
    mark = {"98 and up": "98+", "95-98": "95–98", "90-95": "90–95", "80-90": "80–90", "below 80": "<80"}
    fall = {"rose 1+": "Rose\n1+", "within 1": "Under\n1", "fell 1-5": "Fell\n1–5", "fell 5+": "Fell\n5+"}
    largest = {"under 1": "Under\n1", "1-5": "1–5", "5-10": "5–10", "over 10": "Over\n10"}
    panels = (("price", 0, 460, mark, "Mark", "Fair value as a percent of par,\nall BDC loans combined"),
              ("fall_1q", 548, 372, fall, "Fall this quarter", "Points of par, on the same\nloans as last quarter"),
              ("max_drawdown", 1008, 372, largest, "Largest fall, past year",
               "Points, from a high to a\nlater low over four quarters"),
              ("pik_past_year", 1468, 228, {"no switch": "No", "switched": "Yes"}, "PIK switch",
               "In the prior three\nquarters"))
    scale = 380 / d[[p[0] for p in panels]].max()                     # the highest column is 380 px
    fig, page = canvas(1696, 644)
    for sign, x, w, names, name, note in panels:
        text(page, x, 18, name, 30, INK, bold=True)
        text(page, x, 44, note, va="top", linespacing=1.25)
        rate = d[sign][list(names)]
        assert len(rate) == len(d[sign])                              # every bucket is drawn
        at = columns(page, rate, scale, x, w, 552, 14, [BLUE] * len(rate), [f"{100 * v:.1f}%" for v in rate],
                     bold=(len(rate) - 1,))
        for a, label in zip(at, names.values()):
            text(page, a, 562, label, ha="center", va="top", linespacing=1.2)
    return fig


def sign_selection():
    """AUC gained by adding each sign to the baseline on the development quarters, out of sample."""
    names = {"PIK switch in the past year": "PIK switch,\nprior 3 quarters*", "PIK switch": "PIK switch,\nthis quarter",
             "fall over the past year": "Largest fall,\npast year", "valuation gap": "Lender\ndisagreement",
             "crowding": "Crowding (number\nof managers)"}
    d = model_table("sign_selection.csv", index_col="spec").loc[[f"baseline + {k}" for k in names]]
    d.index = list(names.values())
    d = d.sort_values("gain_vs_baseline", ascending=False)
    ticks = np.arange(np.floor(d["gain_lo"].min() / 0.01), np.ceil(d["gain_hi"].max() / 0.01) + 1) / 100

    def at(v):
        return 340 + 340 * (v - ticks[0]) / (ticks[-1] - ticks[0])  # the ticks span 340 to 680 px

    fig, page = canvas(1180, 556)
    for x, name in ((0, "Sign added"), (310, "Gain in AUC, with its 95% interval"), (730, "Gain [95% interval]"),
                    (1070, "Result")):
        text(page, x, 16, name, color=MUTED)
    page.plot([at(0)] * 2, [48, 516], color=AXIS, lw=2 * PX, zorder=1)
    page.plot([at(MIN_GAIN)] * 2, [48, 516], color=ORANGE, lw=3 * PX, ls=(0, (3, 2)), zorder=2)
    for v in ticks:
        text(page, at(v), 538, f"{v:+.2f}".replace("-", "−") if round(v, 2) else "0", color=MUTED, ha="center")
    for i, (name, r) in enumerate(d.iterrows()):
        y, kept = 94 + 94 * i, bool(r["kept"])
        assert kept == (r["gain_vs_baseline"] >= MIN_GAIN)
        text(page, 0, y, name, 26, INK if kept else BODY, bold=kept, linespacing=1.25)
        page.plot([at(r["gain_lo"]), at(r["gain_hi"])], [y, y], color="#7FB0E8" if kept else "#B4BFCC", lw=6 * PX,
                  solid_capstyle="butt", zorder=3)
        dots(page, [at(r["gain_vs_baseline"])], [y], DEEP if kept else SLATE, 22)
        text(page, 730, y, f"{signed(r['gain_vs_baseline'])} {interval(r['gain_lo'], r['gain_hi'])}", 26)
        text(page, 1070, y, "Kept" if kept else "Not kept", 26, INK if kept else BODY, bold=kept)
    return fig


def odds_ratios():
    """How many times each sign of the fitted scorecard multiplies the odds of a credit event."""
    c = model_table("coefficients.csv")
    c = c[c["spec"] == "scorecard"].set_index("term")
    points = (100 * c["per"]).round()                                 # the change each odds ratio is for, in points
    names = {"pik_past_year": "PIK switch, prior 3 quarters", "price": f"Mark {points['price']:.0f} points lower",
             "max_drawdown": f"Largest fall, past year:\n{points['max_drawdown']:.0f} points more",
             "fall_1q": f"Fall this quarter:\n{points['fall_1q']:.0f} points more"}
    assert set(names) == set(c.index) - {"const"}                     # every sign of the scorecard is drawn
    odds = c.loc[list(names), ["odds_ratio", "or_ci_low", "or_ci_high"]]
    odds.loc["price"] = 1 / odds.loc["price", ["odds_ratio", "or_ci_high", "or_ci_low"]].to_numpy()     # for a lower mark
    per = 420 / (odds["or_ci_high"].max() - 1)                        # the widest interval ends at 810 px

    def at(v):
        return 390 + per * (v - 1)                                    # bars start at 1x, no effect

    fig, page = canvas(1060, 440)
    for i, (term, (o, lo, hi)) in enumerate(odds.sort_values("odds_ratio", ascending=False).iterrows()):
        y = 55 + 110 * i
        text(page, 0, y, names[term], 26, INK, bold=True, linespacing=1.25)
        bar(page, at(1), y - 18, at(o) - at(1), 36, BLUE, column=False)
        page.plot([at(lo), at(hi)], [y, y], color=INK, lw=4 * PX, solid_capstyle="butt", zorder=5)
        text(page, 840, y, f"{o:.1f}×", 26, bold=True)
        text(page, 904, y, interval(lo, hi, 1), 26)
    page.plot([at(1)] * 2, [6, 434], color=AXIS, lw=2 * PX, zorder=1)
    return fig


def test_design():
    """The quarters whose outcomes each stage is fitted on, and the quarters it then scores."""
    e = model_table("event_counts.csv", index_col="cal_q")
    merged = model_table("duplicate_check.csv", index_col="measure")["companies"]
    ranked = len(model_table("scorecard_2026Q2_companies.csv", usecols=["rank"]))
    rounds = int((model_table("rolling_by_quarter.csv")["cal_q"] <= TRAIN_END).sum())
    fit = {q: e.loc[:q_next(q, -HORIZON), ["labelled", "events"]].sum() for q in (TRAIN_END, TEST_Q)}
    fit[SCORE_Q] = merged[["fit: borrower-quarters with a known outcome", "fit: borrower-quarters with a credit event"]]
    stages = ((TRAIN_END, "1 · Choose the signs", f"Last of {rounds} rounds", "Scored"),
              (TEST_Q, "2 · Test", f"{e.labelled[TEST_Q]:,.0f} borrowers, {e.events[TEST_Q]:.0f} events", "Tested"),
              (SCORE_Q, "3 · Current ranking", f"{ranked:,} companies, {SCORE_Q} signals", "Ranked"))
    first = q_next(e.index[0])                                        # the first quarter with outcomes
    quarters = [q_next(first, k) for k in range(q_sort(SCORE_Q) + HORIZON - q_sort(first) + 1)]
    pitch = (1696 - 388) / len(quarters)                              # the quarters start after the stages' names
    fitted, scored = dict(facecolor=PALE, linewidth=0), dict(facecolor=DEEP, linewidth=0)
    unknown = dict(facecolor="none", edgecolor=DEEP, linewidth=3 * PX, linestyle=(0, (3, 2)))
    fig, page = canvas(1696, 372)
    text(page, 0, 16, "Quarter of the outcome", color=MUTED)
    for k, q in enumerate(quarters):
        text(page, 391 + pitch * (k + 0.5), 16, q[2:], color=MUTED, ha="center")
    for i, (q, name, note, word) in enumerate(stages):
        y, end = 58 + 94 * i, 394 + pitch * (quarters.index(q) + 1)   # fitted on outcomes through quarter q
        text(page, 0, y + 17, name, 26, INK, bold=True)
        text(page, 0, y + 48, note, color=MUTED)
        page.add_patch(Rectangle((394, y), end - 394 - 6, 64, **fitted))
        rows, events = fit[q]
        text(page, 410, y + 32, f"Fit: {rows:,.0f} rows, {events:,.0f} events", color=INK)
        known = q != SCORE_Q
        inset = 0 if known else 2                                     # keeps the dashed edge inside the bar's size
        page.add_patch(Rectangle((end + inset, y + inset), HORIZON * pitch - 6 - 2 * inset, 64 - 2 * inset,
                                 **(scored if known else unknown)))
        text(page, end + HORIZON * pitch / 2 - 3, y + 32, word, color=SLIDE if known else DEEP, bold=True, ha="center")
    legend(page, 394, 354, (("Outcomes used to fit", fitted), ("Scored, never used to fit", scored),
                            ("Outcomes not known yet", unknown)))
    return fig


def watch_list():
    """Share of the test's credit events caught by reviewing the riskiest borrowers."""
    c = model_table("oos_capture.csv")
    c = c[(c["window"] == "test") & (c["share"] <= 0.5001)].sort_values("share")
    x, card, mark = (np.r_[0, 100 * c[k]] for k in ("share", "caught_share", "caught_base_share"))
    k = int(np.argmin(abs(x - 20)))
    top = 100 if max(card.max(), mark.max()) > 80 else 90
    u = top / 90                                                      # label offsets grow with the axis
    fig, _ = canvas(1040, 640)
    ax = plot_area(fig, 84, 20, 926, 524)
    ax.plot([0, 50], [0, 50], color=SLATE, lw=2.4 * PX, ls=(0, (5, 4)), zorder=3)
    line(ax, x, mark, SLATE, 4.5)
    line(ax, x, card, BLUE, 5.5)
    ax.axvline(x[k], color=AXIS, lw=1.6 * PX, zorder=1)
    for y, color, size in ((card[k], BLUE, 23), (mark[k], SLATE, 20), (x[k], SLATE, 18)):
        dots(ax, [x[k]], [y], color, size)
    text(ax, 19.2, card[k] + 5.2 * u, f"{card[k]:.0f}%", 34, INK, bold=True, ha="right")
    text(ax, 20.9, mark[k] - 3.6 * u, f"{mark[k]:.0f}%", 28)
    text(ax, 20.9, x[k] - 3.2 * u, f"{x[k]:.0f}%", 28)
    # the two models' names go above and below both lines, which can run close together
    upper, lower = (lambda at: max(np.interp(at, x, card), np.interp(at, x, mark)),
                    lambda at: min(np.interp(at, x, card), np.interp(at, x, mark)))
    text(ax, 33.5, upper(31) + 4.5 * u, "Scorecard", 28, INK, bold=True, ha="right")
    text(ax, 37.5, lower(40) - 5 * u, "Mark alone", 28)
    text(ax, 39.5, 39.5 - 4.9 * u, "Random review", 28)
    ax.set(xlim=(0, 50.5), ylim=(0, top))
    ax.set_xticks(range(0, 51, 10), [f"{v}%" for v in range(0, 51, 10)])
    ax.set_yticks(range(0, top + 1, 20), [f"{v}%" if v else "" for v in range(0, top + 1, 20)])
    ax.set_xlabel("Watch list: the riskiest share of borrowers", labelpad=10)
    return fig


def event_profile():
    """Median mark in the quarters before non-accrual (with the middle half) or no event."""
    e = model_table("event_profile.csv")
    fig, _ = canvas(800, 460)
    ax = plot_area(fig, 60, 18, 522, 350)
    for group, color, name, shift in (("no credit event", SLATE, "No event", 0),
                                      ("entered non-accrual", INK, "Non-accrual", 0)):
        g = e[e["group"] == group].sort_values("k")
        k, y, main = g["k"].to_numpy(), 100 * g["median_price"].to_numpy(), name == "Non-accrual"
        line(ax, k, y, color, 5 if main else 4, dot=13)
        text(ax, 0.16, y[-1] + shift, f"{name}: {y[-1]:.0f}", color=INK if main else BODY, bold=main)
        if main:
            ax.fill_between(k, 100 * g["p25_price"], 100 * g["p75_price"], color=INK, alpha=0.09, lw=0, zorder=1)
            text(ax, k[0], y[0] - 3.5, f"{y[0]:.0f}", color=INK, ha="center")
            text(ax, k[-2] - 0.12, y[-2] - 4.0, f"{y[-2]:.0f}", color=INK, ha="right")
    ax.set(xlim=(k[0] - 0.3, 0.1), ylim=(52, 103))
    ax.set_xticks(k, [f"{-v}" if v else "Event" for v in k])
    ax.set_yticks(range(60, 101, 10))
    ax.set_xlabel("Quarters before the event", labelpad=8)
    return fig


def gain_by_quarter():
    """AUC gain over the mark alone each quarter, scored by a model fitted on earlier outcomes."""
    r = model_table("rolling_by_quarter.csv")
    gain, chose = r["scorecard"] - r["mark alone"], r["cal_q"] <= TRAIN_END
    high, low = max(gain.max(), 0), min(gain.min(), 0)
    scale = 260 / (high - low)                                        # from the highest column to the lowest: 260 px
    fig, page = canvas(812, 446)
    at = columns(page, gain, scale, 0, 812, 44 + high * scale, 20, [SOFT if c else BLUE for c in chose],
                 [signed(v) for v in gain], bold=[i for i, c in enumerate(chose) if not c])
    for a, q in zip(at, r["cal_q"]):
        text(page, a, 382, q[2:], ha="center")
    legend(page, 0, 428, (("Chose the signs", dict(facecolor=SOFT, linewidth=0)),
                          (f"Later ({TEST_Q[2:]} is the test)", dict(facecolor=BLUE, linewidth=0))))
    return fig


def deciles():
    """Actual (with 95% intervals) and predicted event rates by score decile in the test."""
    d = model_table("oos_deciles.csv")
    d = d[d["model"] == "scorecard"].sort_values("decile")
    x = d["decile"].to_numpy()
    rate, predicted, lo, hi = 100 * d[["event_rate", "predicted_rate", "rate_ci_low", "rate_ci_high"]].to_numpy().T
    fig, page = canvas(1040, 620)
    ax = plot_area(fig, 78, 62, 952, 462)
    ax.bar(x, rate, width=0.56, color=BLUE, zorder=3)
    ax.vlines(x, lo, hi, color=INK, lw=2.6 * PX, zorder=5)
    diamond = dict(marker="D", ms=14 * PX, color=ORANGE, mec=SLIDE, mew=2 * PX, zorder=6)
    ax.plot(x, predicted, ls="", **diamond)
    top = 1.08 * max(hi.max(), predicted.max())
    for a, r, p, h in zip(x[:-1], rate, predicted, hi):
        text(ax, a, max(h, p) + top / 42, f"{r:.1f}%", 28 if a == x[-2] else 24, INK, bold=a == x[-2], ha="center",
             va="bottom")
    # decile 10's two labels sit left of its bar; part them if its actual and predicted rates are close
    gap = max(0, top / 13 - abs(rate[-1] - predicted[-1])) / 2 * (1 if rate[-1] >= predicted[-1] else -1)
    text(ax, x[-1] - 0.36, rate[-1] + gap, f"{rate[-1]:.1f}%", 28, INK, bold=True, ha="right")
    text(ax, x[-1] - 0.36, predicted[-1] - gap, f"{predicted[-1]:.1f}% predicted", ha="right")
    ax.set(xlim=(0.4, 10.6), ylim=(0, top))
    ax.set_xticks(x)
    ticks = range(0, int(top) + 1, 10 if top > 25 else 5)
    ax.set_yticks(ticks, [f"{v}%" for v in ticks])
    ax.set_xlabel(f"Score decile (10 = riskiest tenth, about {d['n'].mean():.0f} borrowers each)", labelpad=10)
    page.add_patch(Rectangle((80, 12), 24, 24, facecolor=BLUE, linewidth=0))
    text(page, 116, 24, "Actual rate (labeled), with its 95% interval")
    page.plot([660], [24], **diamond)
    text(page, 682, 24, "Predicted rate")
    return fig


def poster_deciles():
    """The deciles chart at its size on the poster. Deciles 9 and 10 are labeled; 1 to 8 share one
    label, their pooled rate."""
    d = model_table("oos_deciles.csv")
    d = d[d["model"] == "scorecard"].sort_values("decile")
    x = d["decile"].to_numpy()
    rate, predicted, lo, hi = 100 * d[["event_rate", "predicted_rate", "rate_ci_low", "rate_ci_high"]].to_numpy().T
    rest = d[d["decile"] <= 8]
    fig, page = canvas(463, 174, POSTER_PANEL)
    ax = plot_area(fig, 34, 24, 425, 112)
    ax.grid(axis="y", color=GRID, linewidth=0.8 * PX)
    ax.spines["bottom"].set_linewidth(PX)
    ax.bar(x, rate, width=0.56, color=BLUE, zorder=3)
    ax.vlines(x, lo, hi, color=INK, lw=1.4 * PX, zorder=5)
    diamond = dict(marker="D", ms=7 * PX, color=ORANGE, mec=POSTER_PANEL, mew=PX, zorder=6)
    ax.plot(x, predicted, ls="", **diamond)
    top = 1.08 * max(hi.max(), predicted.max())
    px = top / 112                                                    # one px of the plot in percentage points
    cover = dict(bbox=dict(boxstyle="square,pad=0.1", facecolor=POSTER_PANEL, linewidth=0))   # hides grid lines
    text(ax, x[-2], max(hi[-2], predicted[-2]) + 3 * px, f"{rate[-2]:.1f}%", 14, INK, bold=True, ha="center",
         va="bottom", **cover)
    middle = (rate[-1] + predicted[-1]) / 2                           # decile 10's two labels, left of its bar
    text(ax, x[-1] - 0.4, middle + 8 * px, f"{rate[-1]:.1f}%", 14, INK, bold=True, ha="right", **cover)
    text(ax, x[-1] - 0.4, middle - 8 * px, f"{predicted[-1]:.1f}% predicted", 13, ha="right", **cover)
    y = max(hi[:-2].max(), predicted[:-2].max()) + 4 * px             # a bracket over deciles 1 to 8
    ax.plot([0.72, 0.72, 8.28, 8.28], [y - 3 * px, y, y, y - 3 * px], color=MUTED, lw=PX)
    text(ax, 4.5, y + 3 * px, f"Deciles 1–8: {100 * rest['events'].sum() / rest['n'].sum():.1f}% on average", 13,
         ha="center", va="bottom", **cover)
    ax.set(xlim=(0.4, 10.6), ylim=(0, top))
    ax.set_xticks(x)
    ticks = range(0, int(top) + 1, 5)
    ax.set_yticks(ticks, [f"{v}%" for v in ticks])
    ax.tick_params(labelsize=13 * PX, pad=3 * PX)
    ax.set_xlabel(f"Score decile (10 = riskiest tenth, about {d['n'].mean():.0f} borrowers each)", fontsize=13 * PX,
                  labelpad=2 * PX)
    page.add_patch(Rectangle((36, 4), 11, 11, facecolor=BLUE, linewidth=0))
    text(page, 52, 10, "Actual rate, with its 95% interval", 13)
    page.plot([292], [10], **diamond)
    text(page, 302, 10, "Predicted rate", 13)
    return fig


def case(borrower: str, stem: str):
    """A borrower's average mark over seven quarters, with the scorecard's rank below each one.
    Hollow dots: on non-accrual, so not ranked."""
    q = pd.read_csv(CASES_DIR / f"{stem}_quarterly.csv", index_col="cal_q").iloc[-7:]
    ranks = model_table("case_study_ranks.csv")
    ranks = ranks[ranks["borrower"] == borrower].set_index("cal_q").reindex(q.index)
    y, x = 100 * q["price"].to_numpy(), np.arange(len(q))
    start = int(np.argmax(q["na_cost_share"].to_numpy() > 0))         # the first quarter on non-accrual
    assert start and ranks["top_share"].notna().tolist() == [i < start for i in x]
    switched = x[ranks["pik_switch"].to_numpy() == 1]
    sudden = y[start - 1] - y[start] > 40                             # a collapse needs its labels moved
    cover = dict(bbox=dict(boxstyle="square,pad=0.1", facecolor=SLIDE, linewidth=0))     # hides the grid lines
    fig, _ = canvas(816, 470)
    ax = plot_area(fig, 56, 34, 746, 302)
    line(ax, x, y, INK, 4.5)
    dots(ax, x[:start], y[:start], INK, 17)
    ax.plot(x[start:], y[start:], "o", ms=13 * PX, mfc=SLIDE, mec=ORANGE, mew=3.4 * PX, zorder=7, clip_on=False)
    for i, v in enumerate(y):
        dx, dy = (0.3, 1.5) if sudden and i == start else (0.2, 8.5) if not sudden and i >= start else (0, 10.2)
        text(ax, i + dx, v + dy, f"{v:.0f}", color=INK, bold=i in (0, start), ha="center", **cover)
    if len(switched):
        a, b = switched.min(), switched.max()
        ax.plot([a, a, b, b], [84.5, 81.5, 81.5, 84.5], color=MUTED, lw=2 * PX)
        text(ax, (a + b) / 2, 72.5, "PIK switches", ha="center", **cover)
    if sudden:
        text(ax, start + 0.57, y[start] + 1.5, "Non-accrual, Chapter 11")
    else:
        text(ax, start - 0.05, y[start] - 15, "Non-accrual", ha="right")
    ax.set(xlim=(-0.45, 6.45), ylim=(0, 112))
    ax.set_xticks(x, q.index)
    ax.set_yticks(range(0, 101, 25))
    below = dict(transform=ax.get_xaxis_transform(), clip_on=False)
    text(ax, -0.45, -0.262, "Scorecard rank, among the riskiest:", color=MUTED, **below)
    for i, share in enumerate(ranks["top_share"]):
        s = "–" if np.isnan(share) else f"{100 * share:.1f}%"
        text(ax, i, -0.385, s, color=MUTED if s == "–" else DEEP, bold=s != "–", ha="center", **below)
    return fig


def sectors():
    """High-risk debt (the riskiest tenth of the latest ranking) in each sector, and its share of the
    sector's debt. Leaves out companies with no sector and sectors with under ten high-risk companies."""
    c = model_table("scorecard_2026Q2_companies.csv", usecols=["sector", "decile", "fv_debt"])
    top = c[c["decile"] == 10]
    g = pd.DataFrame({"n": top.groupby("sector").size(), "of": c.groupby("sector").size(),
                      "debt": top.groupby("sector")["fv_debt"].sum() / 1e9,
                      "share": 100 * top.groupby("sector")["fv_debt"].sum() / c.groupby("sector")["fv_debt"].sum()})
    g = g.drop("Other / Unclassified").query("n >= 10").sort_values("debt", ascending=False)
    average = 100 * top["fv_debt"].sum() / c["fv_debt"].sum()
    left, right = 550, 1130                                           # where the two sets of bars start
    line_at = right + 400 * average / g["share"].max()
    fig, page = canvas(1696, 60 + 66 * len(g))
    for x, name, bold in ((0, "Sector", True), (330, "Companies", False), (left, "High-risk debt", True),
                          (right, "Share of the sector’s debt", True)):
        text(page, x, 30, name, 26 if bold else 24, INK if bold else MUTED, bold=bold)
    for i, (name, r) in enumerate(g.iterrows()):
        y = 93 + 66 * i
        text(page, 0, y, name, 26, INK)
        text(page, 330, y, f"{r['n']:.0f} of {r['of']:,.0f}", color=MUTED)
        for x0, value, most, s in ((left, r["debt"], g["debt"].max(), f"${r['debt']:.1f}B"),
                                   (right, r["share"], g["share"].max(), f"{r['share']:.1f}%")):
            w = 400 * value / most
            bar(page, x0, y - 15, w, 30, BLUE, column=False)
            at = x0 + w + 12
            if x0 == right and at - 12 < line_at < at + 80:           # keep the label off the dashed line
                at = line_at + 17
            text(page, at, y, s, color=INK)
    page.plot([line_at] * 2, [60, 60 + 66 * len(g)], color=MUTED, lw=3 * PX, ls=(0, (3, 2)), zorder=5)
    return fig


def correlations():
    """Correlations between the scorecard's four signs (orange: negative, blue: positive)."""
    names = {"price": "Mark", "fall_1q": "Fall, quarter", "max_drawdown": "Fall, past year", "pik_past_year": "PIK, prior 3"}
    d = model_table("predictor_correlations.csv", index_col="predictor").loc[list(names), list(names)]
    fig, page = canvas(230 + 102 * len(names), 66 + 64 * len(names))
    for i, (a, name) in enumerate(names.items()):
        x, y = 230 + 102 * i, 66 + 64 * i
        text(page, 0, y + 30, name)
        text(page, x + 49, 56, name.replace(", ", ",\n").replace("past year", "year"), color=MUTED, ha="center",
             va="bottom", linespacing=1.15)
        for j, b in enumerate(names):
            v, cx = d.loc[a, b], 230 + 102 * j
            color = "#D3D8E0" if a == b else blend(ORANGE if v < 0 else BLUE, 0.9 * abs(v))
            page.add_patch(Rectangle((cx, y), 98, 60, facecolor=color, linewidth=0))
            text(page, cx + 49, y + 30, "1" if a == b else f"{v:+.2f}".replace("-", "−"), color=INK, ha="center")
    return fig


CHARTS = {"fair_value": fair_value, "index_vs_cdli": index_vs_cdli,
          **{f"midterm_{m}": partial(midterm, m) for m in ("crowding", "disagreement", "pik")},
          "term_changes": term_changes, "signs": signs, "sign_selection": sign_selection, "odds_ratios": odds_ratios,
          "test_design": test_design, "watch_list": watch_list, "event_profile": event_profile,
          "gain_by_quarter": gain_by_quarter, "deciles": deciles, "medallia": partial(case, "MEDALLIA", "medallia"),
          "first_brands": partial(case, "FIRST BRANDS GROUP", "first_brands_group"), "sectors": sectors,
          "correlations": correlations}
POSTER_CHARTS = {"poster_deciles": poster_deciles}


def main() -> None:
    PRESENTATION_DIR.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE):
        for charts, dpi in ((CHARTS, 200), (POSTER_CHARTS, 600)):
            for name, draw in charts.items():
                fig = draw()
                fig.savefig(PRESENTATION_DIR / f"{name}.png", dpi=dpi)
                plt.close(fig)
    print(f"Saved {len(CHARTS)} charts and the poster's {len(POSTER_CHARTS)} to {PRESENTATION_DIR}")


if __name__ == "__main__":
    main()
