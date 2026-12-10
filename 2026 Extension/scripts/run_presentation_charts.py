#!/usr/bin/env python3
"""Draws every chart in the final presentation, its appendix included, from the saved results and
writes them to outputs/final_presentation/. README.md lists the page each chart is on and the files
it reads.

Every value, quarter and rank on a chart is read from those files; only the wording, the places
of some labels and the quarter a case study's slide talks about are set here. Each chart is drawn
at its size on the 1920 x 1080 slide, in the deck's colors, with text of at least 24 px, and saved
with two image pixels per slide pixel. The typeface is Arial, as on the slides; on a computer
without it, DejaVu Sans stands in and the PNGs differ.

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
from matplotlib.patches import FancyBboxPatch, PathPatch, Rectangle
from matplotlib.path import Path as Outline

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "1_data_processing"))
from paths import INDEX_PLOTS_DIR, MODEL_DIR, PRESENTATION_DIR, RISK_MONITOR_DIR, \
    add_code_dirs_to_path  # noqa: E402
add_code_dirs_to_path()

from charts import POSTER_FONT  # noqa: E402
from common import q_next, q_sort  # noqa: E402
from config import HORIZON, TEST_QS, TRAIN_END  # noqa: E402

CASES_DIR = RISK_MONITOR_DIR / "distress" / "case_studies"
TEST_Q = TEST_QS[0]

SLIDE = "#F2F6F9"                                                     # the slide
POSTER_PANEL = "#FCFCFA"                                              # the panel behind the poster's charts
SHADE = "#E1EAF5"                                                     # behind the quarter a slide talks about
INK, BODY, MUTED, AXIS, GRID = "#1D243E", "#3A4358", "#5B6476", "#A9B4C2", "#D3DCE6"
BLUE, SOFT = "#2A78D6", "#9CC1EC"                                     # the model; earlier quarters
DEEP, PALE = "#1F5FAF", "#CFDDEE"
ORANGE, SLATE, GRAY = "#DD5A22", "#6B7480", "#8A95A5"                 # slate: the mark alone
RANDOM = "#C3CCD8"                                                    # a random list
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


def dots(ax, x, y, color, size, ring=SLIDE):
    """Dots with a ring in the background's color, so they read where lines cross."""
    ax.plot(x, y, "o", ms=size * PX, color=color, mec=ring, mew=2.4 * PX, zorder=6, clip_on=False)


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


def plain_quarter(q: str) -> str:
    """2024Q4 as the slides write it: Q4 2024."""
    return f"{q[4:]} {q[:4]}"


def model_table(name: str, **k) -> pd.DataFrame:
    return pd.read_csv(MODEL_DIR / name, **k)


# ---- charts. Each one returns its figure; CHARTS lists them in slide order
def pik_by_mark():
    """Share of borrowers entering non-accrual within two quarters, with and without a PIK switch, among
    borrowers marked 90 or above and below 90: the same mark, compared. The table splits switchers by
    mark but not the others, so those marked 90 or above are all others less those below 90."""
    d = model_table("pik_switch_hypotheses.csv", index_col="group")[["n", "events"]]
    no, sw = d.loc["no PIK switch"], d.loc["PIK switch"]
    groups = {"Marked 90 or above": (no - d.loc["no PIK switch, mark below 90%"], d.loc["PIK switch, mark 90% or above"]),
              "Marked below 90": (d.loc["no PIK switch, mark below 90%"], d.loc["PIK switch, mark below 90%"])}
    assert sum(s["n"] for _, s in groups.values()) == sw["n"] and sum(s["events"] for _, s in groups.values()) == sw["events"]
    rate = {k: [100 * g["events"] / g["n"] for g in v] for k, v in groups.items()}
    top = max(max(r) for r in rate.values())
    fig, page = canvas(1000, 560)
    legend(page, 0, 18, [("No PIK switch", {"facecolor": GRAY}), ("PIK switch", {"facecolor": ORANGE})])
    base, scale, each, gap = 446, 330 / top, 150, 20
    for (name, (r_no, r_sw)), cx in zip(rate.items(), (250, 750)):
        for v, color, x in ((r_no, GRAY, cx - gap / 2 - each), (r_sw, ORANGE, cx + gap / 2)):
            bar(page, x, base - v * scale, each, v * scale, color)
            text(page, x + each / 2, base - v * scale - 8, f"{v:.1f}%", 30, INK, bold=color == ORANGE, ha="center",
                 va="bottom")
        high = base - max(r_no, r_sw) * scale - 62
        page.plot([cx - gap / 2 - each / 2] * 2 + [cx + gap / 2 + each / 2] * 2, [high + 12, high, high, high + 12],
                  color=INK, lw=2 * PX)
        text(page, cx, high - 6, f"{r_sw / r_no:.1f}× with a PIK switch", 26, INK, bold=True, ha="center", va="bottom")
        n_sw = groups[name][1]["n"]
        text(page, cx, base + 34, name, 28, INK, bold=True, ha="center")
        text(page, cx, base + 72, f"{100 * n_sw / sw['n']:.0f}% of PIK switches ({n_sw:,.0f} of {sw['n']:,.0f})",
             24, MUTED, ha="center")
    page.plot([0, 1000], [base, base], color=AXIS, lw=2 * PX, solid_capstyle="butt")
    return fig


def test_design():
    """The test on a timeline of the quarters outcomes fall in: the model learns from every outcome
    through the test quarter, ranks borrowers on that quarter's reports, and is checked on the next
    two quarters, which it never saw."""
    e = model_table("event_counts.csv", index_col="cal_q")
    public = pd.Timestamp(model_table("filing_lags.csv", index_col="cal_q").loc[TEST_Q, "last_filing"])
    first, last = q_next(e.index[0]), q_next(TEST_Q, HORIZON)        # the first and last quarters with outcomes
    quarters = [q_next(first, k) for k in range(q_sort(last) - q_sort(first) + 1)]
    pitch, split = 1696 / len(quarters), quarters.index(TEST_Q) + 1  # the test's outcomes start at `split`
    fig, page = canvas(1696, 236)
    for year in sorted({q[:4] for q in quarters}):
        at = [k for k, q in enumerate(quarters) if q[:4] == year]
        text(page, pitch * (np.mean(at) + 0.5), 16, year, 26, INK, bold=True, ha="center")
        if at[0]:
            page.plot([pitch * at[0]] * 2, [2, 66], color=AXIS, lw=1.6 * PX)
    for k, q in enumerate(quarters):
        text(page, pitch * (k + 0.5), 52, q[4:], color=MUTED, ha="center")
    page.add_patch(Rectangle((0, 78), split * pitch - 5, 80, facecolor=PALE, linewidth=0))
    page.add_patch(Rectangle((split * pitch + 5, 78), (len(quarters) - split) * pitch - 5, 80, facecolor=DEEP,
                             linewidth=0))
    text(page, 24, 118, f"Learn: fitted on outcomes through {plain_quarter(TEST_Q)}", 28, INK, bold=True)
    text(page, (split + len(quarters)) * pitch / 2 + 2.5, 118, "Test", 28, SLIDE, bold=True, ha="center")
    page.plot([split * pitch] * 2, [70, 196], color=INK, lw=2.4 * PX, ls=(0, (3, 2)))
    text(page, split * pitch - 14, 212, f"Ranked here, with {plain_quarter(TEST_Q)} reports, all public by "
         f"{public:%B} {public.day}, {public.year}", 26, INK, ha="right")
    return fig


def event_profile():
    """Median mark in the quarters before non-accrual (with the middle half) or no event. Each point
    of the non-accrual line is labeled."""
    e = model_table("event_profile.csv")
    band = dict(bbox=dict(boxstyle="square,pad=0.1", facecolor=blend(INK, 0.09), linewidth=0))  # hides grid lines
    fig, _ = canvas(1000, 560)
    ax = plot_area(fig, 60, 18, 700, 440)
    for group, color, name, shift in (("no credit event", SLATE, "No non-accrual", 0),
                                      ("entered non-accrual", INK, "Non-accrual", 0)):
        g = e[e["group"] == group].sort_values("k")
        k, y, main = g["k"].to_numpy(), 100 * g["median_price"].to_numpy(), name == "Non-accrual"
        line(ax, k, y, color, 5 if main else 4, dot=13)
        text(ax, 0.16, y[-1] + shift, f"{name}: {y[-1]:.0f}", color=INK if main else BODY, bold=main)
        if main:
            ax.fill_between(k, 100 * g["p25_price"], 100 * g["p75_price"], color=INK, alpha=0.09, lw=0, zorder=1)
            for at, v in zip(k[:-2], y[:-2]):                         # the first label is half outside the band
                text(ax, at, v - 3.6, f"{v:.0f}", color=INK, ha="center", **(band if at > k[0] else {}))
            text(ax, k[-2] - 0.12, y[-2] - 4.0, f"{y[-2]:.0f}", color=INK, ha="right", **band)
    ax.set(xlim=(k[0] - 0.3, 0.1), ylim=(52, 103))
    ax.set_xticks(k, [f"{-v}" if v else "Flagged" for v in k])
    ax.set_yticks(range(60, 101, 10))
    ax.set_xlabel("Quarters before non-accrual", labelpad=8)
    return fig


def gain_by_quarter():
    """AUC gain over the mark alone each quarter, scored by a model fitted on earlier outcomes."""
    r = model_table("rolling_by_quarter.csv")
    gain, chose = r["scorecard"] - r["mark alone"], r["cal_q"] <= TRAIN_END
    high, low = max(gain.max(), 0), min(gain.min(), 0)
    scale = 270 / (high - low)                                        # from the highest column to the lowest: 270 px
    fig, page = canvas(1000, 470)
    at = columns(page, gain, scale, 0, 1000, 44 + high * scale, 24, [SOFT if c else BLUE for c in chose],
                 [signed(v) for v in gain], bold=[i for i, c in enumerate(chose) if not c])
    for a, q in zip(at, r["cal_q"]):
        text(page, a, 400, plain_quarter(q), ha="center")
    legend(page, 0, 450, (("Used to choose the variables", dict(facecolor=SOFT, linewidth=0)),
                          (f"Held out ({plain_quarter(TEST_Q)} is the test)", dict(facecolor=BLUE, linewidth=0))))
    return fig


def riskiest_tenth():
    """Borrowers entering non-accrual in the test in each tenth of the model's ranking, riskiest first,
    against a random list, which would put the same number in every tenth."""
    d = model_table("oos_deciles.csv")
    d = d[d["model"] == "scorecard"].sort_values("decile", ascending=False)
    events, total = d["events"].to_numpy(), d["events"].sum()
    random, base, scale = total / len(d), 470, 400 / d["events"].max()
    level = base - random * scale                                     # the random list's line
    first, last = q_next(TEST_Q), q_next(TEST_Q, HORIZON)            # the quarters of the test's outcomes
    span = f"{first[4:]}–{plain_quarter(last)}" if first[:4] == last[:4] else \
        f"{plain_quarter(first)}–{plain_quarter(last)}"
    fig, page = canvas(1060, 570)
    each, gap = (860 - 14 * (len(d) - 1)) / len(d), 14
    for i, v in enumerate(events):
        x, top = i * (each + gap), base - v * scale
        bar(page, x, top, each, v * scale, BLUE if i == 0 else SOFT)
        if i == 0:
            end = text(page, x + each / 2, top - 30, f"{v:.0f}", 36, INK, bold=True, ha="center").get_window_extent().x1
            text(page, end + 12, top - 30, f"of the {total:.0f} non-accruals in {span} ({100 * v / total:.0f}%)", 28,
                 BODY)
        else:                                                         # short columns' labels go above the line
            text(page, x + each / 2, min(top, level) - 10, f"{v:.0f}", color=INK, ha="center", va="bottom")
        n = i + 1
        suffix = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
        text(page, x + each / 2, base + 24, f"{n}{suffix}", color=BODY, ha="center")
    page.plot([0, 860], [base, base], color=AXIS, lw=2 * PX, solid_capstyle="butt")
    page.plot([0, 870], [level, level], color=INK, lw=2.4 * PX, ls=(0, (4, 3)), zorder=5)
    text(page, 884, level - 16, "Random list:", color=INK)
    text(page, 884, level + 16, f"{random:.1f} per tenth", color=INK)
    text(page, 0, 540, f"Tenths of the model’s list (about {d['n'].mean():.0f} borrowers each), riskiest first",
         color=MUTED)
    return fig


def metric_bars(measure: str):
    """One measure of the test, AUC or PR-AUC, for a random list, the mark alone and the model. A random
    list scores 0.5 on AUC and the share of borrowers with an event on PR-AUC."""
    p = model_table("oos_performance.csv", index_col="model")
    col = {"auc": "roc_auc", "pr_auc": "pr_auc"}[measure]
    values = [0.5 if measure == "auc" else p.loc["scorecard", "realized_rate"], p.loc["mark alone", col],
              p.loc["scorecard", col]]
    base, scale, each, gap = 470, 400 / max(values), 200, 136
    fig, page = canvas(872, 560)
    for i, (v, color, name) in enumerate(zip(values, (RANDOM, SLATE, BLUE), ("Random list", "Mark alone", "Model"))):
        x, model = i * (each + gap), i == 2
        bar(page, x, base - v * scale, each, v * scale, color)
        text(page, x + each / 2, base - v * scale - 12, f"{v:.3f}", 34, INK, bold=model, ha="center", va="bottom")
        text(page, x + each / 2, base + 34, name, 28, INK if model else BODY, bold=model, ha="center")
    page.plot([0, 872], [base, base], color=AXIS, lw=2 * PX, solid_capstyle="butt")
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


def case(borrower: str, stem: str, key_q: str):
    """A borrower's average mark over seven quarters, with its rank below each one: by the model and by
    the mark alone. The quarter the slide talks about, `key_q`, is shaded. Hollow dots: on non-accrual,
    so not ranked. A borrower still paying has every quarter ranked and no non-accrual label."""
    q = pd.read_csv(CASES_DIR / f"{stem}_quarterly.csv", index_col="cal_q").iloc[-7:]
    ranks = model_table("case_study_ranks.csv")
    ranks = ranks[ranks["borrower"] == borrower].set_index("cal_q").reindex(q.index)
    y, x = 100 * q["price"].to_numpy(), np.arange(len(q))
    flagged = q["na_cost_share"].to_numpy() > 0
    start = int(np.argmax(flagged)) if flagged.any() else len(q)      # the first quarter on non-accrual
    for col in ("top_share", "mark_top_share"):
        assert start and ranks[col].notna().tolist() == [i < start for i in x]
    key = q.index.get_loc(key_q)
    switched = x[ranks["pik_switch"].to_numpy() == 1]
    sudden = start < len(q) and y[start - 1] - y[start] > 40          # a collapse needs its labels moved
    back = [SHADE if i == key else SLIDE for i in x]                  # each quarter's background
    left, w = 180, 724
    pitch = w / 6.9                                                   # the x axis runs from -0.45 to 6.45

    def center(i):                                                    # a quarter's middle, in px across the figure
        return left + (i + 0.45) * pitch

    fig, page = canvas(920, 516)
    page.add_patch(FancyBboxPatch((center(key) - pitch / 2 + 4, 4), pitch - 8, 508,
                                  boxstyle="round,pad=0,rounding_size=12", facecolor=SHADE, linewidth=0))
    ax = plot_area(fig, left, 34, w, 292)
    line(ax, x, y, INK, 4.5)
    for i, v in enumerate(y):
        if i < start:
            dots(ax, [i], [v], INK, 17, ring=back[i])
        else:
            ax.plot([i], [v], "o", ms=13 * PX, mfc=back[i], mec=ORANGE, mew=3.4 * PX, zorder=7, clip_on=False)
        dx, dy = (0.3, 1.5) if sudden and i == start else (0.2, 8.5) if not sudden and i >= start else (0, 10.2)
        text(ax, i + dx, v + dy, f"{v:.0f}", color=INK, bold=i in (key, start), ha="center",
             bbox=dict(boxstyle="square,pad=0.1", facecolor=back[i], linewidth=0))    # hides the grid lines
    runs = np.split(switched, np.where(np.diff(switched) > 1)[0] + 1) if len(switched) else []
    for run in runs:                                                  # a bracket under each run of PIK switches
        a, b = run.min(), run.max()
        if a == b:
            a, b = a - 0.15, b + 0.15
        low = min(81.5, y[run].min() - 8.5)                           # the bracket's bottom, below the line
        ax.plot([a, a, b, b], [low + 3, low, low, low + 3], color=ORANGE, lw=2.4 * PX)
        text(ax, (a + b) / 2, low - 14.5, "PIK switches" if len(run) > 1 else "PIK switch", color=ORANGE,
             bold=True, ha="center")
    if not runs:
        middle = (start - 1) / 2
        near = np.interp(middle, x, y)                                # the line's height under the label
        text(ax, middle, 80 if y[:start].min() > 90 else near - 18, "No PIK switch", color=MUTED, ha="center")
    if sudden:
        text(ax, start + 0.57, y[start] + 1.5, "Non-accrual, bankruptcy")
    elif start < len(q):
        text(ax, start - 0.05, y[start] - 15, "Non-accrual", ha="right")
    ax.set(xlim=(-0.45, 6.45), ylim=(0, 112))
    ax.set_xticks(x, [plain_quarter(c) for c in q.index])
    ax.set_yticks(range(0, 101, 25))
    text(page, 0, 392, "Ranked in the riskiest:", color=MUTED)
    for y_row, col, name, color, bold in ((434, "top_share", "Model", DEEP, True),
                                          (476, "mark_top_share", "Mark alone", MUTED, False)):
        text(page, 0, y_row, name, color=color, bold=bold)
        for i, share in enumerate(ranks[col]):
            s = "–" if np.isnan(share) else f"{100 * share:.1f}%"
            text(page, center(i), y_row, s, color=MUTED if s == "–" else color, bold=bold and s != "–", ha="center")
    return fig


def sectors():
    """Debt in the riskiest tenth of the latest ranking in each sector, and its share of the sector's
    debt, against the share for all companies (blue: above it). Leaves out companies with no sector
    and sectors with under ten companies in the riskiest tenth."""
    c = model_table("scorecard_2026Q2_companies.csv", usecols=["sector", "decile", "fv_debt"])
    top = c[c["decile"] == 10]
    g = pd.DataFrame({"n": top.groupby("sector").size(), "debt": top.groupby("sector")["fv_debt"].sum() / 1e9,
                      "share": 100 * top.groupby("sector")["fv_debt"].sum() / c.groupby("sector")["fv_debt"].sum()})
    g = g.drop("Other / Unclassified").query("n >= 10").sort_values("debt", ascending=False)
    average = 100 * top["fv_debt"].sum() / c["fv_debt"].sum()
    left, most = 476, g["share"].max()                                # where the share bars start; the longest
    line_at = left + 300 * average / most
    bottom = 70 + 60 * len(g)
    fig, page = canvas(888, bottom + 54)
    for x, name, ha in ((0, "Sector", "left"), (436, "Debt in the\nriskiest tenth", "right"),
                        (left, "Share of the\nsector’s debt", "left")):
        text(page, x, 62, name, 26, INK, bold=True, ha=ha, va="bottom", multialignment=ha, linespacing=1.15)
    for i, (name, r) in enumerate(g.iterrows()):
        y, w = 100 + 60 * i, 300 * r["share"] / most
        text(page, 0, y, name, 26, INK)
        text(page, 436, y, f"${r['debt']:.1f}B", 26, INK, ha="right")
        bar(page, left, y - 15, w, 30, BLUE if r["share"] > average else GRAY, column=False)
        label = text(page, left + w + 12, y, f"{r['share']:.1f}%", color=INK)
        box = label.get_window_extent()                               # in px, because the figure has 100 dpi
        if box.x0 - 8 < line_at < box.x1 + 8:                         # keep the label off the dashed line
            label.set_x(line_at + 14)
    page.plot([line_at] * 2, [74, bottom + 14], color=INK, lw=2.4 * PX, ls=(0, (3, 2)), zorder=5)
    text(page, line_at, bottom + 34, f"{average:.1f}% of all BDC debt", color=INK, ha="center")
    return fig


# ---- the appendix's charts
def index_vs_cdli():
    """Quarterly returns of our loan index and the CDLI."""
    d = pd.read_csv(INDEX_PLOTS_DIR / "index_vs_cdli_returns.csv")
    x = np.arange(len(d))
    fig, _ = canvas(1040, 496)
    ax = plot_area(fig, 62, 16, 954, 428)
    for col, color in (("CDLI", ORANGE), ("IndexReturn", BLUE)):
        line(ax, x, 100 * d[col], color, dot=11)
    for at, color, name in ((-0.3, BLUE, "Our BDC loan index"), (5.3, ORANGE, "CDLI")):
        line(ax, [at, at + 0.75], [0.55, 0.55], color)
        text(ax, at + 0.95, 0.55, name)
    ax.set(xlim=(-0.95, len(d) - 0.6), ylim=(0, 4))
    starts = [i for i, q in enumerate(d["cal_q"]) if i == 0 or q.endswith("Q1")]
    ax.set_xticks(starts, [plain_quarter(d["cal_q"][i]) for i in starts])
    ax.set_yticks(range(5), [f"{v}%" for v in range(5)])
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


CHARTS = {  # the deck's charts in page order, then its appendix's
    "medallia": partial(case, "MEDALLIA", "medallia", "2025Q1"), "riskiest_tenth": riskiest_tenth,
    "event_profile": event_profile,
    "athletico": partial(case, "ATHLETICO MANAGEMENT", "athletico_management", "2026Q1"), "pik_by_mark": pik_by_mark,
    "test_design": test_design, "auc": partial(metric_bars, "auc"), "pr_auc": partial(metric_bars, "pr_auc"),
    "gain_by_quarter": gain_by_quarter, "first_brands": partial(case, "FIRST BRANDS GROUP", "first_brands_group", "2025Q2"),
    "sectors": sectors, "premier_imaging": partial(case, "PREMIER IMAGING", "premier_imaging", "2026Q2"),
    "index_vs_cdli": index_vs_cdli, "odds_ratios": odds_ratios}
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
