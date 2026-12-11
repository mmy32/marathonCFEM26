"""Small helpers shared by the model modules (src/7_prediction): quarter arithmetic, borrower-name
normalisation and the names that are one company. Quarters are labelled 'YYYYQn' and sorted as
year * 4 + quarter (qsort)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from config import HORIZON

ALIASES_CSV = Path(__file__).with_name("borrower_aliases.csv")


def q_label(qsort) -> list[str]:
    """qsort (year * 4 + quarter) back to 'YYYYQn'."""
    q = np.asarray(qsort, dtype=int)
    return [f"{y}Q{n}" for y, n in zip((q - 1) // 4, (q - 1) % 4 + 1)]


def q_sort(label: str) -> int:
    return int(label[:4]) * 4 + int(label[-1])


def q_next(label: str, k: int = 1) -> str:
    return q_label([q_sort(label) + k])[0]


def window_label(qsort) -> list[str]:
    """The outcome window of signal quarter t: 't+1-t+HORIZON', e.g. '2026Q1-2026Q2'."""
    q = np.asarray(qsort, dtype=int)
    return [f"{a}-{b}" for a, b in zip(q_label(q + 1), q_label(q + HORIZON))]


def norm_name(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().str.upper()


def load_aliases(path: Path = ALIASES_CSV) -> dict[str, str]:
    """The names that are one company: {extra name: company}, from borrower_aliases.csv (docs/09,
    "Duplicate names"). Stops if a name is listed twice, or if a company is also listed as an extra
    name, since one replacement would then leave names unmerged."""
    a = pd.read_csv(path, keep_default_na=False)
    both = set(a["borrower"]) & set(a["company"])
    if a["borrower"].duplicated().any() or both:
        raise ValueError(f"{path.name}: names listed twice {a.loc[a['borrower'].duplicated(), 'borrower'].tolist()}, "
                         f"names listed as both {sorted(both)}")
    return dict(zip(a["borrower"], a["company"]))


def company_names(held, aliases: dict[str, str]) -> pd.DataFrame:
    """Per company (index: its name in `aliases`), among the borrower names in `held`: how many are
    this company (names), and the ones other than its own name, joined by '; ' (also_named)."""
    t = pd.DataFrame({"name": sorted(set(held))})
    t["borrower"] = t["name"].map(lambda n: aliases.get(n, n))
    others = t[t["name"] != t["borrower"]].groupby("borrower")["name"].agg("; ".join)
    return t.groupby("borrower").size().rename("names").to_frame().join(others.rename("also_named")).fillna({"also_named": ""})
