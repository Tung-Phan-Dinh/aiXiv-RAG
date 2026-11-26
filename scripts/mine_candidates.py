"""Select candidate abstracts for writing question bank v3 (Phase C4). Seeded and reproducible.

    uv run python scripts/mine_candidates.py            # -> data/mining/*.jsonl  (git-ignored: contains abstract text)

What it writes (one JSON object per line, each with arxiv_id, year, title, abstract, topics):
  single.jsonl     stratified sample (8 topics + no topic) x (<=2010, 2011-2018, 2019+) for single-abstract questions
  events.jsonl     abstracts that name a dated event or a new data product; `event`, `first_year` say which
  pairs.jsonl      pairs of close-but-distinct abstracts (cosine 0.78-0.90) for multi-hop questions
  numeric.jsonl    abstracts that state a quantity with a unit (for numeric/formula questions)
  stance_<t>.jsonl the candidate pool for each contested topic (regex match), to be stance-labelled

Only numpy is used on the vectors (no FAISS, no torch), so this never trips the OpenMP clash (AGENTS.md rule 5).
Questions are written FROM these files by people/agents; nothing here decides what a question says.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rageblate.config import load_topics  # noqa: E402
from rageblate.data import load_corpus  # noqa: E402
from rageblate.paths import DATA  # noqa: E402
from rageblate.topics import topic_mask  # noqa: E402

SEED = 20261126
OUT = DATA / "mining"

# Dated events / new products: an abstract about them cannot exist before first_year, so a question about them
# has a known valid_from_year and must not be answerable from an earlier year cut-off.
EVENTS = {
    "tohoku_2011": (r"Tohoku|T[oō]hoku-oki|Great East Japan", 2011),
    "sumatra_2004": (r"Sumatra[- ]Andaman|2004 Sumatra|Indian Ocean tsunami", 2004),
    "ridgecrest_2019": (r"Ridgecrest", 2019),
    "turkey_2023": (r"Kahramanmara|Pazarc[iı]k|Türkiye", 2023),
    "hunga_tonga_2022": (r"Hunga[- ]Tonga|Hunga Ha", 2022),
    "laquila_2009": (r"L'Aquila|L’Aquila", 2009),
    "wenchuan_2008": (r"Wenchuan", 2008),
    "gorkha_2015": (r"Gorkha", 2015),
    "covid_2020": (r"COVID|lockdown", 2020),
    "deepwater_2010": (r"Deepwater Horizon", 2010),
    "fukushima_2011": (r"Fukushima", 2011),
    "eyjafjalla_2010": (r"Eyjafjall", 2010),
    "ml_weather_2022": (r"GraphCast|FourCastNet|Pangu-Weather", 2022),
    "swot_2022": (r"\bSWOT\b", 2022),
    "grace_fo_2018": (r"GRACE-FO|GRACE Follow", 2018),
    "insight_2018": (r"\bInSight\b|marsquake", 2018),
    "cmip6_2019": (r"CMIP6", 2019),
    "llm_2023": (r"large language models?|\bLLMs?\b", 2023),
    "paris_2015": (r"Paris Agreement", 2015),
    "parkfield_2004": (r"Parkfield.{0,40}2004|2004 Parkfield", 2004),
    "nepal_2015": (r"Nepal", 2015),
    "bushfire_2019": (r"bushfire|Black Summer", 2019),
}

# Contested topics (stance time series). The regex only gathers a candidate pool; stance is labelled per abstract later.
STANCE = {
    "solar_driver": r"cosmic ray|galactic cosmic|solar activity|solar forcing|sunspot|solar cycle.{0,40}climate|total solar irradiance",
    "eq_prediction": r"precursor|earthquake prediction|predict(?:ing|ion of) earthquakes|seismo-ionospheric|radon",
    "climate_sensitivity": r"climate sensitivity|equilibrium sensitivity|\bECS\b|transient climate response",
    "amoc_decline": r"(?-i:AMOC)|meridional overturning|thermohaline",
}

NUMERIC = re.compile(r"\b\d+(?:\.\d+)?\s?(?:%|K\b|°C|W ?m|mm|cm|km|Sv\b|Gt|ppm|yr|years|m/s|MPa|GPa|Hz|M[wW]?\s?\d)")


def record(df: pd.DataFrame, i: int, topics: dict[str, np.ndarray], **extra) -> dict:
    return {
        "arxiv_id": df.arxiv_id.iat[i], "year": int(df.year.iat[i]), "title": df.title.iat[i],
        "abstract": df.abstract.iat[i], "topics": [t for t, m in topics.items() if m[i]], **extra,
    }


def write(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(f"{path.name:28s} {len(rows):4d} rows")


def main() -> None:
    rng = np.random.default_rng(SEED)
    df = load_corpus()
    topics = {t: topic_mask(df, s) for t, s in load_topics().items()}
    text = df.title + " " + df.abstract
    nwords = df.abstract.str.split().map(len).to_numpy()
    good = nwords >= 120  # specific enough to carry a checkable finding
    year = df.year.to_numpy()
    OUT.mkdir(parents=True, exist_ok=True)

    # single-abstract questions: 8 topics + "none", 3 year bins, up to 5 each
    any_topic = np.zeros(len(df), bool)
    for m in topics.values():
        any_topic |= m
    strata = {**topics, "none": ~any_topic}
    bins = {"<=2010": year <= 2010, "2011-2018": (year > 2010) & (year <= 2018), "2019+": year >= 2019}
    single = []
    for t, m in strata.items():
        for b, bm in bins.items():
            pool = np.flatnonzero(m & bm & good)
            for i in rng.choice(pool, size=min(5, len(pool)), replace=False):
                single.append(record(df, int(i), topics, stratum=f"{t}|{b}"))
    write(OUT / "single.jsonl", single)

    events = []
    for name, (rx, first) in EVENTS.items():
        idx = np.flatnonzero(text.str.contains(rx, regex=True).to_numpy() & (year >= first))
        idx = idx[np.argsort(year[idx], kind="stable")][:8]  # earliest first: they set valid_from_year
        events += [record(df, int(i), topics, event=name, first_year=first) for i in idx]
    write(OUT / "events.jsonl", events)

    E = np.load(DATA / "embeddings" / "bge-small" / "embeddings.npy").astype(np.float32)
    starts = rng.choice(np.flatnonzero(good), size=600, replace=False)
    pairs, used = [], set()
    for i in starts:
        sim = E @ E[i]
        sim[i] = -1
        cand = np.flatnonzero((sim >= 0.78) & (sim <= 0.90) & good)
        cand = [j for j in cand if j not in used and df.arxiv_id.iat[j] != df.arxiv_id.iat[i]]
        if not cand or i in used:
            continue
        j = int(rng.choice(cand))
        used |= {int(i), j}
        pairs.append({"a": record(df, int(i), topics), "b": record(df, j, topics), "cosine": round(float(sim[j]), 3)})
        if len(pairs) >= 60:
            break
    write(OUT / "pairs.jsonl", pairs)

    num = np.flatnonzero(text.str.contains(NUMERIC, regex=True).to_numpy() & good)
    write(OUT / "numeric.jsonl", [record(df, int(i), topics) for i in rng.choice(num, size=min(50, len(num)), replace=False)])

    for name, rx in STANCE.items():
        idx = np.flatnonzero(text.str.contains(rx, regex=True, flags=re.I).to_numpy())
        write(OUT / f"stance_{name}.jsonl", [record(df, int(i), topics, stance_topic=name) for i in idx])


if __name__ == "__main__":
    main()
