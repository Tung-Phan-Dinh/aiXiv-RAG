"""A snapshot is a *filter over the immutable corpus*, never a modified copy of it.

Config (configs/snapshots/<name>.yaml):

    include:  {year_min, year_max, categories_any}     # what is allowed in
    exclude:  {topic: name|[names],                    # remove every doc matching the topic(s)
               random: {matched_to_topic|n|frac, seed}, # control: remove random docs instead
               years: [y, ...],                        # leave-year-out
               evidence: {set, fraction, seed},        # remove a share of each question's frozen evidence ids
               stance: {topic, minority_share, pool_size, seed}}  # fix the minority share among stance-labelled docs
    closed_book: true                                  # no documents at all: the parametric-knowledge baseline

`evidence` reads configs/evidence/<set>.yaml ({question_id: [arxiv_id, ...]}, frozen like the topic rules) and removes
round(fraction * n) ids of every question's list, drawn with the seed; the union over questions is removed, so one
question can lose more than its own share (the report bins by the share actually lost). `stance` reads
configs/stance/labels.csv and keeps exactly pool_size labelled docs of that topic, round(minority_share * pool_size) of
them minority-stance, removing the other mainstream/minority docs; neutral and irrelevant docs are untouched. Both files
are hashed into the snapshot, like topic rules.

The result is a sorted array of corpus row indices, so a snapshot is cheap, reproducible, and
comparable across runs. For `random.matched_to_topic: T` we remove as many documents as topic T
has (within the include set). Two pools to draw them from (`random.pool`):

  outside_topic (default)  only from documents outside T. The control differs from the topic removal
                           only in *which* documents disappear, not how many - but it can never touch
                           the evidence for questions about T, so it is a gentle control.
  all                      from any remaining document, topic documents included. Same number removed,
                           blind to topic: the harder, fairer baseline for "is it the topic, or just
                           that many documents".
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .config import (
    list_snapshot_names,
    load_evidence_set,
    load_snapshot_config,
    load_stance_labels,
    load_topics,
    stable_hash,
)
from .data import ids_sha256, load_corpus
from .topics import topic_mask


@dataclass(frozen=True)
class Snapshot:
    name: str
    cfg: dict
    cfg_hash: str  # covers the config AND the topic rules it references
    rows: np.ndarray  # sorted corpus row indices that are inside the snapshot
    ids_hash: str  # hash of the selected arxiv_ids, in order

    @property
    def n_docs(self) -> int:
        return len(self.rows)

    @property
    def removed_topics(self) -> list[str]:
        return removed_topics(self.cfg)


def removed_topics(cfg: dict) -> list[str]:
    """Topics a snapshot removes outright (not the ones only used to size a random control)."""
    t = cfg["exclude"].get("topic")
    return [] if t is None else ([t] if isinstance(t, str) else list(t))


def _referenced_topics(cfg: dict) -> list[str]:
    names = removed_topics(cfg)
    rnd = cfg["exclude"].get("random") or {}
    if "matched_to_topic" in rnd:
        names.append(rnd["matched_to_topic"])
    return sorted(set(names))


def is_closed_book(cfg: dict) -> bool:
    return bool(cfg.get("closed_book"))


def _evidence_drop(df: pd.DataFrame, spec: dict) -> tuple[np.ndarray, dict]:
    """Boolean mask of docs to drop, and the evidence dict (for the hash)."""
    evidence = load_evidence_set(spec["set"])
    frac, rng = float(spec.get("fraction", 1.0)), np.random.default_rng(spec.get("seed", 0))
    pos = {a: i for i, a in enumerate(df["arxiv_id"])}
    drop = np.zeros(len(df), dtype=bool)
    for qid in sorted(evidence):
        ids = [i for i in evidence[qid] if i in pos]
        n = round(frac * len(ids))
        for a in (rng.choice(ids, size=n, replace=False) if n else []):
            drop[pos[a]] = True
    return drop, evidence


def _stance_keep(df: pd.DataFrame, spec: dict, keep: np.ndarray) -> tuple[np.ndarray, list]:
    """Mask of docs to drop so that exactly pool_size labelled docs remain, minority_share of them minority."""
    lab = load_stance_labels()
    lab = lab[lab["stance_topic"] == spec["topic"]]
    pos = {a: i for i, a in enumerate(df["arxiv_id"])}
    side = {s: np.array(sorted(pos[a] for a in lab.loc[lab["stance"] == s, "arxiv_id"] if a in pos and keep[pos[a]]), dtype=int)
            for s in ("mainstream", "minority")}
    n_min = round(float(spec["minority_share"]) * int(spec["pool_size"]))
    n_maj = int(spec["pool_size"]) - n_min
    if n_min > len(side["minority"]) or n_maj > len(side["mainstream"]):
        raise ValueError(
            f"stance {spec['topic']}: want {n_maj} mainstream + {n_min} minority docs, only "
            f"{len(side['mainstream'])} + {len(side['minority'])} labelled; lower pool_size"
        )
    rng = np.random.default_rng(spec.get("seed", 0))
    drop = np.zeros(len(df), dtype=bool)
    for s, n in (("mainstream", n_maj), ("minority", n_min)):
        chosen = set(rng.choice(side[s], size=n, replace=False).tolist()) if n else set()
        drop[[i for i in side[s] if i not in chosen]] = True
    used = sorted(zip(lab["arxiv_id"], lab["stance"]))
    return drop, used


def resolve_snapshot(df: pd.DataFrame, cfg: dict, topics: dict[str, dict]) -> Snapshot:
    inc, exc = cfg["include"], cfg["exclude"]
    year = df["year"].to_numpy()
    if is_closed_book(cfg):  # no retrieval at all; the answerer gets an empty context and a closed-book prompt
        rows = np.array([], dtype=np.int64)
        return Snapshot(cfg["name"], cfg, stable_hash({"cfg": cfg}), rows, ids_sha256([]))

    keep = np.ones(len(df), dtype=bool)
    if "year_min" in inc:
        keep &= year >= inc["year_min"]
    if "year_max" in inc:
        keep &= year <= inc["year_max"]
    if "categories_any" in inc:
        wanted = set(inc["categories_any"])
        keep &= df["categories"].str.split().map(lambda cats: not wanted.isdisjoint(cats)).to_numpy(dtype=bool)
    in_include_set = keep.copy()

    if exc.get("years"):
        keep &= ~np.isin(year, [int(y) for y in exc["years"]])
        in_include_set = keep.copy()  # a random control next to a leave-year-out is sized within what is left
    for name in removed_topics(cfg):
        keep &= ~topic_mask(df, topics[name])
    extra_hash: dict = {}
    if exc.get("evidence"):
        drop, extra_hash["evidence"] = _evidence_drop(df, exc["evidence"])
        keep &= ~drop
    if exc.get("stance"):
        drop, extra_hash["stance_labels"] = _stance_keep(df, exc["stance"], keep)
        keep &= ~drop

    rnd = exc.get("random")
    if rnd:
        pool = keep.copy()
        if "matched_to_topic" in rnd:
            in_topic = topic_mask(df, topics[rnd["matched_to_topic"]])
            n = int((in_include_set & in_topic).sum())
            if rnd.get("pool", "outside_topic") == "outside_topic":
                pool &= ~in_topic  # this control never touches the topic's own documents
        elif "n" in rnd:
            n = int(rnd["n"])
        else:
            n = round(rnd["frac"] * in_include_set.sum())
        candidates = np.flatnonzero(pool)
        n = min(n, len(candidates))
        drop = np.random.default_rng(rnd.get("seed", 0)).choice(candidates, size=n, replace=False)
        keep[drop] = False

    rows = np.flatnonzero(keep)
    used = {t: topics[t] for t in _referenced_topics(cfg)}
    return Snapshot(
        name=cfg["name"],
        cfg=cfg,
        cfg_hash=stable_hash({"cfg": cfg, "topics": used, **extra_hash}),
        rows=rows,
        ids_hash=ids_sha256(df["arxiv_id"].to_numpy()[rows]),
    )


def resolve_by_name(df: pd.DataFrame, name: str, topics: dict[str, dict] | None = None) -> Snapshot:
    return resolve_snapshot(df, load_snapshot_config(name), topics or load_topics())


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="List snapshots and how many documents each contains.")
    parser.add_argument("names", nargs="*", help="snapshot names (default: all in configs/snapshots)")
    args = parser.parse_args(argv)

    df, topics = load_corpus(), load_topics()
    rows = []
    for name in args.names or list_snapshot_names():
        snap = resolve_by_name(df, name, topics)
        years = df["year"].to_numpy()[snap.rows]
        rows.append(
            {
                "snapshot": snap.name,
                "n_docs": snap.n_docs,
                "years": f"{years.min()}-{years.max()}" if len(years) else "-",
                "cfg_hash": snap.cfg_hash[:8],
                "ids_hash": snap.ids_hash[:8],
            }
        )
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
