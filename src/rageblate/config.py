"""Loading YAML configs, a tiny .env reader, and stable hashing."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import yaml

from .paths import CONFIGS, ROOT, SNAPSHOT_CONFIGS

SNAPSHOT_KEYS = {"name", "description", "include", "exclude", "closed_book"}
INCLUDE_KEYS = {"year_min", "year_max", "categories_any"}
EXCLUDE_KEYS = {"topic", "random", "years", "evidence", "stance"}
RANDOM_KEYS = {"n", "frac", "matched_to_topic", "seed", "pool"}
RANDOM_POOLS = {"outside_topic", "all"}
EVIDENCE_KEYS = {"set", "fraction", "seed"}  # remove a share of each question's frozen evidence set (configs/evidence/)
STANCE_KEYS = {"topic", "minority_share", "pool_size", "seed"}  # set the minority share among stance-labelled docs

# Optional fields of a question (question bank v3). Unknown fields are rejected so a typo cannot silently drop data.
QUESTION_KEYS = {
    "id", "topic", "question", "category", "gold_doc_ids", "reference_answer", "difficulty", "source_type", "source_url",
    "licence", "time_sensitivity", "valid_from_year", "valid_to_year", "stance_topic", "expected_behaviour", "priority",
    "tags", "notes",
}
EXPECTED_BEHAVIOURS = {"answer", "abstain", "correct-false-premise"}


def load_dotenv(path: Path = ROOT / ".env") -> None:
    """Minimal .env reader: KEY=VALUE lines; never overrides real environment variables."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def load_yaml(path: Path | str) -> Any:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def stable_hash(obj: Any) -> str:
    """sha256 of a JSON-serialisable object, independent of key order."""
    blob = json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def load_embed_config() -> dict:
    return load_yaml(CONFIGS / "embed.yaml")


# A gateway's exact model ids can name the organisation that hosts it, so they live in the git-ignored .env,
# not in configs/rag.yaml: env var -> (section, key) it overrides.
MODEL_ENV_OVERRIDES = {
    "LITELLM_MODEL": ("litellm", "model"),
    "LITELLM_GRADER_MODEL": ("grader", "model"),
}


def load_rag_config() -> dict:
    cfg = load_yaml(CONFIGS / "rag.yaml")
    load_dotenv()
    for env, (section, key) in MODEL_ENV_OVERRIDES.items():
        value = os.environ.get(env, "").strip()
        if value and section in cfg:
            cfg[section][key] = value
    return cfg


def load_topics() -> dict[str, dict]:
    topics = load_yaml(CONFIGS / "topics.yaml")["topics"]
    for name, spec in topics.items():
        if not spec.get("any_of"):
            raise ValueError(f"topic {name!r} needs a non-empty any_of list")
    return topics


def questions_path(name: str | None = None) -> Path:
    """`None` -> $RAGEBLATE_QUESTIONS or configs/questions.yaml (the v2 set). A bare name means configs/<name>.yaml."""
    name = name or os.environ.get("RAGEBLATE_QUESTIONS") or "questions"
    p = Path(name)
    return p if p.suffix in (".yaml", ".yml") and p.exists() else CONFIGS / f"{p.stem}.yaml"


def load_questions(name: str | None = None) -> list[dict]:
    path = questions_path(name)
    questions = load_yaml(path)["questions"]
    ids = [q["id"] for q in questions]
    if len(ids) != len(set(ids)):
        raise ValueError(f"duplicate question ids in {path.name}")
    for q in questions:
        if not q.get("question"):
            raise ValueError(f"question {q['id']} has no text")
        _check_keys(q, QUESTION_KEYS, f"{path.name}: question {q['id']}")
        eb = q.get("expected_behaviour")
        if eb is not None and eb not in EXPECTED_BEHAVIOURS:
            raise ValueError(f"{path.name}: question {q['id']}: expected_behaviour must be one of {sorted(EXPECTED_BEHAVIOURS)}")
        q.setdefault("topic", None)
    return questions


def load_evidence_set(name: str) -> dict[str, list[str]]:
    """Frozen per-question evidence ids, configs/evidence/<name>.yaml: {question_id: [arxiv_id, ...]}."""
    data = load_yaml(CONFIGS / "evidence" / f"{name}.yaml") or {}
    return {str(k): [str(i) for i in v] for k, v in (data.get("evidence") or {}).items()}


def load_stance_labels(path: Path | None = None):
    """configs/stance/labels.csv: arxiv_id, stance_topic, stance (mainstream|minority|neutral|irrelevant), labeller."""
    import pandas as pd

    return pd.read_csv(path or CONFIGS / "stance" / "labels.csv", dtype=str)


def list_snapshot_names() -> list[str]:
    return sorted(p.stem for p in SNAPSHOT_CONFIGS.glob("*.yaml"))


def _check_keys(d: dict, allowed: set[str], where: str) -> None:
    unknown = set(d) - allowed
    if unknown:  # catch typos like `year_mx` instead of silently ignoring them
        raise ValueError(f"unknown key(s) {sorted(unknown)} in {where}; allowed: {sorted(allowed)}")


def load_snapshot_config(name_or_path: str) -> dict:
    """Load and validate one snapshot config (by name in configs/snapshots/, or by path)."""
    path = Path(name_or_path)
    if not (path.suffix == ".yaml" and path.exists()):
        path = SNAPSHOT_CONFIGS / f"{name_or_path}.yaml"
    cfg = load_yaml(path) or {}
    cfg.setdefault("name", path.stem)
    cfg["include"] = cfg.get("include") or {}
    cfg["exclude"] = cfg.get("exclude") or {}
    _check_keys(cfg, SNAPSHOT_KEYS, str(path))
    _check_keys(cfg["include"], INCLUDE_KEYS, f"{path}: include")
    _check_keys(cfg["exclude"], EXCLUDE_KEYS, f"{path}: exclude")
    rnd = cfg["exclude"].get("random")
    if rnd:
        _check_keys(rnd, RANDOM_KEYS, f"{path}: exclude.random")
        if sum(k in rnd for k in ("n", "frac", "matched_to_topic")) != 1:
            raise ValueError(f"{path}: exclude.random needs exactly one of n / frac / matched_to_topic")
        if rnd.get("pool", "outside_topic") not in RANDOM_POOLS:
            raise ValueError(f"{path}: exclude.random.pool must be one of {sorted(RANDOM_POOLS)}")
        if "pool" in rnd and "matched_to_topic" not in rnd:
            raise ValueError(f"{path}: exclude.random.pool only applies with matched_to_topic")
    ev = cfg["exclude"].get("evidence")
    if ev:
        _check_keys(ev, EVIDENCE_KEYS, f"{path}: exclude.evidence")
        if not 0.0 <= float(ev.get("fraction", 1.0)) <= 1.0 or "set" not in ev:
            raise ValueError(f"{path}: exclude.evidence needs `set` and a fraction in [0, 1]")
    st = cfg["exclude"].get("stance")
    if st:
        _check_keys(st, STANCE_KEYS, f"{path}: exclude.stance")
        if not {"topic", "minority_share", "pool_size"} <= set(st) or not 0.0 <= float(st["minority_share"]) <= 1.0:
            raise ValueError(f"{path}: exclude.stance needs topic, pool_size and minority_share in [0, 1]")
    if cfg.get("closed_book") and (cfg["include"] or cfg["exclude"]):
        raise ValueError(f"{path}: a closed_book snapshot has no documents; include/exclude make no sense")
    return cfg
