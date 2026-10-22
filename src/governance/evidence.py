"""Carga das evidências REAIS geradas pelo pipeline (reports/v3 e artifacts/champion).

Nada aqui é hardcoded: cada número do relatório de governança vem destes arquivos, e o hash de cada um
fica registrado para vincular a aprovação à evidência exata que foi avaliada.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from src.governance.errors import InvalidArtifactError, MissingArtifactError

REQUIRED = [
    "reports/v3/monitoring_batches.csv",
    "reports/v3/monitoring_features.csv",
    "reports/v3/champion_challenger.csv",
    "artifacts/champion/metrics.json",
    "artifacts/champion/model_card.json",
    "artifacts/champion/feature_schema.json",
]
OPTIONAL = ["artifacts/champion/reference_profile.json"]
FAIRNESS_GLOB = "reports/v3/fairness_*.csv"
FAIRNESS_COLUMNS = {"group", "n", "approval_rate", "air", "air_ci_low", "air_ci_high", "reference_group"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass(frozen=True)
class Evidence:
    root: Path
    fairness: dict[str, pd.DataFrame]
    monitoring_batches: pd.DataFrame
    monitoring_features: pd.DataFrame
    champion_table: pd.DataFrame
    metrics: dict
    model_card: dict
    feature_schema: dict
    file_hashes: dict[str, str] = field(default_factory=dict)

    @property
    def champion(self) -> str:
        return self.metrics["champion"]

    def champion_row(self) -> pd.Series:
        t = self.champion_table.set_index("model")
        if self.champion not in t.index:
            raise InvalidArtifactError(f"champion '{self.champion}' ausente em champion_challenger.csv")
        return t.loc[self.champion]


def _read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise InvalidArtifactError(f"{path.name} não é JSON válido: {exc}") from exc


def load_evidence(root: Path) -> Evidence:
    root = Path(root)
    fair_files = sorted(root.glob(FAIRNESS_GLOB))
    missing = [r for r in REQUIRED if not (root / r).exists()]
    if not fair_files:
        missing.append(FAIRNESS_GLOB)
    if missing:
        raise MissingArtifactError(missing)

    fairness = {}
    for p in fair_files:
        df = pd.read_csv(p)
        if not FAIRNESS_COLUMNS <= set(df.columns):
            raise InvalidArtifactError(f"{p.name}: colunas ausentes {sorted(FAIRNESS_COLUMNS - set(df.columns))}")
        fairness[p.stem.removeprefix("fairness_")] = df

    metrics = _read_json(root / "artifacts/champion/metrics.json")
    if "champion" not in metrics or "test" not in metrics:
        raise InvalidArtifactError("metrics.json sem 'champion'/'test'")
    tracked = REQUIRED + [str(p.relative_to(root)).replace("\\", "/") for p in fair_files]
    tracked += [o for o in OPTIONAL if (root / o).exists()]
    hashes = {rel: sha256_file(root / rel) for rel in sorted(tracked)}

    return Evidence(
        root=root,
        fairness=fairness,
        monitoring_batches=pd.read_csv(root / "reports/v3/monitoring_batches.csv"),
        monitoring_features=pd.read_csv(root / "reports/v3/monitoring_features.csv"),
        champion_table=pd.read_csv(root / "reports/v3/champion_challenger.csv"),
        metrics=metrics,
        model_card=_read_json(root / "artifacts/champion/model_card.json"),
        feature_schema=_read_json(root / "artifacts/champion/feature_schema.json"),
        file_hashes=hashes,
    )


def evidence_digest(file_hashes: dict[str, str]) -> str:
    payload = "\n".join(f"{k}:{v}" for k, v in sorted(file_hashes.items()))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
