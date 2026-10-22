"""Lineage OpenLineage-compatível (eventos RunEvent em JSONL): bruto → features → treino → modelo → export.

Os eventos são RECONSTRUÍDOS dos artefatos em disco (hashes SHA-256 e contagens reais); não há Marquez nem
qualquer servidor obrigatório. Opcionalmente `emit_http` envia os eventos a um backend OpenLineage/Marquez
(não testado contra servidor real neste repositório — NOT_RUN).
"""

from __future__ import annotations

import json
import math
import re
import urllib.request
import uuid
from datetime import datetime, timezone
from pathlib import Path

from src.governance.evidence import sha256_file

PRODUCER = "https://github.com/Yuri-Fernando/RiskCredit/tree/main/src/governance"
SCHEMA_RUN_EVENT = "https://openlineage.io/spec/2-0-2/OpenLineage.json#/$defs/RunEvent"
PARENT_FACET_SCHEMA = "https://openlineage.io/spec/facets/1-0-1/ParentRunFacet.json"
NAMESPACE = "riskcredit"
EVENT_TYPES = {"START", "RUNNING", "COMPLETE", "ABORT", "FAIL", "OTHER"}
_UUID = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")


def _facet(name: str, schema_url: str | None = None, **fields) -> dict:
    """Facet custom (schemaURL aponta para este módulo — não há JSON Schema publicado) ou padrão (schema_url)."""
    return {"_producer": PRODUCER, "_schemaURL": schema_url or f"{PRODUCER}#{name}", **fields}


def _file_ds(root: Path, rel: str) -> dict:
    p = root / rel
    return {"namespace": f"file://{NAMESPACE}", "name": rel.replace("\\", "/"),
            "facets": {"riskcredit_file": _facet("RiskcreditFileFacet", sha256=sha256_file(p),
                                                 sizeBytes=p.stat().st_size)}}


def _virtual_ds(name: str, rows: int | None = None, note: str = "") -> dict:
    fields = {"persisted": False, "note": note}
    if rows is not None:
        fields["rowCount"] = int(rows)
    return {"namespace": f"memory://{NAMESPACE}", "name": name,
            "facets": {"riskcredit_dataset": _facet("RiskcreditDatasetFacet", **fields)}}


def split_sizes(n: int, test_size: float) -> tuple[int, int]:
    """Mesma convenção do sklearn.train_test_split (n_test = ceil)."""
    n_test = math.ceil(test_size * n)
    return n - n_test, n_test


def build_events(ev, policy: dict, evidence_digest_: str, n_rows: int, test_size: float,
                 governance_files: list[str], gov_time: datetime, mode: str = "reconstructed_from_artifacts") -> list[dict]:
    root = ev.root
    n_train, n_test = split_sizes(n_rows, test_size)
    created = ev.model_card.get("created_at") or gov_time.isoformat()
    champ = ev.champion
    data_rel = policy["_data_file"]
    parent_run = str(uuid.uuid5(uuid.NAMESPACE_URL, f"riskcredit:{ev.model_card.get('version')}:{evidence_digest_}"))
    fair_files = sorted(k for k in ev.file_hashes if "/fairness_" in k)
    mon_files = [k for k in ev.file_hashes if "/monitoring_" in k]
    cc_file = "reports/v3/champion_challenger.csv"
    art = [k for k in ev.file_hashes if k.startswith("artifacts/champion/")]

    jobs = [
        ("load_and_engineer", created, [_file_ds(root, data_rel)], [_virtual_ds("features_engineered", n_rows,
         "limpeza (EDUCATION/MARRIAGE) + 9 features derivadas; não persistido")]),
        ("split_train_test", created, [_virtual_ds("features_engineered", n_rows)],
         [_virtual_ds("train", n_train, "estratificado, random_state em configs/v3.yaml"),
          _virtual_ds("test", n_test)]),
        ("train_challengers_and_scorecard", created, [_virtual_ds("train", n_train)],
         [_virtual_ds("models_challengers", None, "scorecard, logística, LightGBM, XGBoost, calibrados; não persistido")]),
        ("select_champion", created, [_virtual_ds("models_challengers"), _virtual_ds("test", n_test)],
         [_file_ds(root, cc_file), _virtual_ds(f"champion_{champ}", None, "regra definida antes dos resultados")]),
        ("fairness_and_monitoring_reports", created, [_virtual_ds(f"champion_{champ}"), _virtual_ds("test", n_test)],
         [_file_ds(root, k) for k in fair_files + mon_files]),
        ("export_champion", created, [_virtual_ds(f"champion_{champ}"), _virtual_ds("train", n_train)],
         [_file_ds(root, k) for k in art]),
        ("governance_assess", gov_time.isoformat(timespec="seconds"),
         [_file_ds(root, k) for k in sorted(ev.file_hashes)],
         [_file_ds(root, k) for k in governance_files]),
    ]
    events = []
    for name, when, ins, outs in jobs:
        run_id = str(uuid.uuid5(uuid.UUID(parent_run), name))
        events.append({
            "eventType": "COMPLETE", "eventTime": when if "+" in when or when.endswith("Z") else when + "+00:00",
            "run": {"runId": run_id, "facets": {
                "parent": _facet("ParentRunFacet", PARENT_FACET_SCHEMA, run={"runId": parent_run},
                                 job={"namespace": NAMESPACE, "name": "run_pipeline_v3"}),
                "riskcredit_provenance": _facet("RiskcreditProvenanceFacet", mode=mode,
                                                modelVersion=ev.model_card.get("version"),
                                                evidenceDigest=evidence_digest_)}},
            "job": {"namespace": NAMESPACE, "name": name},
            "inputs": ins, "outputs": outs,
            "producer": PRODUCER, "schemaURL": SCHEMA_RUN_EVENT})
    return events


def validate_run_event(e: dict) -> list[str]:
    """Checagem estrutural mínima do RunEvent (campos obrigatórios do OpenLineage 2-0-2)."""
    err = []
    if e.get("eventType") not in EVENT_TYPES:
        err.append(f"eventType inválido: {e.get('eventType')}")
    try:
        datetime.fromisoformat(str(e.get("eventTime")).replace("Z", "+00:00"))
    except ValueError:
        err.append("eventTime não é RFC3339/ISO-8601")
    else:
        if datetime.fromisoformat(str(e["eventTime"]).replace("Z", "+00:00")).tzinfo is None:
            err.append("eventTime sem fuso horário")
    if not _UUID.match(str(e.get("run", {}).get("runId", ""))):
        err.append("run.runId não é UUID")
    for k in ("namespace", "name"):
        if not e.get("job", {}).get(k):
            err.append(f"job.{k} ausente")
    for k in ("producer", "schemaURL"):
        if not str(e.get(k, "")).startswith("http"):
            err.append(f"{k} ausente/inválido")
    for side in ("inputs", "outputs"):
        if not isinstance(e.get(side), list):
            err.append(f"{side} não é lista")
            continue
        for i, d in enumerate(e[side]):
            if not d.get("namespace") or not d.get("name"):
                err.append(f"{side}[{i}] sem namespace/name")
            for fn, f in d.get("facets", {}).items():
                if not f.get("_producer") or not f.get("_schemaURL"):
                    err.append(f"{side}[{i}].facets.{fn} sem _producer/_schemaURL")
    for fn, f in e.get("run", {}).get("facets", {}).items():
        if not f.get("_producer") or not f.get("_schemaURL"):
            err.append(f"run.facets.{fn} sem _producer/_schemaURL")
    return err


def write_jsonl(path: Path, events: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    bad = [(e.get("job", {}).get("name"), errs) for e in events if (errs := validate_run_event(e))]
    if bad:
        raise ValueError(f"eventos OpenLineage inválidos: {bad}")
    path.write_text("\n".join(json.dumps(e, ensure_ascii=False, sort_keys=True) for e in events) + "\n",
                    encoding="utf-8")


def emit_http(events: list[dict], url: str, timeout: float = 5.0) -> int:
    """Envia eventos a um backend OpenLineage (POST {url}/api/v1/lineage). Retorna quantos foram aceitos."""
    ok = 0
    for e in events:
        req = urllib.request.Request(url.rstrip("/") + "/api/v1/lineage", data=json.dumps(e).encode("utf-8"),
                                     headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310 (URL fornecida pelo operador)
            ok += 200 <= r.status < 300
    return ok
