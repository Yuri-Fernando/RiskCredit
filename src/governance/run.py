"""Orquestra a geração de governance/ a partir das evidências em disco."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from src.governance import approval, lineage
from src.governance.bias import assess_bias
from src.governance.cards import build_data_card, render_data_card, render_model_card
from src.governance.evidence import evidence_digest, load_evidence
from src.governance.monitoring_policy import build_monitoring_policy, render_monitoring_policy
from src.governance.policy import load_policy
from src.governance.risk import assess_risk


def _dump(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def evaluate(root: Path):
    """Carrega evidência e calcula política, viés e risco (sem escrever nada)."""
    root = Path(root)
    policy = load_policy(root)
    ev = load_evidence(root)
    bias = assess_bias(ev, policy)
    risk = assess_risk(ev, policy, bias)
    return policy, ev, bias, risk


def generate(root: Path, now: datetime | None = None, emit_lineage_url: str | None = None) -> dict:
    root = Path(root)
    now = now or datetime.now(timezone.utc)
    policy, ev, bias, risk = evaluate(root)
    gov = root / "governance"
    gov.mkdir(exist_ok=True)
    stamp = now.isoformat(timespec="seconds")
    bias["generated_at"] = risk["generated_at"] = stamp

    record, record_action = approval.sync_record(gov, ev, policy, risk, bias, now)
    _dump(gov / "bias_assessment.json", bias)
    _dump(gov / "risk_assessment.json", risk)
    data_card = build_data_card(ev, policy)
    (gov / "data_card.md").write_text(render_data_card(data_card), encoding="utf-8")
    (gov / "model_card.md").write_text(render_model_card(ev, risk, bias, record["approval_status"]), encoding="utf-8")
    (gov / "monitoring_policy.yaml").write_text(
        render_monitoring_policy(build_monitoring_policy(ev, policy, risk)), encoding="utf-8")

    out_names = ["model_card.md", "data_card.md", "bias_assessment.json", "risk_assessment.json",
                 "approval_record.json", "monitoring_policy.yaml"]
    events = lineage.build_events(ev, policy, evidence_digest(ev.file_hashes), data_card["rows"],
                                  _test_size(root), [f"governance/{n}" for n in out_names], now)
    lineage.write_jsonl(gov / "lineage" / "openlineage_events.jsonl", events)
    emitted = None
    if emit_lineage_url:  # envio só por pedido explícito
        emitted = lineage.emit_http(events, emit_lineage_url)
    return {"governance_dir": str(gov), "risk_tier": risk["risk_tier"], "points": risk["points"],
            "decision_recommended": risk["decision_recommended"], "bias_status": bias["status"],
            "open_findings": len(bias["open_findings"]), "approval_status": record["approval_status"],
            "approval_record": record_action, "data_hash_matches_model_card": data_card["hash_matches_model_card"],
            "lineage_events": len(events), "lineage_emitted": emitted,
            "files": out_names + ["lineage/openlineage_events.jsonl"]}


def _test_size(root: Path) -> float:
    import yaml
    return float(yaml.safe_load((root / "configs" / "v3.yaml").read_text(encoding="utf-8"))["data"]["test_size"])
