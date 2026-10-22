"""Registro de aprovação humana vinculado ao hash da evidência e da avaliação.

O pipeline NUNCA aprova: gera o registro como `PendingManualApproval`. Uma decisão humana é gravada por
`approve()`, que recusa se a evidência/avaliação mudou desde a geração (StaleApprovalError). Não há
autenticação: `approver` é texto livre — é um registro de apoio, não uma assinatura digital.
"""

from __future__ import annotations

import hashlib
import json
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

from src.governance.errors import ApprovalRequiredError, ApprovalRuleError, StaleApprovalError
from src.governance.evidence import evidence_digest

PENDING = "PendingManualApproval"
DECISIONS = {"Approved", "ApprovedWithConditions", "Rejected"}
APPROVED_STATES = {"Approved", "ApprovedWithConditions"}


def _canon(obj) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str, separators=(",", ":"))


def assessment_digest(risk: dict, bias: dict) -> str:
    """Hash do conteúdo avaliado (tier, regras, achados) — sem campos temporais."""
    core = {"risk": {k: v for k, v in risk.items() if k not in ("generated_at",)},
            "bias": {k: v for k, v in bias.items() if k not in ("generated_at",)}}
    return hashlib.sha256(_canon(core).encode("utf-8")).hexdigest()


def current_binding(ev, risk: dict, bias: dict) -> dict:
    return {"evidence_digest": evidence_digest(ev.file_hashes), "assessment_digest": assessment_digest(risk, bias),
            "evidence_files": dict(sorted(ev.file_hashes.items()))}


def new_record(ev, policy: dict, risk: dict, bias: dict, now: datetime, supersedes: str | None = None) -> dict:
    own = policy["ownership"]
    return {
        "schema_version": "approval-record/1.0",
        "model_name": ev.model_card.get("model_name"), "model_version": ev.model_card.get("version"),
        "champion": ev.champion, "artifact_sha256": ev.model_card.get("artifact_sha256"),
        "owner": own["owner"], "business_owner": own["business_owner"], "technical_owner": own["technical_owner"],
        "risk_tier": risk["risk_tier"], "decision_recommended": risk["decision_recommended"],
        "approval_status": PENDING,
        "approval_date": None, "approver": None, "comment": None, "conditions": [],
        "review_interval_days": policy["review_interval_days"][risk["risk_tier"]], "review_due_date": None,
        "binding": current_binding(ev, risk, bias),
        "generated_at": now.isoformat(timespec="seconds"), "supersedes": supersedes,
        "note": "registro de apoio sem autenticação; o pipeline nunca aprova por conta própria",
    }


def read_record(path: Path) -> dict | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def write_record(path: Path, rec: dict) -> None:
    path.write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")


def sync_record(gov_dir: Path, ev, policy, risk, bias, now: datetime) -> tuple[dict, str]:
    """Mantém o registro atual se a vinculação ainda vale; senão arquiva o antigo e abre um novo PENDING.

    Histórico nunca é apagado: o registro substituído vai para governance/history/.
    """
    path = gov_dir / "approval_record.json"
    old = read_record(path)
    binding = current_binding(ev, risk, bias)
    if old and old.get("binding", {}).get("evidence_digest") == binding["evidence_digest"] \
            and old["binding"].get("assessment_digest") == binding["assessment_digest"]:
        return old, "kept"
    supersedes = None
    if old:
        hist = gov_dir / "history"
        hist.mkdir(parents=True, exist_ok=True)
        stamp = now.strftime("%Y%m%dT%H%M%S")
        archived = hist / f"approval_record_{stamp}_{old.get('approval_status', 'unknown')}.json"
        write_record(archived, old)
        supersedes = archived.name
    rec = new_record(ev, policy, risk, bias, now, supersedes)
    write_record(path, rec)
    return rec, "created" if not old else "superseded"


def verify_approval(gov_dir: Path, ev, risk: dict, bias: dict, today: date | None = None) -> dict:
    """Confere o registro contra a evidência atual. Levanta StaleApprovalError se divergir."""
    rec = read_record(gov_dir / "approval_record.json")
    if rec is None:
        raise ApprovalRequiredError("approval_record.json não existe; rode `python -m src.governance generate`")
    b, cur = rec["binding"], current_binding(ev, risk, bias)
    diffs = [k for k in ("evidence_digest", "assessment_digest") if b.get(k) != cur[k]]
    if diffs:
        changed = sorted(f for f in cur["evidence_files"] if b["evidence_files"].get(f) != cur["evidence_files"][f])
        raise StaleApprovalError(f"vinculação divergente ({', '.join(diffs)}); arquivos alterados: {changed or '—'}")
    state = rec["approval_status"]
    today = today or date.today()
    if state in APPROVED_STATES and rec.get("review_due_date") and date.fromisoformat(rec["review_due_date"]) < today:
        return {"state": "ReviewOverdue", "record": rec}
    return {"state": state, "record": rec}


def require_approved(gov_dir: Path, ev, risk: dict, bias: dict, today: date | None = None) -> dict:
    res = verify_approval(gov_dir, ev, risk, bias, today)
    if res["state"] not in APPROVED_STATES:
        raise ApprovalRequiredError(f"estado '{res['state']}' — é necessária aprovação humana vigente")
    return res["record"]


def approve(gov_dir: Path, ev, policy: dict, risk: dict, bias: dict, approver: str, decision: str,
            comment: str = "", conditions: list[str] | None = None, today: date | None = None) -> dict:
    if decision not in DECISIONS:
        raise ApprovalRuleError(f"decisão inválida '{decision}'; use {sorted(DECISIONS)}")
    if not approver.strip():
        raise ApprovalRuleError("approver obrigatório")
    res = verify_approval(gov_dir, ev, risk, bias, today)  # StaleApprovalError se a evidência mudou
    rec = res["record"]
    if rec["approval_status"] != PENDING:
        raise ApprovalRuleError(f"registro já está '{rec['approval_status']}'; gere uma nova avaliação para decidir de novo")
    conditions = [c for c in (conditions or []) if c.strip()]
    if risk["risk_tier"] == "HIGH" and decision != "Rejected":
        if len(comment.strip()) < 20:
            raise ApprovalRuleError("tier HIGH exige comentário justificado (≥ 20 caracteres)")
        if decision == "Approved" or not conditions:
            raise ApprovalRuleError("tier HIGH só aceita 'ApprovedWithConditions' com ao menos uma condição")
    if decision == "ApprovedWithConditions" and not conditions:
        raise ApprovalRuleError("'ApprovedWithConditions' exige condições")
    today = today or date.today()
    rec.update({"approval_status": decision, "approver": approver.strip(), "comment": comment.strip(),
                "conditions": conditions, "approval_date": today.isoformat(),
                "review_due_date": (today + timedelta(days=rec["review_interval_days"])).isoformat(),
                "decided_at": datetime.now(timezone.utc).isoformat(timespec="seconds")})
    write_record(gov_dir / "approval_record.json", rec)
    return rec
