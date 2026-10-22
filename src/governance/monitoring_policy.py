"""monitoring_policy.yaml — limiares e ações de monitoramento derivados da config e da avaliação."""

from __future__ import annotations

import yaml

HEADER = (
    "# Gerado por src/governance (não editar à mão — edite configs/governance.yaml e configs/v3.yaml).\n"
    "# STATUS: política PROPOSTA. Nenhum sistema em execução a aplica; os lotes de produção do projeto são\n"
    "# simulados a partir do conjunto de teste (UCI não tem série temporal).\n"
)


def build_monitoring_policy(ev, policy: dict, risk: dict) -> dict:
    m, f = policy["monitoring"], policy["fairness"]
    row = ev.champion_row()
    tier = risk["risk_tier"]
    return {
        "schema_version": "monitoring-policy/1.0",
        "policy_status": "proposed_not_enforced",
        "model": {"name": ev.model_card.get("model_name"), "version": ev.model_card.get("version"),
                  "champion": ev.champion, "risk_tier": tier},
        "drift": {
            "score_psi": {"green_below": m["psi_green"], "amber_below": m["psi_amber"], "red_at_or_above": m["psi_amber"]},
            "feature_psi": {"green_below": m["psi_green"], "amber_below": m["psi_amber"]},
            "feature_csi_woe": "acompanhado junto do PSI (reports/v3/monitoring_features.csv)",
            "baseline": "artifacts/champion/reference_profile.json",
        },
        "performance": {
            "gini_drop_max": m["gini_drop_max"], "baseline_gini_test": round(float(ev.metrics["test"]["gini"]), 4),
            "calibration": {"ece_max": 0.02, "baseline_ece": round(float(row["ece"]), 4),
                            "origem_do_limite": "critério do champion/challenger (src/models/champion_challenger.py)"},
        },
        "fairness": {"air_min": f["air_threshold"], "min_group_size": f["min_group_size"],
                     "calibration_gap_pp_max": f["calibration_gap_pp_max"],
                     "attributes_audited": sorted(ev.fairness)},
        "escalation": {
            "green": "registrar no relatório periódico",
            "amber": "investigar causa; reexecutar auditoria de equidade; decisão do responsável técnico",
            "red": "suspender promoção do modelo; revisão humana; revalidação antes de novo uso",
        },
        "revalidation_triggers": [
            "mudança do hash dos dados de treino (model_card.training_data.sha256)",
            "troca de champion ou de versão do modelo",
            "alerta vermelho de PSI do score ou queda de Gini acima do limite",
            "AIR abaixo do limiar em qualquer grupo com amostra suficiente",
            "prazo de revisão vencido (approval_record.review_due_date)",
        ],
        "review_interval_days": policy["review_interval_days"][tier],
        "owners": policy["ownership"],
    }


def render_monitoring_policy(doc: dict) -> str:
    return HEADER + yaml.safe_dump(doc, sort_keys=False, allow_unicode=True, width=100)
