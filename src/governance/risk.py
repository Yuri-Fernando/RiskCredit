"""risk_assessment.json — classificação de risco do modelo, determinística e explicável.

Cada regra devolve os valores que a acionaram e o arquivo de origem. Os pontos somam um tier
(LOW / LIMITED / HIGH); regras de piso (hard floor) impõem HIGH independentemente da soma.
É evidência de apoio à governança — não é parecer jurídico nem certificação de conformidade.
"""

from __future__ import annotations

from src.governance.bias import assess_bias
from src.governance.evidence import Evidence

TIERS = ["LOW", "LIMITED", "HIGH"]
DECISION = {"HIGH": "HUMAN_REVIEW_REQUIRED", "LIMITED": "APPROVAL_WITH_MONITORING", "LOW": "APPROVAL_STANDARD"}


def _rule(rid, title, points, triggered, values, source, floor=None):
    return {"id": rid, "title": title, "triggered": bool(triggered), "points": points if triggered else 0,
            "max_points": points, "hard_floor": floor if triggered else None, "values": values, "source": source}


def evaluate_rules(ev: Evidence, policy: dict, bias: dict | None = None) -> list[dict]:
    bias = bias or assess_bias(ev, policy)
    rules = []
    sig = [f for f in bias["open_findings"] if f["severity"] == "significant"]
    ind = [f for f in bias["open_findings"] if f["severity"] == "indicative"]
    rules.append(_rule("FAIR_SIGNIFICANT", "AIR abaixo do limiar com IC inteiro abaixo (amostra suficiente)", 3, sig,
                       [f["statement"] for f in sig], "reports/v3/fairness_*.csv", floor="HIGH"))
    rules.append(_rule("FAIR_INDICATIVE", "AIR pontual abaixo do limiar, IC inclui o limiar", 2,
                       ind and not sig, [f["statement"] for f in ind], "reports/v3/fairness_*.csv"))

    row = ev.champion_row()
    rules.append(_rule("CALIBRATION", "champion não passa no critério de calibração (ECE)", 2,
                       not bool(row["passes_calibration"]), {"ece": float(row["ece"])},
                       "reports/v3/champion_challenger.csv"))
    rules.append(_rule("STABILITY", "champion não passa no critério de estabilidade (PSI treino→teste)", 2,
                       not bool(row["passes_stability"]), {"psi_train_test": float(row["psi_train_test"])},
                       "reports/v3/champion_challenger.csv"))

    mk = policy["monitoring"]["simulated_batch_markers"]
    mb = ev.monitoring_batches
    real = mb[~mb["batch"].astype(str).apply(lambda b: any(m in b for m in mk))]
    sim = mb.drop(real.index)
    red = real[real["score_alert"] == "red"]
    amber = real[real["score_alert"] == "amber"]
    rules.append(_rule("MONITOR_SCORE_RED", "PSI do score em lote não simulado no nível vermelho", 3, len(red) > 0,
                       red[["batch", "score_psi"]].to_dict("records"), "reports/v3/monitoring_batches.csv"))
    rules.append(_rule("MONITOR_SCORE_AMBER", "PSI do score em lote não simulado no nível âmbar", 1,
                       len(amber) > 0 and len(red) == 0, amber[["batch", "score_psi"]].to_dict("records"),
                       "reports/v3/monitoring_batches.csv"))
    test_gini = float(ev.metrics["test"]["gini"])
    drop = (test_gini - real["perf_gini"]).clip(lower=0) if len(real) else real["perf_gini"]
    worst = float(drop.max()) if len(real) else 0.0
    rules.append(_rule("PERFORMANCE_DROP", "queda de Gini em lote não simulado acima do limite", 2,
                       worst > policy["monitoring"]["gini_drop_max"],
                       {"max_gini_drop": round(worst, 4), "limit": policy["monitoring"]["gini_drop_max"]},
                       "reports/v3/monitoring_batches.csv"))

    lim = [str(x) for x in ev.model_card.get("limitations", [])]
    oot = [x for x in lim if "oot" in x.lower()]
    rules.append(_rule("OOT_MISSING", "validação fora do tempo (OOT) ausente, registrada no model card", 1,
                       policy["validation"]["require_oot"] and oot, oot, "artifacts/champion/model_card.json"))
    rules.append(_rule("DOMAIN_REAL_DECISIONS", "uso em decisões reais de crédito a pessoas naturais", 0,
                       policy["deployment"]["real_decisions"],
                       {"deployment.real_decisions": policy["deployment"]["real_decisions"]},
                       "configs/governance.yaml", floor="HIGH"))
    rules.append({"id": "INFO_SIMULATED_SHOCKS", "title": "choques simulados (capacidade de detecção, sem pontuar)",
                  "triggered": False, "points": 0, "max_points": 0, "hard_floor": None,
                  "values": {"simulated_batches": sim["batch"].tolist(),
                             "alerts": sim[["batch", "score_alert"]].to_dict("records"),
                             "red_features_in_simulated": sorted(
                                 ev.monitoring_features[(ev.monitoring_features["alert"] == "red") &
                                                        ev.monitoring_features["batch"].isin(sim["batch"])]
                                 ["feature"].unique().tolist())},
                  "source": "reports/v3/monitoring_*.csv"})
    return rules


def classify(rules: list[dict], policy: dict) -> dict:
    points = sum(r["points"] for r in rules)
    floors = sorted({r["hard_floor"] for r in rules if r["hard_floor"]}, key=TIERS.index)
    by_points = ("HIGH" if points >= policy["risk_tiers"]["high_min_points"]
                 else "LIMITED" if points >= policy["risk_tiers"]["limited_min_points"] else "LOW")
    tier = max([by_points] + floors, key=TIERS.index)
    return {"tier": tier, "tier_by_points": by_points, "points": points,
            "floors_applied": [r["id"] for r in rules if r["hard_floor"]]}


FRAMEWORK_MAPPING = {
    "disclaimer": "Mapeamento documental de apoio. Não constitui parecer jurídico, certificação nem declaração "
                  "de conformidade.",
    "NIST_AI_RMF": {"GOVERN": ["configs/governance.yaml", "approval_record.json (responsáveis, revisão periódica)"],
                    "MAP": ["model_card.md (uso pretendido, limitações)", "data_card.md"],
                    "MEASURE": ["bias_assessment.json", "reports/v3/champion_challenger.csv",
                                "reports/v3/monitoring_*.csv"],
                    "MANAGE": ["monitoring_policy.yaml", "approval_record.json (condições, prazo de revisão)"]},
    "EU_AI_Act": "Avaliação de solvência de pessoas naturais consta entre os usos de alto risco do Anexo III; "
                 "este projeto é PoC sem decisões reais (piso HIGH ativado por deployment.real_decisions).",
    "LGPD": "Art. 20 (revisão de decisões automatizadas): reason codes do scorecard e revisão humana descritos "
            "no model card; atributos sensíveis fora das features.",
    "DAMA_DMBOK": "Linhagem em lineage/openlineage_events.jsonl; hash dos dados no data_card.md.",
}


def assess_risk(ev: Evidence, policy: dict, bias: dict | None = None) -> dict:
    rules = evaluate_rules(ev, policy, bias)
    cls = classify(rules, policy)
    triggered = [r for r in rules if r["triggered"]]
    return {
        "schema_version": "risk-assessment/1.0",
        "model": ev.model_card.get("model_name"), "model_version": ev.model_card.get("version"),
        "champion": ev.champion,
        "risk_tier": cls["tier"], "tier_by_points": cls["tier_by_points"], "points": cls["points"],
        "thresholds": policy["risk_tiers"], "floors_applied": cls["floors_applied"],
        "decision_recommended": DECISION[cls["tier"]],
        "explanation": [f"{r['id']}: {r['title']} (+{r['points']} pts)" +
                        (f" [piso {r['hard_floor']}]" if r["hard_floor"] else "") for r in triggered]
                       or ["nenhuma regra acionada"],
        "rules": rules,
        "intended_use": ev.model_card.get("intended_use"),
        "limitations": ev.model_card.get("limitations", []),
        "framework_mapping": FRAMEWORK_MAPPING,
    }
