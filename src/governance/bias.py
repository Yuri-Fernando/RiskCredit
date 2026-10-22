"""bias_assessment.json — leitura governada da auditoria de equidade (reports/v3/fairness_*.csv).

Sinaliza, não corrige: o projeto não ajusta limiar por grupo; achados abertos vão para revisão de política.
"""

from __future__ import annotations

import math

from src.governance.evidence import Evidence


def _num(x):
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else float(x)


def assess_bias(ev: Evidence, policy: dict) -> dict:
    thr = policy["fairness"]["air_threshold"]
    min_n = policy["fairness"]["min_group_size"]
    cal_max = policy["fairness"]["calibration_gap_pp_max"]
    attributes, findings = {}, []

    for attr, df in sorted(ev.fairness.items()):
        ref = str(df["reference_group"].iloc[0])
        groups = []
        for _, r in df.iterrows():
            air, lo, hi, n = float(r["air"]), float(r["air_ci_low"]), float(r["air_ci_high"]), int(r["n"])
            flags = []
            below = air < thr
            significant = hi < thr
            if below and n >= min_n:
                flags.append("AIR_BELOW_THRESHOLD_SIGNIFICANT" if significant else "AIR_BELOW_THRESHOLD_CI_INCLUDES_THRESHOLD")
            elif below:
                flags.append("AIR_BELOW_THRESHOLD_LOW_SAMPLE")
            if n < min_n:
                flags.append("LOW_SAMPLE")
            gap = float(r["calibration_gap_pp"])
            if abs(gap) > cal_max:
                flags.append("CALIBRATION_GAP_ABOVE_LIMIT")
            g = {"group": str(r["group"]), "n": n, "is_reference": str(r["group"]) == ref,
                 "approval_rate": float(r["approval_rate"]), "air": air, "air_ci": [lo, hi],
                 "tpr_bad_rejected": _num(r["tpr_bad_rejected"]), "fpr_good_rejected": _num(r["fpr_good_rejected"]),
                 "mean_pd": float(r["mean_pd"]), "observed_bad_rate": float(r["observed_bad_rate"]),
                 "calibration_gap_pp": gap, "flags": flags}
            groups.append(g)
            if any(f.startswith("AIR_BELOW") for f in flags) and not g["is_reference"]:
                findings.append({
                    "attribute": attr, "group": g["group"], "reference": ref, "n": n, "air": air, "air_ci": [lo, hi],
                    "severity": ("low_sample" if n < min_n else "significant" if significant else "indicative"),
                    "statement": (f"AIR {air:.3f} (IC 95% {lo:.3f}–{hi:.3f}) abaixo de {thr:.2f} "
                                  f"para '{g['group']}' vs '{ref}' (n={n})"),
                    "status": "OPEN_INVESTIGATION"})
        non_ref = [g for g in groups if not g["is_reference"]]
        attributes[attr] = {
            "reference_group": ref, "groups": groups,
            "min_air": min((g["air"] for g in non_ref), default=None),
            "fpr_gap_pp": round(100 * float(df["fpr_good_rejected"].max() - df["fpr_good_rejected"].min()), 2),
            "tpr_gap_pp": round(100 * float(df["tpr_bad_rejected"].max() - df["tpr_bad_rejected"].min()), 2)}

    findings.sort(key=lambda f: (f["severity"] != "significant", f["air"]))
    return {
        "schema_version": "bias-assessment/1.0",
        "model": ev.model_card.get("model_name"), "model_version": ev.model_card.get("version"),
        "method": "razão de impacto adverso (AIR) sobre taxa de aprovação no limiar de lucro do champion; "
                  "IC 95% por bootstrap (src/fairness/audit.py)",
        "policy": {"air_threshold": thr, "min_group_size": min_n, "calibration_gap_pp_max": cal_max},
        "protected_attributes_in_model": False,
        "attributes": attributes,
        "open_findings": findings,
        "status": "OPEN_INVESTIGATION" if findings else "NO_OPEN_FINDINGS",
        "caveats": [
            "A auditoria cobre sexo, idade (faixas) e escolaridade; estado civil não é auditado aqui.",
            "Atributos protegidos ficam fora das features, mas o resultado mostra disparidade — o README registra a "
            "hipótese de proxy (limite menor, histórico curto, mais atrasos); a causa NÃO é testada neste módulo.",
            "Nenhum ajuste de limiar por grupo foi aplicado; a decisão cabe à revisão de política.",
            "Dataset de Taiwan/2005: AIR descreve este conjunto, não uma carteira brasileira atual.",
        ],
    }
