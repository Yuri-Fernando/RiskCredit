"""Política de governança: configs/governance.yaml (+ PSI de configs/v3.yaml como fonte única)."""

from __future__ import annotations

import copy
from pathlib import Path

import yaml

DEFAULTS: dict = {
    "fairness": {"air_threshold": 0.80, "min_group_size": 200, "calibration_gap_pp_max": 5.0},
    "monitoring": {"gini_drop_max": 0.05, "simulated_batch_markers": ["choque"]},
    "validation": {"require_oot": True},
    "deployment": {"real_decisions": False},
    "risk_tiers": {"high_min_points": 5, "limited_min_points": 2},
    "review_interval_days": {"HIGH": 90, "LIMITED": 180, "LOW": 365},
    "ownership": {"owner": "não definido", "business_owner": "não definido", "technical_owner": "não definido"},
}


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_policy(root: Path) -> dict:
    root = Path(root)
    gov_file = root / "configs" / "governance.yaml"
    pol = _merge(DEFAULTS, yaml.safe_load(gov_file.read_text(encoding="utf-8")) if gov_file.exists() else {})
    v3 = yaml.safe_load((root / "configs" / "v3.yaml").read_text(encoding="utf-8"))
    th = v3["monitoring"]["thresholds"]
    pol["monitoring"]["psi_green"] = float(th["green"])
    pol["monitoring"]["psi_amber"] = float(th["amber"])
    pol["_data_file"] = v3["data"]["file"]
    pol["_audit_attributes"] = list(v3["data"]["audit_attributes"])
    return pol
