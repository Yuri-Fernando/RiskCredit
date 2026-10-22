"""Testes da governança v3.1 — valores vêm dos artefatos reais (comparados com leitura independente)."""

import dataclasses
import inspect
import json
import shutil
import sys
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.governance import (ApprovalRequiredError, ApprovalRuleError, InvalidArtifactError,  # noqa: E402
                            MissingArtifactError, StaleApprovalError, approval, lineage)
from src.governance.__main__ import main as cli_main  # noqa: E402
from src.governance.bias import assess_bias  # noqa: E402
from src.governance.evidence import load_evidence, sha256_file  # noqa: E402
from src.governance.policy import load_policy  # noqa: E402
from src.governance.risk import assess_risk  # noqa: E402
from src.governance.run import evaluate, generate  # noqa: E402

COPY = ["reports/v3/champion_challenger.csv", "reports/v3/monitoring_batches.csv", "reports/v3/monitoring_features.csv",
        "reports/v3/fairness_age_band.csv", "reports/v3/fairness_sex.csv", "reports/v3/fairness_education.csv",
        "artifacts/champion/metrics.json", "artifacts/champion/model_card.json",
        "artifacts/champion/feature_schema.json", "artifacts/champion/reference_profile.json",
        "configs/v3.yaml", "configs/governance.yaml", "UCI_Credit_Card.csv"]
NOW = datetime(2026, 10, 20, 12, 0, tzinfo=timezone.utc)


@pytest.fixture()
def repo(tmp_path):
    for rel in COPY:
        dst = tmp_path / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / rel, dst)
    return tmp_path


@pytest.fixture(scope="module")
def real():
    policy = load_policy(ROOT)
    ev = load_evidence(ROOT)
    bias = assess_bias(ev, policy)
    return policy, ev, bias, assess_risk(ev, policy, bias)


def _with_air(ev, attr, group, air, lo, hi, n=None):
    df = ev.fairness[attr].copy()
    m = df["group"] == group
    df.loc[m, ["air", "air_ci_low", "air_ci_high"]] = [air, lo, hi]
    if n is not None:
        df.loc[m, "n"] = n
    return dataclasses.replace(ev, fairness={**ev.fairness, attr: df})


# ---------- valores vêm dos artefatos ----------

def test_bias_matches_fairness_csv_independent_read(real):
    _, ev, bias, _ = real
    for attr in ("age_band", "sex", "education"):
        csv = pd.read_csv(ROOT / f"reports/v3/fairness_{attr}.csv").set_index("group")
        for g in bias["attributes"][attr]["groups"]:
            assert g["air"] == pytest.approx(csv.loc[g["group"], "air"])
            assert g["n"] == csv.loc[g["group"], "n"]


def test_open_finding_is_lowest_air_group_in_csv(real):
    _, ev, bias, risk = real
    csv = pd.concat(pd.read_csv(p) for p in sorted((ROOT / "reports/v3").glob("fairness_*.csv")))
    worst = csv.loc[csv["air"].idxmin()]
    top = bias["open_findings"][0]
    assert top["group"] == worst["group"] and top["air"] == pytest.approx(worst["air"])
    assert top["severity"] == "significant" and bias["status"] == "OPEN_INVESTIGATION"
    assert risk["risk_tier"] == "HIGH" and "FAIR_SIGNIFICANT" in risk["floors_applied"]


def test_risk_numbers_come_from_champion_table(real):
    _, ev, _, risk = real
    row = pd.read_csv(ROOT / "reports/v3/champion_challenger.csv").set_index("model").loc[ev.champion]
    cal = next(r for r in risk["rules"] if r["id"] == "CALIBRATION")
    assert cal["values"]["ece"] == pytest.approx(row["ece"]) and cal["triggered"] == (not bool(row["passes_calibration"]))


# ---------- o tier muda com a evidência ----------

def test_tier_drops_when_air_recovers(real):
    policy, ev, _, _ = real
    fixed = _with_air(ev, "age_band", "≤25", 0.95, 0.90, 1.00)
    risk = assess_risk(fixed, policy)
    assert risk["risk_tier"] == "LOW" and risk["points"] == 1 and not risk["floors_applied"]


def test_tier_limited_when_air_below_but_ci_includes_threshold(real):
    policy, ev, _, _ = real
    risk = assess_risk(_with_air(ev, "age_band", "≤25", 0.74, 0.66, 0.84), policy)
    assert risk["risk_tier"] == "LIMITED" and risk["points"] == 3 and not risk["floors_applied"]


def test_tier_high_when_air_significantly_below(real):
    policy, ev, _, _ = real
    assert assess_risk(_with_air(ev, "age_band", "≤25", 0.70, 0.60, 0.78), policy)["risk_tier"] == "HIGH"


def test_low_sample_group_below_air_does_not_score(real):
    policy, ev, _, _ = real
    small = _with_air(ev, "age_band", "≤25", 0.5, 0.4, 0.6, n=50)
    risk = assess_risk(small, policy)
    assert risk["risk_tier"] == "LOW" and risk["points"] == 1  # só OOT_MISSING
    bias = assess_bias(small, policy)
    grp = next(g for g in bias["attributes"]["age_band"]["groups"] if g["group"] == "≤25")
    assert "AIR_BELOW_THRESHOLD_LOW_SAMPLE" in grp["flags"]
    assert bias["open_findings"][0]["severity"] == "low_sample"  # visível, mas sem pontuar


def test_real_decisions_floor_forces_high(real):
    policy, ev, _, _ = real
    clean = _with_air(ev, "age_band", "≤25", 0.95, 0.90, 1.0)
    policy = {**policy, "deployment": {"real_decisions": True}}
    assert assess_risk(clean, policy)["risk_tier"] == "HIGH"


def test_calibration_failure_adds_points(real):
    policy, ev, _, _ = real
    clean = _with_air(ev, "age_band", "≤25", 0.95, 0.90, 1.0)
    t = clean.champion_table.copy()
    t.loc[t["model"] == clean.champion, "passes_calibration"] = False
    risk = assess_risk(dataclasses.replace(clean, champion_table=t), policy)
    assert risk["points"] == 3 and risk["risk_tier"] == "LIMITED"


def test_simulated_shock_batches_do_not_score_but_real_red_does(real):
    policy, ev, _, _ = real
    clean = _with_air(ev, "age_band", "≤25", 0.95, 0.90, 1.0)
    base = assess_risk(clean, policy)
    assert next(r for r in base["rules"] if r["id"] == "INFO_SIMULATED_SHOCKS")["values"]["simulated_batches"]
    mb = clean.monitoring_batches.copy()
    mb.loc[0, ["score_alert", "score_psi"]] = ["red", 0.4]  # lote não simulado em vermelho
    risk = assess_risk(dataclasses.replace(clean, monitoring_batches=mb), policy)
    assert next(r for r in risk["rules"] if r["id"] == "MONITOR_SCORE_RED")["triggered"] and risk["points"] == 4


# ---------- artefato ausente / inválido → erro tipado ----------

def test_missing_artifact_raises_typed_error(repo):
    (repo / "artifacts/champion/metrics.json").unlink()
    with pytest.raises(MissingArtifactError) as e:
        load_evidence(repo)
    assert "artifacts/champion/metrics.json" in e.value.missing


def test_missing_fairness_reports(repo):
    for p in (repo / "reports/v3").glob("fairness_*.csv"):
        p.unlink()
    with pytest.raises(MissingArtifactError):
        load_evidence(repo)


def test_invalid_json_and_columns_raise_invalid_artifact(repo):
    (repo / "artifacts/champion/model_card.json").write_text("{nao é json", encoding="utf-8")
    with pytest.raises(InvalidArtifactError):
        load_evidence(repo)
    shutil.copy2(ROOT / "artifacts/champion/model_card.json", repo / "artifacts/champion/model_card.json")
    pd.DataFrame({"group": ["a"]}).to_csv(repo / "reports/v3/fairness_sex.csv", index=False)
    with pytest.raises(InvalidArtifactError):
        load_evidence(repo)


def test_cli_returns_2_on_missing_artifact(repo, capsys):
    (repo / "reports/v3/monitoring_batches.csv").unlink()
    assert cli_main(["--root", str(repo), "generate"]) == 2
    assert "MissingArtifactError" in capsys.readouterr().err


# ---------- aprovação vinculada ao hash ----------

def test_generate_creates_pending_record_and_all_files(repo):
    res = generate(repo, now=NOW)
    gov = repo / "governance"
    for name in res["files"]:
        assert (gov / name).exists(), name
    rec = json.loads((gov / "approval_record.json").read_text(encoding="utf-8"))
    assert rec["approval_status"] == "PendingManualApproval" and rec["approval_date"] is None
    assert rec["risk_tier"] == "HIGH" and rec["owner"] and rec["business_owner"] and rec["technical_owner"]
    assert set(rec["binding"]["evidence_files"]) >= {"reports/v3/fairness_age_band.csv", "artifacts/champion/metrics.json"}
    assert rec["binding"]["evidence_files"]["artifacts/champion/metrics.json"] == \
        sha256_file(repo / "artifacts/champion/metrics.json")
    assert res["data_hash_matches_model_card"] is True


def test_approve_flow_and_review_due_date(repo):
    generate(repo, now=NOW)
    policy, ev, bias, risk = evaluate(repo)
    gov = repo / "governance"
    with pytest.raises(ApprovalRequiredError):
        approval.require_approved(gov, ev, risk, bias)
    with pytest.raises(ApprovalRuleError):  # HIGH não aceita 'Approved' simples
        approval.approve(gov, ev, policy, risk, bias, "alguem", "Approved", "justificativa longa o bastante aqui")
    with pytest.raises(ApprovalRuleError):  # sem comentário
        approval.approve(gov, ev, policy, risk, bias, "alguem", "ApprovedWithConditions", "curto", ["c1"])
    day = date(2026, 10, 20)
    rec = approval.approve(gov, ev, policy, risk, bias, "alguem", "ApprovedWithConditions",
                           "uso restrito a simulação; achado de idade segue em investigação", ["não usar em decisão real"],
                           today=day)
    assert rec["approval_status"] == "ApprovedWithConditions" and rec["approval_date"] == "2026-10-20"
    assert rec["review_due_date"] == (day + timedelta(days=policy["review_interval_days"]["HIGH"])).isoformat()
    assert approval.require_approved(gov, ev, risk, bias, today=day)["approver"] == "alguem"
    with pytest.raises(ApprovalRuleError):  # não decide duas vezes o mesmo registro
        approval.approve(gov, ev, policy, risk, bias, "outro", "Rejected", today=day)
    late = approval.verify_approval(gov, ev, risk, bias, today=day + timedelta(days=91))
    assert late["state"] == "ReviewOverdue"


def test_regenerate_same_evidence_keeps_approved_record(repo):
    generate(repo, now=NOW)
    policy, ev, bias, risk = evaluate(repo)
    approval.approve(repo / "governance", ev, policy, risk, bias, "alguem", "Rejected", today=date(2026, 10, 20))
    res = generate(repo, now=NOW + timedelta(days=1))
    assert res["approval_record"] == "kept" and res["approval_status"] == "Rejected"
    assert not (repo / "governance" / "history").exists()


def test_stale_approval_when_evidence_changes(repo):
    generate(repo, now=NOW)
    policy, ev, bias, risk = evaluate(repo)
    gov = repo / "governance"
    approval.approve(gov, ev, policy, risk, bias, "alguem", "Rejected", today=date(2026, 10, 20))
    f = repo / "reports/v3/fairness_sex.csv"
    df = pd.read_csv(f)
    df.loc[0, "approval_rate"] += 0.01  # evidência mudou
    df.to_csv(f, index=False)
    policy2, ev2, bias2, risk2 = evaluate(repo)
    with pytest.raises(StaleApprovalError) as e:
        approval.verify_approval(gov, ev2, risk2, bias2)
    assert "fairness_sex.csv" in str(e.value)
    with pytest.raises(StaleApprovalError):
        approval.require_approved(gov, ev2, risk2, bias2)
    res = generate(repo, now=NOW + timedelta(days=2))  # nova avaliação: arquiva o registro antigo
    assert res["approval_record"] == "superseded" and res["approval_status"] == "PendingManualApproval"
    archived = list((gov / "history").glob("approval_record_*_Rejected.json"))
    assert len(archived) == 1
    new = json.loads((gov / "approval_record.json").read_text(encoding="utf-8"))
    assert new["supersedes"] == archived[0].name


def test_data_card_flags_changed_dataset(repo):
    csv = repo / "UCI_Credit_Card.csv"
    df = pd.read_csv(csv)
    df.loc[0, "LIMIT_BAL"] += 1
    df.to_csv(csv, index=False)
    assert generate(repo, now=NOW)["data_hash_matches_model_card"] is False
    assert "NÃO" in (repo / "governance" / "data_card.md").read_text(encoding="utf-8")


# ---------- lineage OpenLineage ----------

def test_lineage_events_are_valid_and_chained(repo):
    generate(repo, now=NOW)
    events = [json.loads(l) for l in (repo / "governance/lineage/openlineage_events.jsonl").read_text(
        encoding="utf-8").splitlines()]
    assert len(events) == 7
    for e in events:
        assert lineage.validate_run_event(e) == [], e["job"]["name"]
    jobs = [e["job"]["name"] for e in events]
    assert jobs[0] == "load_and_engineer" and jobs[-1] == "governance_assess"
    for prev, nxt in zip(events, events[1:-1]):  # cada etapa consome algo que a anterior (ou o split) produziu
        produced = {o["name"] for e in events[: events.index(nxt)] for o in e["outputs"]}
        assert {i["name"] for i in nxt["inputs"]} & produced, nxt["job"]["name"]
    raw = events[0]["inputs"][0]
    assert raw["facets"]["riskcredit_file"]["sha256"] == sha256_file(repo / "UCI_Credit_Card.csv")
    split = {o["name"]: o["facets"]["riskcredit_dataset"]["rowCount"] for o in events[1]["outputs"]}
    assert split == {"train": 21000, "test": 9000}
    assert len({e["run"]["facets"]["parent"]["run"]["runId"] for e in events}) == 1


def test_lineage_runids_are_deterministic_for_same_evidence(repo):
    generate(repo, now=NOW)
    first = [json.loads(l)["run"]["runId"] for l in (repo / "governance/lineage/openlineage_events.jsonl")
             .read_text(encoding="utf-8").splitlines()]
    generate(repo, now=NOW + timedelta(hours=1))
    second = [json.loads(l)["run"]["runId"] for l in (repo / "governance/lineage/openlineage_events.jsonl")
              .read_text(encoding="utf-8").splitlines()]
    assert first == second


def test_validate_run_event_rejects_malformed(repo, tmp_path):
    generate(repo, now=NOW)
    e = json.loads((repo / "governance/lineage/openlineage_events.jsonl").read_text(encoding="utf-8").splitlines()[0])
    bad = json.loads(json.dumps(e))
    bad["run"]["runId"] = "não-é-uuid"
    bad["eventType"] = "DONE"
    bad["eventTime"] = "ontem"
    del bad["job"]["name"]
    bad["outputs"][0].pop("namespace")
    errs = lineage.validate_run_event(bad)
    assert len(errs) >= 5
    with pytest.raises(ValueError):
        lineage.write_jsonl(tmp_path / "x.jsonl", [bad])


# ---------- política e integração ----------

def test_monitoring_policy_thresholds_follow_config(repo):
    generate(repo, now=NOW)
    pol = yaml.safe_load((repo / "governance/monitoring_policy.yaml").read_text(encoding="utf-8"))
    v3 = yaml.safe_load((ROOT / "configs/v3.yaml").read_text(encoding="utf-8"))
    th = v3["monitoring"]["thresholds"]
    assert pol["drift"]["score_psi"]["green_below"] == th["green"] and pol["drift"]["score_psi"]["amber_below"] == th["amber"]
    assert pol["policy_status"] == "proposed_not_enforced" and pol["model"]["risk_tier"] == "HIGH"
    assert pol["review_interval_days"] == 90


def test_pipeline_governance_flag_is_opt_in():
    src = (ROOT / "run_pipeline_v3.py").read_text(encoding="utf-8")
    assert '"--governance"' in src and 'action="store_true"' in src
    import ast
    main_fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "main")
    assert ast.literal_eval(main_fn.args.defaults[0]) is False
    assert "if governance:" in inspect.cleandoc(src)
