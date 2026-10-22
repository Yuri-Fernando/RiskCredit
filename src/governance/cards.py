"""model_card.md e data_card.md — renderizados a partir das evidências (nenhum número digitado à mão)."""

from __future__ import annotations

import pandas as pd

from src.data.load import data_hash, load_raw
from src.governance.evidence import Evidence


def _f(x, nd=3) -> str:
    return f"{float(x):.{nd}f}".replace(".", ",")


def _table(df: pd.DataFrame, cols: list[str], nd=3) -> str:
    head = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
    rows = []
    for _, r in df.iterrows():
        rows.append("| " + " | ".join(_f(r[c], nd) if isinstance(r[c], float) else str(r[c]) for c in cols) + " |")
    return head + "\n".join(rows) + "\n"


def render_model_card(ev: Evidence, risk: dict, bias: dict, approval_status: str) -> str:
    mc, t = ev.model_card, ev.metrics["test"]
    cc = ev.champion_table[["model", "gini", "ks", "ece", "psi_train_test", "n_features", "latency_ms_per_1k"]]
    out = [f"# Model card — {mc.get('model_name')} ({mc.get('version')})\n",
           "> Gerado por `src/governance` a partir de `artifacts/champion/` e `reports/v3/`. "
           "Evidência de apoio à governança; **não** é certificação de conformidade.\n",
           "## Identificação\n",
           f"- Champion: **{ev.champion}** · criado em {mc.get('created_at')}",
           f"- SHA-256 do artefato (`model.tar.gz`): `{mc.get('artifact_sha256')}`",
           f"- Alvo: {mc.get('target')}",
           f"- Estado de aprovação: **{approval_status}**",
           f"- Classificação de risco: **{risk['risk_tier']}** → {risk['decision_recommended']}\n",
           "## Uso pretendido e fora de escopo\n",
           f"- Uso pretendido: {mc.get('intended_use')}",
           "- Fora de escopo: concessão real de crédito, precificação regulatória, qualquer decisão sobre pessoas "
           "sem revisão humana.\n",
           "## Dados de treino\n",
           f"- Fonte: {mc.get('training_data', {}).get('source')}",
           f"- SHA-256 dos dados: `{mc.get('training_data', {}).get('sha256')}` (ver `data_card.md`)",
           f"- Features do modelo: {len(mc.get('feature_list', []))} (atributos demográficos fora do modelo)\n",
           "## Desempenho (conjunto de teste, 9.000 contas)\n",
           "| Métrica | Valor |\n|---|---|",
           *[f"| {k} | {_f(t[k], 4)} |" for k in ("auc", "gini", "ks", "pr_auc", "brier", "ece", "psi_train_test")
             if k in t],
           "",
           "### Champion × challengers\n", _table(cc, list(cc.columns)),
           "## Equidade\n",
           f"Estado: **{bias['status']}** · limiar de AIR {_f(bias['policy']['air_threshold'], 2)}\n"]
    if bias["open_findings"]:
        out += [f"- ({f['severity']}) {f['statement']}" for f in bias["open_findings"]]
        out.append("")
    out += ["Detalhes e ressalvas: `bias_assessment.json`.\n", "## Risco\n",
            f"Pontos: {risk['points']} · tier por pontos: {risk['tier_by_points']} · "
            f"pisos: {', '.join(risk['floors_applied']) or 'nenhum'}\n",
            *[f"- {e}" for e in risk["explanation"]], "", "## Limitações conhecidas\n",
            *[f"- {x}" for x in risk["limitations"]],
            "- Os lotes de monitoramento são simulados a partir do teste; não há produção real.",
            "- Premissas econômicas (LGD, receita, custo) são ilustrativas.", "",
            "## Como reproduzir\n",
            "```bash\npython run_pipeline_v3.py --governance   # pipeline + governança\n"
            "python -m src.governance generate          # só governança, sobre artefatos existentes\n```\n"]
    return "\n".join(out)


def build_data_card(ev: Evidence, policy: dict) -> dict:
    root = ev.root
    path = root / policy["_data_file"]
    raw_csv = pd.read_csv(path)
    df = load_raw(path)
    sha = data_hash(df)
    declared = ev.model_card.get("training_data", {}).get("sha256")
    n_edu = int(raw_csv["EDUCATION"].isin([0, 5, 6]).sum())
    n_mar = int((raw_csv["MARRIAGE"] == 0).sum())
    sens = {}
    for col in policy["_audit_attributes"]:
        sens[col] = {str(k): int(v) for k, v in df[col].value_counts().sort_index().items()} if col != "AGE" else {
            "min": int(df[col].min()), "max": int(df[col].max()), "median": float(df[col].median())}
    return {
        "source": ev.model_card.get("training_data", {}).get("source"), "file": policy["_data_file"],
        "rows": int(len(df)), "columns": int(df.shape[1]), "target": "default",
        "default_rate": float(df["default"].mean()), "missing_values": int(raw_csv.isna().sum().sum()),
        "sha256_pandas_hash_of_cleaned_frame": sha, "sha256_declared_in_model_card": declared,
        "hash_matches_model_card": sha == declared,
        "cleaning": {"EDUCATION {0,5,6} → 4 (outros)": n_edu, "MARRIAGE 0 → 3 (outros)": n_mar},
        "sensitive_or_audit_attributes": sens,
    }


def render_data_card(card: dict) -> str:
    ok = "sim" if card["hash_matches_model_card"] else "**NÃO — dados diferentes dos usados no treino**"
    out = ["# Data card — UCI Default of Credit Card Clients\n",
           "> Gerado por `src/governance`; estatísticas calculadas do CSV em disco.\n",
           f"- Fonte: {card['source']} · arquivo `{card['file']}`",
           f"- Linhas: {card['rows']:,}".replace(",", ".") + f" · colunas: {card['columns']} · alvo: "
           f"`{card['target']}` (taxa de default {_f(card['default_rate'] * 100, 2)}%)",
           f"- Valores ausentes: {card['missing_values']}",
           f"- Hash dos dados limpos: `{card['sha256_pandas_hash_of_cleaned_frame']}`",
           f"- Confere com o model card: {ok}\n",
           "## Limpeza aplicada (`src/data/load.py`)\n",
           *[f"- {k}: {v} linhas" for k, v in card["cleaning"].items()], "",
           "## Atributos usados só na auditoria de equidade (fora das features)\n"]
    for k, v in card["sensitive_or_audit_attributes"].items():
        out.append(f"- {k}: {v}")
    out += ["", "## Limitações\n",
            "- Taiwan, 2005 (crise de cartões): sem validade para carteira brasileira atual.",
            "- 6 meses de histórico e um único alvo; sem data de originação ou safra, logo sem OOT verdadeiro.",
            "- Sem renda, sem bureau; sem identificadores (não há dados pessoais diretos no arquivo).", ""]
    return "\n".join(out)
