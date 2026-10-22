"""CLI: python -m src.governance {generate,verify,approve}."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from src.governance import GovernanceError, approval
from src.governance.run import evaluate, generate

ROOT = Path(__file__).resolve().parents[2]


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(prog="python -m src.governance")
    ap.add_argument("--root", type=Path, default=ROOT)
    sub = ap.add_subparsers(dest="cmd")
    g = sub.add_parser("generate", help="gera governance/ (aprovação nasce pendente)")
    g.add_argument("--emit-lineage", metavar="URL", help="envia eventos a um backend OpenLineage/Marquez")
    sub.add_parser("verify", help="confere a vinculação da aprovação com a evidência atual")
    a = sub.add_parser("approve", help="registra decisão humana (não autentica o aprovador)")
    a.add_argument("--approver", required=True)
    a.add_argument("--decision", required=True, choices=sorted(approval.DECISIONS))
    a.add_argument("--comment", default="")
    a.add_argument("--condition", action="append", default=[])
    args = ap.parse_args(argv)
    cmd = args.cmd or "generate"
    try:
        if cmd == "generate":
            print(json.dumps(generate(args.root, emit_lineage_url=getattr(args, "emit_lineage", None)),
                             indent=2, ensure_ascii=False))
        else:
            policy, ev, bias, risk = evaluate(args.root)
            gov = args.root / "governance"
            if cmd == "verify":
                res = approval.verify_approval(gov, ev, risk, bias)
                print(json.dumps({"state": res["state"], "risk_tier": risk["risk_tier"]}, ensure_ascii=False))
            else:
                rec = approval.approve(gov, ev, policy, risk, bias, args.approver, args.decision, args.comment,
                                       args.condition)
                print(json.dumps({k: rec[k] for k in ("approval_status", "approver", "approval_date",
                                                      "review_due_date", "conditions")}, ensure_ascii=False))
    except GovernanceError as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
