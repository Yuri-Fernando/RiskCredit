"""RiskCredit v3.1 — governança de modelo (Responsible AI): evidência de apoio, não certificação.

    python -m src.governance generate        # model/data card, viés, risco, aprovação (pendente), política, lineage
    python -m src.governance verify          # confere se a aprovação ainda vale para a evidência atual
    python -m src.governance approve --approver NOME --decision ApprovedWithConditions --comment "..." --condition "..."
"""

from src.governance.errors import (ApprovalRequiredError, ApprovalRuleError, GovernanceError,  # noqa: F401
                                   InvalidArtifactError, MissingArtifactError, StaleApprovalError)
