"""Erros tipados do módulo de governança — nunca degradar em silêncio."""

from __future__ import annotations


class GovernanceError(Exception):
    """Base de todos os erros de governança."""


class MissingArtifactError(GovernanceError):
    """Artefato de evidência ausente (rode `python run_pipeline_v3.py` antes)."""

    def __init__(self, missing: list[str]):
        self.missing = sorted(missing)
        super().__init__("artefatos de evidência ausentes: " + ", ".join(self.missing))


class InvalidArtifactError(GovernanceError):
    """Artefato existe mas não tem o conteúdo esperado."""


class StaleApprovalError(GovernanceError):
    """A evidência ou a avaliação mudou depois que o registro de aprovação foi gerado."""


class ApprovalRequiredError(GovernanceError):
    """Uso exige aprovação humana vigente e ela não existe."""


class ApprovalRuleError(GovernanceError):
    """Decisão de aprovação viola uma regra da política (ex.: tier HIGH sem condições)."""
