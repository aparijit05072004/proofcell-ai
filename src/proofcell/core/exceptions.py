"""Exception hierarchy. Anything that should make the auditor ABSTAIN is an EvidenceError."""


class ProofCellError(Exception):
    """Base class for all project errors."""


class ConfigError(ProofCellError):
    pass


class DatasetNotFoundError(ProofCellError):
    pass


class ModelNotFoundError(ProofCellError):
    pass


class IngestionError(ProofCellError):
    pass


class UnsupportedFormatError(IngestionError):
    pass


class OCRUnavailableError(IngestionError):
    pass


class EvidenceError(ProofCellError):
    """Required evidence is missing, unreadable or contradictory -> ABSTAIN, never guess."""

    def __init__(self, message: str, missing: list[str] | None = None):
        super().__init__(message)
        self.missing = missing or []
