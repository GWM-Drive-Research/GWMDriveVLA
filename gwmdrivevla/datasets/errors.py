"""Dataset-specific exceptions with actionable messages."""


class DatasetError(RuntimeError):
    """Base class for Dataset subsystem errors."""


class DatasetConfigError(DatasetError, ValueError):
    """Raised when Dataset configuration is inconsistent."""


class DatasetFormatError(DatasetError, ValueError):
    """Raised when a source record violates the documented format."""


class MissingDataError(DatasetError, FileNotFoundError):
    """Raised when requested source data or annotations are unavailable."""


class MissingDependencyError(DatasetError, ImportError):
    """Raised when an optional reader dependency is unavailable."""


class SplitError(DatasetConfigError):
    """Raised when source samples and an official split disagree."""
