"""Domain exceptions for alice-eye."""


class AliceEyeError(Exception):
    """Base exception for all alice-eye errors."""


class ConfigError(AliceEyeError):
    """Raised when configuration files or settings are invalid."""


class InstrumentRegistrationError(AliceEyeError):
    """Raised when registering or looking up an instrument fails."""


class AdapterError(AliceEyeError):
    """Raised when an instrument adapter fails to connect or poll."""


class PipelineBackpressureError(AliceEyeError):
    """Raised when the ingestion pipeline rejects or cannot enqueue observations."""
