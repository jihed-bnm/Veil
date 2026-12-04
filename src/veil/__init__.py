"""veil: keep personal data out of LLM prompts and put it back in the answers."""

from veil.engine import RedactionResult, Veil
from veil.entities import Span
from veil.vault import Vault

__all__ = ["RedactionResult", "Span", "Vault", "Veil"]
__version__ = "0.4.0"
