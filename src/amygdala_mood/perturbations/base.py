from __future__ import annotations

from abc import ABC, abstractmethod
from contextlib import AbstractContextManager
from typing import Any


class Perturbation(ABC):
    name: str

    @abstractmethod
    def apply(self, runtime: Any) -> AbstractContextManager[Any]:
        """Temporarily install the perturbation on the runtime's model."""

    @abstractmethod
    def metadata(self) -> dict[str, Any]:
        """Serializable description of the perturbation."""
