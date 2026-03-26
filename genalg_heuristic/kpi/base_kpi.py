"""Abstract KPI base class."""
from __future__ import annotations
from abc import ABC, abstractmethod
from typing import List, Dict, Any

from core.placement import Placement
from core.container import Container
from core.items import Item


class BaseKPI(ABC):
    """All KPIs inherit from this. Returns normalized score in [0, 1] (higher = better)."""

    name: str = "base"

    @abstractmethod
    def compute(
        self,
        placements: List[Placement],
        container: Container,
        all_items: Dict[int, Item],
        residual_items: List[Item],
    ) -> float:
        ...

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(name={self.name})"
