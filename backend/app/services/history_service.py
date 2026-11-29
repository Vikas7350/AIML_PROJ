"""In-memory bounded prediction history service."""

from __future__ import annotations

from collections import deque
from threading import Lock
from typing import Deque, List

from app.schemas.prediction import PredictionResponse


class HistoryService:
    """Stores recent predictions in memory for dashboard/API retrieval."""

    def __init__(self, max_items: int = 500) -> None:
        self.max_items = int(max_items)
        self._items: Deque[PredictionResponse] = deque(maxlen=self.max_items)
        self._lock = Lock()

    def add(self, item: PredictionResponse) -> None:
        with self._lock:
            self._items.append(item)

    def list_recent(self, limit: int = 50) -> List[PredictionResponse]:
        with self._lock:
            items = list(self._items)
        if limit <= 0:
            return []
        return list(reversed(items))[:limit]

    def clear(self) -> None:
        with self._lock:
            self._items.clear()
