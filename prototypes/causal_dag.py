"""Минимальный причинный DAG для прикладных прототипов (Arbiter & CausalCache).

Повторяет семантику причинного порядка goldlab:
  - каждое событие имеет `id`, множество родителей `parents` (причинных предков) и полезную нагрузку `payload`;
  - `happens_before(a, b)` (a ≺ b) определяется достижимостью по направленным рёбрам `parent → child`;
  - `concurrent(a, b)` истинно, если `a ≠ b`, не `a ≺ b` и не `b ≺ a`;
  - `frontier(subset)` — антицепь максимальных (не имеющих потомков внутри `subset`) событий;
  - `frontier_hash(subset)` — детерминированный SHA-256 от отсортированных id фронтира (причинная версия, НЕ время!).
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any, Dict, FrozenSet, Iterable, List, Optional, Set


@dataclass(frozen=True)
class Event:
    id: str
    parents: FrozenSet[str] = field(default_factory=frozenset)
    node: str = "sys"
    kind: str = "event"
    payload: Dict[str, Any] = field(default_factory=dict)


class CausalDAG:
    """Направленный ациклический граф причинных событий (append-only для аудита)."""

    def __init__(self) -> None:
        self.events: Dict[str, Event] = {}
        self.order: List[str] = []
        self.children: Dict[str, Set[str]] = {}
        self._ancestors: Dict[str, FrozenSet[str]] = {}

    def add_event(
        self,
        event_id: str,
        parents: Iterable[str] = (),
        node: str = "sys",
        kind: str = "event",
        payload: Optional[Dict[str, Any]] = None,
    ) -> Event:
        if event_id in self.events:
            return self.events[event_id]
        pset = frozenset(parents)
        for p in pset:
            if p not in self.events:
                raise KeyError(f"Unknown parent event: {p}")
        ev = Event(
            id=event_id,
            parents=pset,
            node=node,
            kind=kind,
            payload=dict(payload or {}),
        )
        self.events[event_id] = ev
        self.order.append(event_id)
        self.children.setdefault(event_id, set())
        anc: Set[str] = set()
        for p in pset:
            self.children.setdefault(p, set()).add(event_id)
            anc.add(p)
            anc.update(self._ancestors[p])
        self._ancestors[event_id] = frozenset(anc)
        return ev

    def ancestors(self, event_id: str) -> FrozenSet[str]:
        return self._ancestors.get(event_id, frozenset())

    def happens_before(self, a: str, b: str) -> bool:
        """Истинно, если a ≺ b (a строго в причинном прошлом b)."""
        if a == b:
            return False
        return a in self._ancestors.get(b, frozenset())

    def concurrent(self, a: str, b: str) -> bool:
        """Истинно, если a ∥ b (события причинно независимы)."""
        if a == b:
            return False
        return (not self.happens_before(a, b)) and (not self.happens_before(b, a))

    def frontier(self, visible: Optional[Iterable[str]] = None) -> FrozenSet[str]:
        """Антицепь максимальных событий (без потомков внутри `visible`)."""
        vis = set(self.events.keys()) if visible is None else set(visible)
        non_max: Set[str] = set()
        for eid in vis:
            ev = self.events.get(eid)
            if ev is not None:
                non_max.update(p for p in ev.parents if p in vis)
        return frozenset(vis - non_max)

    def frontier_hash(self, visible: Optional[Iterable[str]] = None) -> str:
        """Причинная версия = короткий детерминированный SHA-256 от фронтира (не timestamp!)."""
        fr = sorted(self.frontier(visible))
        h = hashlib.sha256("|".join(fr).encode("utf-8")).hexdigest()[:12]
        return f"v:{h}"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "events": [
                {
                    "id": self.events[eid].id,
                    "parents": sorted(self.events[eid].parents),
                    "node": self.events[eid].node,
                    "kind": self.events[eid].kind,
                    "payload": self.events[eid].payload,
                }
                for eid in self.order
            ],
            "frontier": sorted(self.frontier()),
            "version": self.frontier_hash(),
        }
