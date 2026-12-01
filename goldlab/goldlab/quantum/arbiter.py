"""Причинный DAG-арбитр feedforward на реальном частичном порядке R кристалла Z[τ]¹⁰."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

from scipy import sparse


class CausalOrderError(RuntimeError):
    """Исключение при попытке выполнить операцию в нарушение happens-before (a ⊀ b)."""


@dataclass(frozen=True)
class ArbiterEvent:
    event_id: int
    kind: str
    parents: Tuple[int, ...]
    payload: Dict[str, Any]


class FeedforwardArbiter:
    """Арбитр классического управления: измерение → решение → коррекция → чтение.

    Каждое событие проверяется строго по матрице причинного порядка R кристалла.
    """

    def __init__(self, relation: sparse.spmatrix | Any):
        self.R = relation
        self.log: List[ArbiterEvent] = []

    def precedes(self, earlier: int, later: int) -> bool:
        return bool(self.R[earlier, later])

    def require(self, earlier: int, later: int) -> None:
        if not self.precedes(earlier, later):
            raise CausalOrderError(f"Нарушен причинный порядок кристалла: {earlier} ⊀ {later}")

    def append(self, event_id: int, kind: str, parents: Tuple[int, ...], payload: Dict[str, Any]) -> ArbiterEvent:
        for parent in parents:
            self.require(parent, event_id)
        ev = ArbiterEvent(event_id=int(event_id), kind=kind, parents=tuple(int(p) for p in parents), payload=dict(payload))
        self.log.append(ev)
        return ev

    def find_causal_chain(self, length: int = 4) -> Tuple[int, ...]:
        """Находит строго причинную цепочку событий e0 ≺ e1 ≺ ... ≺ e_{length-1} в кристалле."""
        n = self.R.shape[0]
        chain: List[int] = []

        def dfs(curr: int) -> bool:
            if len(chain) == length:
                return True
            row = self.R[curr]
            nxt_nodes = row.nonzero()[1] if sparse.issparse(self.R) else row.nonzero()[0]
            for nxt in nxt_nodes:
                chain.append(int(nxt))
                if dfs(int(nxt)):
                    return True
                chain.pop()
            return False

        for start in range(n):
            chain = [start]
            if dfs(start):
                return tuple(chain)
        raise RuntimeError(f"Не найдена причинная цепочка длины {length}")

    def find_incomparable_pair(self) -> Tuple[int, int] | None:
        """Возвращает пространственноподобную (несравнимую) пару событий (a ⊀ b и b ⊀ a)."""
        n = self.R.shape[0]
        for a in range(n):
            for b in range(a + 1, n):
                if not self.precedes(a, b) and not self.precedes(b, a):
                    return (a, b)
        return None
