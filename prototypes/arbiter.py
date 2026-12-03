"""Проект 1: Распределённый консенсус (арбитр конкурентности на причинном DAG).

Прототип в одном процессе (не кластер, не блокчейн). Версия = SHA-256 от фронтира (антицепи).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

from prototypes.causal_dag import CausalDAG


@dataclass
class NodeState:
    id: str
    local_events: List[str] = field(default_factory=list)
    visible: Set[str] = field(default_factory=set)


@dataclass
class BankAccount:
    key: str
    balance: int
    version: str
    last_event_id: str
    history: List[Tuple[str, int, str]] = field(default_factory=list)


@dataclass
class WriteResult:
    status: str  # "OK" | "CONFLICT" | "DUPLICATE" | "REJECTED"
    key: str
    balance: int
    version: str
    event_id: Optional[str] = None
    reason: str = ""
    winner_event_id: Optional[str] = None
    concurrent_with: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status,
            "key": self.key,
            "balance": self.balance,
            "version": self.version,
            "event_id": self.event_id,
            "reason": self.reason,
            "winner_event_id": self.winner_event_id,
            "concurrent_with": self.concurrent_with,
        }


class Arbiter:
    """Арбитр конкурентности (CAS по причинному хешу фронтира на CausalDAG)."""

    def __init__(self, dag: Optional[CausalDAG] = None) -> None:
        self.dag = dag if dag is not None else CausalDAG()
        self.nodes: Dict[str, NodeState] = {}
        self.accounts: Dict[str, BankAccount] = {}
        self._seen_requests: Dict[str, WriteResult] = {}
        self._conflicts: List[Dict[str, Any]] = []
        self._frontier_log: List[Dict[str, Any]] = []

    def add_node(self, node_id: str) -> NodeState:
        if node_id not in self.nodes:
            self.nodes[node_id] = NodeState(id=node_id, visible=set(self.dag.events.keys()))
        return self.nodes[node_id]

    def init_account(self, key: str, balance: int, event_id: str = "init:0") -> BankAccount:
        if balance < 0:
            raise ValueError("Initial balance must be >= 0")
        self.dag.add_event(
            event_id, parents=(), node="sys", kind="init",
            payload={"key": key, "balance": balance, "status": "OK"},
        )
        ver = self.dag.frontier_hash([event_id])
        acc = BankAccount(key=key, balance=balance, version=ver, last_event_id=event_id,
                          history=[(ver, balance, event_id)])
        self.accounts[key] = acc
        for nd in self.nodes.values():
            nd.visible.add(event_id)
        self._log_frontiers("init")
        return acc

    def _account_events(self, key: str, subset: Set[str]) -> Set[str]:
        return {
            eid for eid in subset
            if self.dag.events[eid].payload.get("key") == key
            and self.dag.events[eid].payload.get("status") == "OK"
        }

    def _log_frontiers(self, step: str) -> None:
        self._frontier_log.append({
            "step": step,
            "global_frontier": sorted(self.dag.frontier()),
            "nodes": {nid: sorted(self.dag.frontier(nd.visible)) for nid, nd in sorted(self.nodes.items())},
        })

    def read(self, node_id: str, key: str) -> Tuple[int, str]:
        """Вернуть (balance, causal_version) с точки зрения узла `node_id`."""
        nd = self.add_node(node_id)
        acc_evs = self._account_events(key, nd.visible)
        if not acc_evs:
            raise KeyError(f"Account {key} not visible on node {node_id}")
        fr = self.dag.frontier(acc_evs)
        ver = self.dag.frontier_hash(acc_evs)
        latest = max(fr, key=lambda eid: self.dag.order.index(eid))
        return int(self.dag.events[latest].payload["balance"]), ver

    def write(
        self,
        node_id: str,
        key: str,
        expected_version: str,
        new_value: int,
        request_id: str,
    ) -> WriteResult:
        """1) Дедуп по request_id; 2) инвариант balance >= 0; 3) CAS по причинному хешу фронтира."""
        nd = self.add_node(node_id)
        acc = self.accounts[key]

        if request_id in self._seen_requests:
            prev = self._seen_requests[request_id]
            return WriteResult(
                status="DUPLICATE", key=key, balance=acc.balance, version=acc.version,
                event_id=prev.event_id,
                reason=f"Повторный request_id={request_id} (уже обработан событием {prev.event_id})",
            )

        if new_value < 0:
            res = WriteResult(
                status="REJECTED", key=key, balance=acc.balance, version=acc.version,
                event_id=None, reason=f"Нарушен инвариант balance >= 0 (new_value={new_value})",
            )
            self._seen_requests[request_id] = res
            return res

        local_parents = self.dag.frontier(nd.visible)
        if acc.version == expected_version:
            ev = self.dag.add_event(
                request_id, parents=local_parents, node=node_id, kind="write_ok",
                payload={"key": key, "balance": int(new_value), "expected_version": expected_version, "status": "OK"},
            )
            nd.local_events.append(ev.id)
            nd.visible.add(ev.id)
            ok_evs = self._account_events(key, set(self.dag.events.keys()))
            new_ver = self.dag.frontier_hash(ok_evs)
            acc.balance = int(new_value)
            acc.version = new_ver
            acc.last_event_id = ev.id
            acc.history.append((new_ver, acc.balance, ev.id))
            res = WriteResult(status="OK", key=key, balance=acc.balance, version=new_ver,
                              event_id=ev.id, reason="CAS успешен")
            self._seen_requests[request_id] = res
            self._log_frontiers(f"write_ok:{request_id}")
            return res

        winner_id = acc.last_event_id
        ev = self.dag.add_event(
            request_id, parents=local_parents, node=node_id, kind="write_conflict",
            payload={"key": key, "attempted_balance": int(new_value), "expected_version": expected_version,
                     "actual_version": acc.version, "winner_event_id": winner_id, "status": "CONFLICT"},
        )
        nd.local_events.append(ev.id)
        nd.visible.add(ev.id)
        is_conc = self.dag.concurrent(ev.id, winner_id)
        self._conflicts.append({"loser": ev.id, "winner": winner_id, "concurrent": is_conc,
                                "reason": f"version изменилась событием {winner_id}"})
        res = WriteResult(
            status="CONFLICT", key=key, balance=acc.balance, version=acc.version, event_id=ev.id,
            reason=f"version изменилась событием {winner_id}",
            winner_event_id=winner_id, concurrent_with=winner_id if is_conc else None,
        )
        self._seen_requests[request_id] = res
        self._log_frontiers(f"write_conflict:{request_id}")
        return res

    def sync(self, node_a: str, node_b: str) -> str:
        """Обмен событиями между двумя узлами + событие слияния (sync), сводящее фронтир."""
        na = self.add_node(node_a)
        nb = self.add_node(node_b)
        merged = na.visible | nb.visible
        parents = self.dag.frontier(merged)
        sync_id = f"sync:{node_a}-{node_b}#{len(self.dag.events)}"
        self.dag.add_event(
            sync_id, parents=parents, node="sync", kind="sync",
            payload={"nodes": [node_a, node_b], "merged_frontier": sorted(parents)},
        )
        merged.add(sync_id)
        na.visible = set(merged)
        nb.visible = set(merged)
        self._log_frontiers(sync_id)
        return sync_id

    def snapshot(self) -> Dict[str, Any]:
        return {
            "dag": self.dag.to_dict(),
            "accounts": {
                k: {"balance": a.balance, "version": a.version, "last_event_id": a.last_event_id, "history": a.history}
                for k, a in self.accounts.items()
            },
            "conflicts": list(self._conflicts),
            "frontiers": list(self._frontier_log),
            "nodes": {
                nid: {"local_events": list(nd.local_events), "frontier": sorted(self.dag.frontier(nd.visible))}
                for nid, nd in sorted(self.nodes.items())
            },
        }


def run_demo_scenario() -> Dict[str, Any]:
    """Обязательный сценарий из ТЗ §1.4: баланс 100, A и B списывают 100 одновременно."""
    arb = Arbiter()
    arb.add_node("A")
    arb.add_node("B")
    arb.init_account("account:42", 100)
    bal_a, v0_a = arb.read("A", "account:42")
    bal_b, v0_b = arb.read("B", "account:42")
    r_a = arb.write("A", "account:42", v0_a, bal_a - 100, request_id="A1")
    r_b = arb.write("B", "account:42", v0_b, bal_b - 100, request_id="B1")
    conc_before_sync = arb.dag.concurrent("A1", "B1")
    sync_id = arb.sync("A", "B")
    b_sees_winner = arb.dag.happens_before("A1", sync_id) and ("A1" in arb.nodes["B"].visible)
    out = arb.snapshot()
    out["scenario"] = {
        "read_A": [bal_a, v0_a], "read_B": [bal_b, v0_b],
        "write_A1": r_a.to_dict(), "write_B1": r_b.to_dict(),
        "concurrent_A1_B1": conc_before_sync, "sync_event": sync_id,
        "B_sees_winner_in_causal_past": b_sees_winner,
    }
    return out
