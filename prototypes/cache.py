"""Проект 2: Кэш с причинной инвалидацией на CausalDAG (одноузловой прототип)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from prototypes.causal_dag import CausalDAG, Event


@dataclass
class CacheEntry:
    key: str
    value: Any
    derived_from: Set[str]
    stale: bool = False
    stale_reason: Optional[str] = None
    put_time: float = 0.0


class CausalCache:
    """Кэш с причинной инвалидацией по антицепи `derived_from` и обратным индексом `dependents`."""

    def __init__(self, dag: Optional[CausalDAG] = None) -> None:
        self.dag = dag if dag is not None else CausalDAG()
        self.entries: Dict[str, CacheEntry] = {}
        self.dependents: Dict[str, Set[str]] = {}
        self.log: List[Dict[str, Any]] = []

    def put(self, key: str, value: Any, derived_from: Iterable[str], now: float = 0.0) -> CacheEntry:
        """Атомарно записать значение и перестроить обратный индекс `dependents` (вычищая старые ссылки!)."""
        df_set = set(derived_from)
        for eid in df_set:
            if eid not in self.dag.events:
                raise KeyError(f"Unknown event in derived_from: {eid}")
        antichain = set(self.dag.frontier(df_set))

        old = self.entries.get(key)
        if old is not None:
            for old_ev in old.derived_from:
                s = self.dependents.get(old_ev)
                if s is not None:
                    s.discard(key)

        entry = CacheEntry(key=key, value=value, derived_from=antichain, stale=False,
                           stale_reason=None, put_time=float(now))
        for ev_id in self.dag.order:
            for base in antichain:
                if self.dag.happens_before(base, ev_id):
                    entry.stale = True
                    entry.stale_reason = ev_id
                    break
            if entry.stale:
                break

        self.entries[key] = entry
        for base in antichain:
            self.dependents.setdefault(base, set()).add(key)

        self.log.append({"op": "put", "key": key, "derived_from": sorted(antichain),
                         "stale": entry.stale, "reason": entry.stale_reason})
        return entry

    def get(self, key: str) -> Tuple[Any, bool]:
        entry = self.entries.get(key)
        if entry is None:
            return None, True
        return entry.value, bool(entry.stale)

    def on_event(self, event: Event | str) -> List[str]:
        """Инвалидировать только ключи, чьи `derived_from` — предки `event` (через обратный индекс)."""
        eid = event.id if isinstance(event, Event) else str(event)
        if eid not in self.dag.events:
            raise KeyError(f"Event {eid} is not in DAG")
        anc = self.dag.ancestors(eid)
        affected: Set[str] = set()
        for base in anc:
            keys = self.dependents.get(base)
            if keys:
                affected.update(keys)

        invalidated: List[str] = []
        for k in sorted(affected):
            entry = self.entries.get(k)
            if entry is not None and not entry.stale:
                entry.stale = True
                entry.stale_reason = eid
                invalidated.append(k)

        self.log.append({"op": "on_event", "event": eid, "invalidated": invalidated,
                         "untouched": sorted(set(self.entries.keys()) - set(invalidated))})
        return invalidated

    def gc(self) -> List[str]:
        """Удалить из `dependents` события без живых зависимостей (из DAG НЕ удалять!)."""
        removed: List[str] = []
        for eid in list(self.dependents.keys()):
            live_keys = {k for k in self.dependents[eid] if k in self.entries and not self.entries[k].stale}
            if not live_keys:
                del self.dependents[eid]
                removed.append(eid)
            else:
                self.dependents[eid] = live_keys
        removed.sort()
        self.log.append({"op": "gc", "removed_from_dependents": removed, "dag_size": len(self.dag.events)})
        return removed

    def snapshot(self) -> Dict[str, Any]:
        return {
            "dag": self.dag.to_dict(),
            "entries": {
                k: {"key": e.key, "value": e.value, "derived_from": sorted(e.derived_from),
                    "stale": e.stale, "stale_reason": e.stale_reason}
                for k, e in sorted(self.entries.items())
            },
            "dependents": {eid: sorted(ks) for eid, ks in sorted(self.dependents.items())},
            "log": list(self.log),
        }


def run_demo_scenario(ttl_sec: float = 5.0) -> Dict[str, Any]:
    """Обязательный сценарий ТЗ §2.4 + сравнение с TTL=5 с (К6)."""
    dag = CausalDAG()
    dag.add_event("profile:42@v7", parents=(), node="profile", kind="state", payload={"user": 42, "v": 7})
    dag.add_event("follows:42@v3", parents=(), node="follows", kind="state", payload={"user": 42, "v": 3})
    dag.add_event("post:99@v1", parents=(), node="post", kind="state", payload={"post": 99, "v": 1})

    cache = CausalCache(dag)
    cache.put("feed:42", {"items": ["a", "b"], "bio": "v7"}, derived_from={"profile:42@v7", "follows:42@v3"}, now=0.0)
    _, stale_initial = cache.get("feed:42")

    ev_other = dag.add_event("post:99@v2", parents=("post:99@v1",), node="post", kind="update")
    inv_other = cache.on_event(ev_other)
    _, stale_after_other = cache.get("feed:42")

    ev_prof = dag.add_event("profile:42@v8", parents=("profile:42@v7",), node="profile", kind="update")
    inv_prof = cache.on_event(ev_prof)
    _, stale_after_prof = cache.get("feed:42")

    cache.put("post_view:99", {"title": "hello"}, derived_from={"post:99@v2"}, now=1.0)
    _, post_stale_causal = cache.get("post_view:99")
    ttl_feed_stale_at_2s = (2.0 - 0.0) > ttl_sec
    ttl_post_stale_at_7s = (7.0 - 1.0) > ttl_sec

    gc_removed = cache.gc()
    still_in_dag = "profile:42@v7" in dag.events

    out = cache.snapshot()
    out["scenario"] = {
        "stale_initial": stale_initial,
        "inv_after_post99": inv_other,
        "stale_after_post99": stale_after_other,
        "inv_after_profile42_v8": inv_prof,
        "stale_after_profile42_v8": stale_after_prof,
        "gc_removed": gc_removed,
        "v7_still_in_dag": still_in_dag,
        "ttl_comparison": {
            "ttl_sec": ttl_sec,
            "at_t2_after_real_change": {
                "causal_stale": stale_after_prof,
                "ttl_stale": ttl_feed_stale_at_2s,
                "verdict": "TTL пропустил реальное изменение (отдал тухлые данные), причинный — поймал мгновенно",
            },
            "at_t7_without_change": {
                "causal_stale": post_stale_causal,
                "ttl_stale": ttl_post_stale_at_7s,
                "verdict": "TTL погасил свежий ключ зря, причинный — сохранил без пересчёта",
            },
        },
    }
    return out

