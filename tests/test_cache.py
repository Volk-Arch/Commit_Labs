"""Тесты контролей К1–К6 для Проекта 2 (CausalCache на причинном DAG)."""
from __future__ import annotations

from prototypes.cache import CausalCache, run_demo_scenario
from prototypes.causal_dag import CausalDAG


def test_k1_direct_descendant_invalidates() -> None:
    """К1. Прямой потомок derived_from → точная инвалидация (is_stale=True)."""
    dag = CausalDAG()
    dag.add_event("profile:42@v7", parents=())
    cache = CausalCache(dag)
    cache.put("feed:42", "v7_data", derived_from={"profile:42@v7"})
    assert cache.get("feed:42") == ("v7_data", False)

    ev = dag.add_event("profile:42@v8", parents=("profile:42@v7",))
    inv = cache.on_event(ev)
    assert inv == ["feed:42"]
    assert cache.get("feed:42") == ("v7_data", True)
    assert cache.entries["feed:42"].stale_reason == "profile:42@v8"


def test_k2_unrelated_branch_not_invalidated() -> None:
    """К2. Не потомок (другая ветка) → ложной инвалидации нет (is_stale=False)."""
    dag = CausalDAG()
    dag.add_event("profile:42@v7", parents=())
    dag.add_event("post:99@v1", parents=())
    cache = CausalCache(dag)
    cache.put("feed:42", "v7_data", derived_from={"profile:42@v7"})

    ev = dag.add_event("post:99@v2", parents=("post:99@v1",))
    inv = cache.on_event(ev)
    assert inv == []
    assert cache.get("feed:42") == ("v7_data", False)


def test_k3_partial_dependency_invalidates() -> None:
    """К3. Ключ на двух событиях; потомок одного из них достаточен → is_stale=True."""
    dag = CausalDAG()
    dag.add_event("profile:42@v7", parents=())
    dag.add_event("follows:42@v3", parents=())
    cache = CausalCache(dag)
    cache.put("feed:42", "combo", derived_from={"profile:42@v7", "follows:42@v3"})

    ev = dag.add_event("follows:42@v4", parents=("follows:42@v3",))
    inv = cache.on_event(ev)
    assert inv == ["feed:42"]
    assert cache.get("feed:42")[1] is True


def test_k4_gc_cleans_dependents_keeps_dag() -> None:
    """К4. GC: пустые события удаляются из dependents, но ОСТАЮТСЯ в DAG для аудита."""
    dag = CausalDAG()
    dag.add_event("profile:42@v7", parents=())
    cache = CausalCache(dag)
    cache.put("feed:42", "v7_data", derived_from={"profile:42@v7"})

    ev = dag.add_event("profile:42@v8", parents=("profile:42@v7",))
    cache.on_event(ev)
    removed = cache.gc()
    assert "profile:42@v7" in removed
    assert "profile:42@v7" not in cache.dependents
    assert "profile:42@v7" in dag.events, "К4 провал: gc удалил событие из DAG!"


def test_k5_reverse_index_cleaned_on_reput() -> None:
    """К5 (главный). При переезде ключа на новое derived_from старый dependents вычищается без утечек."""
    dag = CausalDAG()
    dag.add_event("profile:42@v7", parents=())
    dag.add_event("profile:42@v8", parents=("profile:42@v7",))
    cache = CausalCache(dag)

    cache.put("feed:42", "old", derived_from={"profile:42@v7"})
    # Ключ переезжает на новое событие v8
    cache.put("feed:42", "new", derived_from={"profile:42@v8"})
    assert "feed:42" not in cache.dependents.get("profile:42@v7", set()), "К5 провал: утечка в dependents!"
    assert "feed:42" in cache.dependents["profile:42@v8"]
    removed = cache.gc()
    assert "profile:42@v7" in removed
    assert "profile:42@v7" not in cache.dependents
    assert "profile:42@v7" in dag.events
    assert cache.get("feed:42") == ("new", False)


def test_k6_ttl_comparison() -> None:
    """К6. Сравнение с TTL=5с: TTL пропускает реальное изменение на t=2с и гасит свежий ключ на t=7с."""
    sc = run_demo_scenario(ttl_sec=5.0)["scenario"]
    cmp = sc["ttl_comparison"]
    assert cmp["at_t2_after_real_change"]["causal_stale"] is True
    assert cmp["at_t2_after_real_change"]["ttl_stale"] is False
    assert cmp["at_t7_without_change"]["causal_stale"] is False
    assert cmp["at_t7_without_change"]["ttl_stale"] is True


ALL_TESTS = [
    ("K1. Прямой потомок -> точная инвалидация", test_k1_direct_descendant_invalidates),
    ("K2. Не потомок -> нет ложной инвалидации", test_k2_unrelated_branch_not_invalidated),
    ("K3. Частичная зависимость (1 из 2) -> stale", test_k3_partial_dependency_invalidates),
    ("K4. GC чистит dependents, сохраняет DAG", test_k4_gc_cleans_dependents_keeps_dag),
    ("K5. Чистка обратного индекса при переезде ключа", test_k5_reverse_index_cleaned_on_reput),
    ("K6. Сравнение с TTL=5с (показать, где TTL врёт)", test_k6_ttl_comparison),
]
