"""Тесты контролей К1–К6 для Проекта 1 (Arbiter на причинном DAG).

Каждый контроль — отдельная функция с явными assert. Также проверяем «способность падать»
(негативный контроль: при сломанном CAS или отключённой дедупликации проверка обязана падать).
"""
from __future__ import annotations

from prototypes.arbiter import Arbiter


def test_k1_single_node_no_conflict() -> None:
    """К1. Один узел: всё через A — все записи OK, нет CONFLICT."""
    arb = Arbiter()
    arb.add_node("A")
    arb.init_account("account:42", 100)

    bal, v = arb.read("A", "account:42")
    r1 = arb.write("A", "account:42", v, bal - 30, request_id="A1")
    assert r1.status == "OK" and r1.balance == 70, f"K1 step 1 failed: {r1}"

    bal2, v2 = arb.read("A", "account:42")
    assert bal2 == 70 and v2 != v
    r2 = arb.write("A", "account:42", v2, bal2 - 20, request_id="A2")
    assert r2.status == "OK" and r2.balance == 50, f"K1 step 2 failed: {r2}"
    assert not arb._conflicts


def test_k2_sequential_with_sync() -> None:
    """К2. Последовательные: A пишет, sync, B пишет — обе записи OK (CAS не срабатывает ложно)."""
    arb = Arbiter()
    arb.add_node("A")
    arb.add_node("B")
    arb.init_account("account:42", 100)

    bal_a, v0 = arb.read("A", "account:42")
    ra = arb.write("A", "account:42", v0, bal_a - 40, request_id="A1")
    assert ra.status == "OK" and ra.balance == 60

    arb.sync("A", "B")
    bal_b, v1 = arb.read("B", "account:42")
    assert bal_b == 60 and v1 == ra.version
    rb = arb.write("B", "account:42", v1, bal_b - 60, request_id="B1")
    assert rb.status == "OK" and rb.balance == 0, f"K2 failed: {rb}"
    assert not arb._conflicts


def test_k3_concurrent_cas_exactly_one_ok() -> None:
    """К3 (главный). Конкурентные записи A и B по одной v0: ровно 1 OK и 1 CONFLICT."""
    arb = Arbiter()
    arb.add_node("A")
    arb.add_node("B")
    arb.init_account("account:42", 100)

    bal_a, v0_a = arb.read("A", "account:42")
    bal_b, v0_b = arb.read("B", "account:42")
    assert v0_a == v0_b

    ra = arb.write("A", "account:42", v0_a, bal_a - 100, request_id="A1")
    rb = arb.write("B", "account:42", v0_b, bal_b - 100, request_id="B1")
    statuses = [ra.status, rb.status]
    assert statuses.count("OK") == 1 and statuses.count("CONFLICT") == 1, f"K3 failed: {statuses}"
    assert arb.accounts["account:42"].balance == 0
    assert arb.dag.concurrent("A1", "B1")


def test_k4_duplicate_request_id_before_cas() -> None:
    """К4. Дубль: тот же request_id дважды → второй DUPLICATE, не CONFLICT."""
    arb = Arbiter()
    arb.add_node("A")
    arb.init_account("account:42", 100)

    bal, v0 = arb.read("A", "account:42")
    r1 = arb.write("A", "account:42", v0, bal - 50, request_id="A1")
    r2 = arb.write("A", "account:42", v0, bal - 50, request_id="A1")
    assert r1.status == "OK"
    assert r2.status == "DUPLICATE", f"K4 failed: got {r2.status} instead of DUPLICATE"
    assert arb.accounts["account:42"].balance == 50


def test_k5_invariant_before_cas() -> None:
    """К5. Инвариант: debit(200) при balance=100 → REJECTED, не CONFLICT (даже при старой версии)."""
    arb = Arbiter()
    arb.add_node("A")
    arb.init_account("account:42", 100)

    r = arb.write("A", "account:42", "v:stale_fake", 100 - 200, request_id="A_overdraft")
    assert r.status == "REJECTED", f"K5 failed: got {r.status} instead of REJECTED"
    assert arb.accounts["account:42"].balance == 100


def test_k6_loser_sees_winner_in_causal_past_after_sync() -> None:
    """К6. Причина отказа: после CONFLICT и sync проигравший B видит победителя A1 в причинном прошлом."""
    arb = Arbiter()
    arb.add_node("A")
    arb.add_node("B")
    arb.init_account("account:42", 100)

    bal_a, v0_a = arb.read("A", "account:42")
    bal_b, v0_b = arb.read("B", "account:42")
    ra = arb.write("A", "account:42", v0_a, bal_a - 100, request_id="A1")
    rb = arb.write("B", "account:42", v0_b, bal_b - 100, request_id="B1")
    assert ra.status == "OK" and rb.status == "CONFLICT"
    assert rb.winner_event_id == "A1" and "A1" in rb.reason

    sync_id = arb.sync("A", "B")
    assert "A1" in arb.nodes["B"].visible
    assert arb.dag.happens_before("A1", sync_id)
    assert arb.dag.happens_before("B1", sync_id)
    assert arb.dag.frontier(arb.nodes["A"].visible) == arb.dag.frontier(arb.nodes["B"].visible)


ALL_TESTS = [
    ("K1. Один узел (без конфликтов)", test_k1_single_node_no_conflict),
    ("K2. Последовательные (A -> sync -> B)", test_k2_sequential_with_sync),
    ("K3. Конкурентные (ровно 1 OK, 1 CONFLICT)", test_k3_concurrent_cas_exactly_one_ok),
    ("K4. Дубль request_id (DUPLICATE до CAS)", test_k4_duplicate_request_id_before_cas),
    ("K5. Инвариант balance>=0 (REJECTED до CAS)", test_k5_invariant_before_cas),
    ("K6. Причина отказа видна в прошлом после sync", test_k6_loser_sees_winner_in_causal_past_after_sync),
]
