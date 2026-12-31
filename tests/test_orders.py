from datetime import date

import pytest

from app.chunking import load_chunks
from app.config import ROOT
from app.orders import (
    DAMAGE_REPORT_DAYS,
    PRODUCTS,
    RETURN_DAYS,
    OrderError,
    OrderStore,
    return_deadline,
)

MAYA, OMAR, LENA = (f"{name}@example.com" for name in ("maya.chen", "omar.haddad", "lena.fischer"))


@pytest.fixture
def store():
    return OrderStore(today=lambda: date(2026, 6, 20))


@pytest.mark.parametrize(
    ("delivered", "deadline"),
    [
        (date(2026, 6, 10), date(2026, 7, 25)),
        (date(2026, 11, 14), date(2026, 12, 29)),  # the day before the holiday period
        (date(2026, 11, 15), date(2027, 1, 31)),
        (date(2026, 12, 24), date(2027, 2, 7)),  # 45 days is later than 31 January
        (date(2026, 12, 25), date(2027, 2, 8)),
    ],
)
def test_return_deadline(delivered, deadline):
    assert return_deadline(delivered) == deadline


def test_rules_match_the_published_policy():
    text = {c.id: c.text for c in load_chunks(ROOT / "data" / "docs")}
    assert f"within {RETURN_DAYS} days of delivery" in text["returns-and-refunds#return-window"]
    cost = text["returns-and-refunds#return-shipping-cost"]
    assert "$6.95" in cost and "$24" in cost and "Plus members do not pay" in cost
    damaged = text["damaged-or-missing-items#item-arrived-damaged"]
    assert f"within {DAMAGE_REPORT_DAYS} days" in damaged


def test_status(store):
    order = store.status("#4521", " Maya.Chen@Example.com ")
    assert (order.status, order.delivered_on) == ("delivered", "10 June 2026")
    assert (order.days_since_delivery, order.last_day_to_return) == (10, "25 July 2026")
    moving = store.status("4602", OMAR)
    assert (moving.expected_on, moving.delivered_on) == ("22 June 2026", None)
    assert "$32.05 was sent" in store.status("4310", LENA).refund


def test_wrong_email_and_unknown_order_look_the_same(store):
    messages = []
    for order_id, email in [("4521", OMAR), ("9999", OMAR), ("4521", "' OR 1=1 --")]:
        with pytest.raises(OrderError) as error:
            store.status(order_id, email)
        messages.append(str(error.value))
    assert len(set(messages)) == 1


@pytest.mark.parametrize(
    ("order", "email", "code", "reason", "allowed", "text"),
    [
        ("4521", MAYA, "vc-320", "changed_mind", True, "can be returned"),
        ("4521", MAYA, "KF-21", "changed_mind", True, "must be unopened"),
        ("4521", MAYA, "VC-320", "damaged", False, "within 7 days"),
        ("4388", MAYA, "KT-450", "changed_mind", False, "last day to return"),
        ("4388", MAYA, "KT-450", "faulty", False, "warranty"),
        ("4455", OMAR, "AF-550", "changed_mind", False, "final sale"),
        ("4455", OMAR, "AF-550", "faulty", True, "can be returned"),
        ("4602", OMAR, "ES-900", "changed_mind", False, "on the way"),
        ("4310", LENA, "TO-120", "changed_mind", False, "already been returned"),
    ],
)
def test_return_rules(store, order, email, code, reason, allowed, text):
    check = store.check_return(order, email, code, reason)
    assert check.allowed is allowed
    assert text in check.explanation
    assert (check.expected_refund is not None) is allowed


def test_return_cost(store):
    check = store.check_return("4521", MAYA, "VC-320", "changed_mind")
    assert (check.return_cost, check.expected_refund) == ("$6.95", "$242.05")
    cheap = store.check_return("4521", MAYA, "KF-21", "changed_mind")
    assert cheap.expected_refund == "$1.05"
    assert store.check_return("4521", MAYA, "VC-320", "faulty").return_cost == "free"
    assert store.check_return("4455", OMAR, "AF-550", "faulty").expected_refund == "$99.00"


def test_request_is_recorded_once(store):
    first = store.request_return("4521", MAYA, "VC-320", "changed_mind")
    second = store.request_return("4521", MAYA, "VC-320", "faulty")
    assert (first.already_requested, second.already_requested) == (False, True)
    assert first.reference == second.reference
    assert second.expected_refund == first.expected_refund  # the first request stands
    assert len(store.status("4521", MAYA).return_requests) == 1


def test_request_repeats_the_check(store):
    with pytest.raises(OrderError, match="last day"):
        store.request_return("4388", MAYA, "KT-450", "changed_mind")
    with pytest.raises(OrderError, match="does not contain"):
        store.request_return("4521", MAYA, "ES-900", "changed_mind")


def test_demo_data_resets():
    store = OrderStore(reset_seconds=0)
    store.request_return("4521", MAYA, "VC-320", "changed_mind")
    assert store.status("4521", MAYA).return_requests == []


def test_products_match_the_manuals():
    titles = " ".join(c.title for c in load_chunks(ROOT / "data" / "docs"))
    for code, product in PRODUCTS.items():
        assert product.consumable or code in titles
