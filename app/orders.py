"""The invented shop's order system.

A small SQLite database in memory, filled with sample orders whose dates are always recent.
For a real shop, replace OrderStore with calls to its order system and keep the methods.

The return rules are code, not a prompt: a language model should explain a decision about
money, never make it. They follow data/docs/returns-and-refunds.md, so change both together.
"""

import sqlite3
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, timedelta
from threading import RLock
from typing import Literal

from pydantic import BaseModel

RETURN_DAYS = 45
DAMAGE_REPORT_DAYS = 7
SMALL_RETURN_CENTS = 695
LARGE_RETURN_CENTS = 2400

Reason = Literal["changed_mind", "faulty", "damaged", "wrong_item"]


class OrderError(Exception):
    """A problem the customer can be told about."""


class Item(BaseModel):
    product_code: str
    name: str
    price: str
    final_sale: bool


class OrderStatus(BaseModel):
    order_id: str
    first_name: str
    status: str
    placed_on: str
    shipped_on: str | None
    expected_on: str | None
    delivered_on: str | None
    days_since_delivery: int | None
    last_day_to_return: str | None
    refund: str | None
    return_requests: list[str]
    items: list[Item]


class ReturnCheck(BaseModel):
    order_id: str
    product_code: str
    product_name: str
    reason: Reason
    allowed: bool
    explanation: str
    last_day_to_return: str | None
    return_cost: str | None
    expected_refund: str | None


class ReturnRequest(BaseModel):
    reference: str
    status: str
    product_name: str
    expected_refund: str | None
    already_requested: bool


@dataclass(frozen=True)
class Product:
    name: str
    cents: int
    large: bool = False  # over 10 kg
    consumable: bool = False  # cannot be returned once opened


PRODUCTS = {
    "VC-320": Product("VC-320 Cordless Vacuum", 24900),
    "KT-450": Product("KT-450 Precision Kettle", 8900),
    "KF-21": Product("KF-21 Limescale filter", 800, consumable=True),
    "ES-900": Product("ES-900 Dual Boiler Espresso Machine", 129900, large=True),
    "BL-600": Product("BL-600 Power Blender", 11900),
    "AF-550": Product("AF-550 Air Fryer", 9900),
    "TO-120": Product("TO-120 Two-Slice Toaster", 3900),
}

# Days are counted back from today. Negative means in the future.
# id, email, first name, Fernhill Plus member, status, placed, shipped, expected, delivered,
# refund, items as (product code, final sale)
SAMPLE_ORDERS = [
    ("4521", "maya.chen@example.com", "Maya", False, "delivered", 14, 13, 10, 10, None,
     [("VC-320", False), ("KF-21", False)]),
    ("4388", "maya.chen@example.com", "Maya", False, "delivered", 85, 84, 80, 80, None,
     [("KT-450", False)]),
    ("4602", "omar.haddad@example.com", "Omar", True, "on the way", 4, 3, -2, None, None,
     [("ES-900", False)]),
    ("4455", "omar.haddad@example.com", "Omar", True, "delivered", 9, 8, 5, 5, None,
     [("AF-550", True)]),
    ("4617", "lena.fischer@example.com", "Lena", False, "being packed", 0, None, -4, None, None,
     [("BL-600", False)]),
    ("4310", "lena.fischer@example.com", "Lena", False, "returned", 30, 29, 26, 26,
     "$32.05 was sent to the original payment method {}. Cards take 5 to 7 business days.",
     [("TO-120", False)]),
]  # fmt: skip
REFUND_SENT_DAYS_AGO = 3

SCHEMA = """
CREATE TABLE orders (
    id TEXT PRIMARY KEY, email TEXT NOT NULL, first_name TEXT NOT NULL,
    member INTEGER NOT NULL, status TEXT NOT NULL, placed TEXT NOT NULL,
    shipped TEXT, expected TEXT, delivered TEXT, refund TEXT);
CREATE TABLE items (
    order_id TEXT NOT NULL REFERENCES orders(id), product_code TEXT NOT NULL,
    final_sale INTEGER NOT NULL, PRIMARY KEY (order_id, product_code));
CREATE TABLE return_requests (
    reference TEXT PRIMARY KEY, order_id TEXT NOT NULL, product_code TEXT NOT NULL,
    reason TEXT NOT NULL, expected_refund TEXT, UNIQUE (order_id, product_code));
"""


def money(cents: int) -> str:
    return f"${cents / 100:,.2f}"


def day(value: date | str) -> str:
    value = date.fromisoformat(value) if isinstance(value, str) else value
    return f"{value.day} {value:%B %Y}"


def return_deadline(delivered: date) -> date:
    """45 days after delivery, or 31 January for holiday orders if that is later."""
    normal = delivered + timedelta(days=RETURN_DAYS)
    if date(delivered.year, 11, 15) <= delivered <= date(delivered.year, 12, 24):
        return max(normal, date(delivered.year + 1, 1, 31))
    return normal


class OrderStore:
    def __init__(self, reset_seconds: float = 3600, today: Callable[[], date] = date.today):
        self.reset_seconds, self.today = reset_seconds, today
        self.lock = RLock()
        self._fill()

    def _fill(self) -> None:
        self.db = sqlite3.connect(":memory:", check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)
        self.filled_at = time.monotonic()

        def ago(days: int | None) -> str | None:
            return None if days is None else (self.today() - timedelta(days=days)).isoformat()

        for id_, email, name, member, status, *days, refund, items in SAMPLE_ORDERS:
            if refund:
                refund = refund.format(f"on {day(ago(REFUND_SENT_DAYS_AGO))}")
            self.db.execute(
                "INSERT INTO orders VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (id_, email, name, member, status, *map(ago, days), refund),
            )
            self.db.executemany(
                "INSERT INTO items VALUES (?, ?, ?)", [(id_, code, sale) for code, sale in items]
            )
        self.db.commit()

    def _find(self, order_id: str, email: str) -> sqlite3.Row:
        # The demo is public, so it starts fresh every hour. This also keeps dates recent.
        if time.monotonic() - self.filled_at > self.reset_seconds:
            self._fill()
        row = self.db.execute(
            "SELECT * FROM orders WHERE id = ? AND email = ?",
            (order_id.strip().lstrip("#"), email.strip().lower()),
        ).fetchone()
        if row is None:
            # One message for both cases, so nobody can test which order numbers exist.
            raise OrderError("No order matches that order number and email address together.")
        return row

    def status(self, order_id: str, email: str) -> OrderStatus:
        with self.lock:
            order = self._find(order_id, email)
            items = self.db.execute(
                "SELECT * FROM items WHERE order_id = ? ORDER BY rowid", (order["id"],)
            ).fetchall()
            requests = self.db.execute(
                "SELECT * FROM return_requests WHERE order_id = ?", (order["id"],)
            ).fetchall()
        delivered = date.fromisoformat(order["delivered"]) if order["delivered"] else None
        return OrderStatus(
            order_id=order["id"],
            first_name=order["first_name"],
            status=order["status"],
            placed_on=day(order["placed"]),
            shipped_on=day(order["shipped"]) if order["shipped"] else None,
            expected_on=day(order["expected"]) if not delivered else None,
            delivered_on=day(delivered) if delivered else None,
            days_since_delivery=(self.today() - delivered).days if delivered else None,
            last_day_to_return=day(return_deadline(delivered)) if delivered else None,
            refund=order["refund"],
            return_requests=[
                f"{r['reference']} for {r['product_code']}: waiting for staff approval"
                for r in requests
            ],
            items=[
                Item(
                    product_code=i["product_code"],
                    name=PRODUCTS[i["product_code"]].name,
                    price=money(PRODUCTS[i["product_code"]].cents),
                    final_sale=bool(i["final_sale"]),
                )
                for i in items
            ],
        )

    def check_return(
        self, order_id: str, email: str, product_code: str, reason: Reason
    ) -> ReturnCheck:
        code = product_code.strip().upper()
        with self.lock:
            order = self._find(order_id, email)
            item = self.db.execute(
                "SELECT * FROM items WHERE order_id = ? AND product_code = ?", (order["id"], code)
            ).fetchone()
        if item is None:
            raise OrderError(f"Order {order['id']} does not contain {code}.")

        product = PRODUCTS[code]
        delivered = date.fromisoformat(order["delivered"]) if order["delivered"] else None
        deadline = return_deadline(delivered) if delivered else None
        refusal = self._refusal(order, item, product, reason, delivered, deadline)
        cost = 0
        if reason == "changed_mind" and not order["member"]:
            cost = LARGE_RETURN_CENTS if product.large else SMALL_RETURN_CENTS
        note = " It must be unopened." if product.consumable and reason == "changed_mind" else ""
        return ReturnCheck(
            order_id=order["id"],
            product_code=code,
            product_name=product.name,
            reason=reason,
            allowed=refusal is None,
            explanation=refusal or f"This item can be returned.{note}",
            last_day_to_return=day(deadline) if deadline else None,
            return_cost=None if refusal else (money(cost) if cost else "free"),
            expected_refund=None if refusal else money(max(product.cents - cost, 0)),
        )

    def _refusal(self, order, item, product, reason, delivered, deadline) -> str | None:
        if order["status"] == "returned":
            return "This order has already been returned."
        if delivered is None:
            return f"This order has not been delivered yet. It is {order['status']}."
        if reason == "changed_mind" and item["final_sale"]:
            return "This was a final sale item, so it cannot be returned for a change of mind."
        if reason == "damaged" and (self.today() - delivered).days > DAMAGE_REPORT_DAYS:
            return (
                f"Damage on arrival must be reported within {DAMAGE_REPORT_DAYS} days of "
                "delivery. Contact support about this item."
            )
        if self.today() > deadline:
            extra = " A fault may still be covered by the warranty." if reason == "faulty" else ""
            return f"The last day to return this item was {day(deadline)}.{extra}"
        return None

    def request_return(
        self, order_id: str, email: str, product_code: str, reason: Reason
    ) -> ReturnRequest:
        """Record a request. A person at the shop still has to approve it."""
        with self.lock:
            check = self.check_return(order_id, email, product_code, reason)
            if not check.allowed:
                raise OrderError(check.explanation)
            row = self.db.execute(
                "SELECT * FROM return_requests WHERE order_id = ? AND product_code = ?",
                (check.order_id, check.product_code),
            ).fetchone()
            reference = f"RET-{check.order_id}-{check.product_code}"
            if row is None:
                self.db.execute(
                    "INSERT INTO return_requests VALUES (?, ?, ?, ?, ?)",
                    (reference, check.order_id, check.product_code, reason, check.expected_refund),
                )
                self.db.commit()
        return ReturnRequest(
            reference=reference,
            status="waiting for staff approval",
            product_name=check.product_name,
            expected_refund=row["expected_refund"] if row else check.expected_refund,
            already_requested=row is not None,
        )
