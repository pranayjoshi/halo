"""The simulated workspace: state, operations, tool catalogue and the `World` implementation.

State is plain JSON-able data (tables of dict records). Operations (`OPS`) implement canonical
semantics: ISO dates, HH:MM times, dollar floats, product ids. Tool definitions (`TOOLS`) wrap
operations with the documented interface the model sees; counterfactual variants (`QUIRK_TOOLS`)
document and implement unconventional interfaces on top of the same operations. Grading applies
expected operations directly, so it never depends on a quirk.
"""

from __future__ import annotations

import copy
import json
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from typing import Any

from halo_planner.contract import Param, ToolSpec
from halo_planner.gen.records import record_model, relevant_quirks

TABLES = (
    "contacts",
    "emails",
    "events",
    "files",
    "payees",
    "transactions",
    "bills",
    "scheduled",
    "products",
    "reviews",
    "orders",
    "tickets",
    "comments",
    "flights",
    "hotels",
    "bookings",
)
ID_PREFIX = {
    "contacts": "c",
    "emails": "em",
    "events": "ev",
    "files": "f",
    "payees": "py",
    "transactions": "tx",
    "bills": "b",
    "scheduled": "sp",
    "products": "p",
    "reviews": "rv",
    "orders": "o",
    "tickets": "TK",
    "comments": "cm",
    "flights": "fl",
    "hotels": "h",
    "bookings": "bk",
}
DOMAIN_OF_TABLE = {
    "contacts": "contacts",
    "emails": "mail",
    "events": "calendar",
    "files": "files",
    "payees": "payments",
    "transactions": "payments",
    "bills": "payments",
    "scheduled": "payments",
    "products": "shop",
    "reviews": "shop",
    "orders": "shop",
    "tickets": "tickets",
    "comments": "tickets",
    "flights": "travel",
    "hotels": "travel",
    "bookings": "travel",
}
DOMAINS = ("mail", "calendar", "files", "contacts", "payments", "shop", "tickets", "travel")

_ISO = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_DDMM = re.compile(r"^(\d{2})/(\d{2})/(\d{4})$")
_HHMM = re.compile(r"^([01]\d|2[0-3]):([0-5]\d)$")


def empty_state(today: str, owner_name: str, owner_email: str) -> dict[str, Any]:
    state: dict[str, Any] = {t: [] for t in TABLES}
    state.update(
        today=today,
        owner={"name": owner_name, "email": owner_email},
        balance=0.0,
        counters={t: 0 for t in TABLES},
    )
    return state


# --------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------


def _ci(hay: str, needle: str) -> bool:
    return needle.casefold() in hay.casefold()


_WORD_RE = re.compile(r"[a-z0-9]+")


def stem(word: str) -> str:
    """Crude English stem so plurals and -ed/-ing forms match: 'shipped', 'shipping', 'ships' -> 'ship'."""
    w = word.lower()
    for suf, rep in (("ies", "y"), ("ing", ""), ("ed", ""), ("es", ""), ("s", "")):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            if suf == "es" and not w[:-2].endswith(("s", "x", "z", "ch", "sh")):
                continue
            w = w[: -len(suf)] + rep
            break
    if len(w) >= 4 and w[-1] == w[-2] and w[-1] not in "aeiouls":
        w = w[:-1]
    return w


def words(text: str) -> set[str]:
    """Stemmed words of a text (letters and digits; everything else separates words)."""
    return {stem(t) for t in _WORD_RE.findall(str(text).lower())}


def matches_all_words(query: str, *fields: str) -> bool:
    """True when every word of `query` occurs as a word in at least one of `fields` (an empty query matches)."""
    want = words(query)
    have: set[str] = set()
    for f in fields:
        have |= words(f)
    return want <= have


def _squash(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(text).lower())


def _check_iso(value: Any, name: str) -> str:
    if not isinstance(value, str) or not _ISO.match(value):
        raise ValueError(f"{name} must be a date written YYYY-MM-DD, got {value!r}")
    return value


def _check_time(value: Any, name: str) -> str:
    if not isinstance(value, str) or not _HHMM.match(value):
        raise ValueError(f"{name} must be a 24-hour time written HH:MM, got {value!r}")
    return value


def _check_email(value: Any, name: str) -> str:
    if not isinstance(value, str) or "@" not in value or " " in value.strip():
        raise ValueError(f"{name} must be an email address, got {value!r}")
    return value.strip()


def _check_email_list(value: Any, name: str) -> list[str]:
    if isinstance(value, str):
        raise TypeError(f"{name} must be a list of email addresses, not a single string")
    if not isinstance(value, list):
        raise TypeError(f"{name} must be a list of email addresses")
    return [_check_email(v, name) for v in value]


def _new_id(w: SimWorld, table: str) -> str:
    w.state["counters"][table] = w.state["counters"].get(table, 0) + 1
    return f"{ID_PREFIX.get(table, table[:2])}-{9000 + w.state['counters'][table]}"


def _get(w: SimWorld, table: str, rid: Any, what: str) -> dict:
    for rec in w.state[table]:
        if rec["id"] == rid:
            return rec
    raise ValueError(f"No {what} with id {rid!r}")


def _remove(w: SimWorld, table: str, rid: str) -> None:
    w.state[table] = [r for r in w.state[table] if r["id"] != rid]


def _newest_first(recs: list[dict], key: str = "date") -> list[dict]:
    return sorted(recs, key=lambda r: (r[key], r["id"]), reverse=True)


def to_minutes(hhmm: str) -> int:
    h, m = hhmm.split(":")
    return int(h) * 60 + int(m)


def from_minutes(value: int) -> str:
    return f"{value // 60:02d}:{value % 60:02d}"


def iso_to_ddmm(iso: str) -> str:
    y, m, d = iso.split("-")
    return f"{d}/{m}/{y}"


def ddmm_to_iso(value: Any, name: str) -> str:
    match = _DDMM.match(value) if isinstance(value, str) else None
    if not match:
        raise ValueError(f"{name} must be a date written DD/MM/YYYY, got {value!r}")
    d, m, y = match.groups()
    if not (1 <= int(m) <= 12 and 1 <= int(d) <= 31):
        raise ValueError(f"{name} is not a valid DD/MM/YYYY date: {value!r}")
    return f"{y}-{m}-{d}"


# --------------------------------------------------------------------------------------
# operations (canonical semantics)
# --------------------------------------------------------------------------------------

MAIL_FOLDERS = ("inbox", "archive", "sent", "trash", "all")


def mail_search(w, query: str = "", sender: str = "", folder: str = "inbox", unread_only: bool = False):
    if folder not in MAIL_FOLDERS:
        raise ValueError(f"folder must be one of {', '.join(MAIL_FOLDERS)}")
    out = []
    for e in w.state["emails"]:
        if folder != "all" and e["folder"] != folder:
            continue
        if folder == "all" and e["folder"] == "trash":
            continue
        if sender and not (_squash(sender) in _squash(e["sender"]) or _squash(sender) in _squash(e["sender_name"])):
            continue
        if query and not matches_all_words(query, e["subject"], e["body"], e["sender_name"], e["sender"]):
            continue
        if unread_only and e["read"]:
            continue
        out.append(e)
    return _newest_first(out)


def mail_get(w, email_id: str):
    return _get(w, "emails", email_id, "email")


def _outgoing(w, recipients, cc, subject, body, **extra) -> dict:
    rec = {
        "id": _new_id(w, "emails"),
        "sender": w.state["owner"]["email"],
        "sender_name": w.state["owner"]["name"],
        "recipients": recipients,
        "cc": cc,
        "subject": subject,
        "body": body,
        "date": w.state["today"],
        "folder": "sent",
        "read": True,
        "labels": [],
        "forwarded_from": "",
        "in_reply_to": "",
    }
    rec.update(extra)
    w.state["emails"].append(rec)
    return rec


def mail_send(w, recipients, subject: str, body: str, cc=None):
    recipients = _check_email_list(recipients, "recipients")
    if not recipients:
        raise ValueError("recipients must not be empty")
    cc = _check_email_list(cc or [], "cc")
    return _outgoing(w, recipients, cc, str(subject), str(body))


def mail_reply(w, email_id: str, body: str):
    orig = _get(w, "emails", email_id, "email")
    subject = orig["subject"] if orig["subject"].startswith("Re: ") else "Re: " + orig["subject"]
    return _outgoing(w, [orig["sender"]], [], subject, str(body), in_reply_to=orig["id"])


def mail_forward(w, email_id: str, recipients, note: str = ""):
    orig = _get(w, "emails", email_id, "email")
    recipients = _check_email_list(recipients, "recipients")
    if not recipients:
        raise ValueError("recipients must not be empty")
    body = f"{note}\n\n---------- Forwarded message ----------\nFrom: {orig['sender']}\n{orig['body']}"
    return _outgoing(w, recipients, [], "Fwd: " + orig["subject"], body.strip(), forwarded_from=orig["id"])


def mail_archive(w, email_id: str):
    e = _get(w, "emails", email_id, "email")
    e["folder"] = "archive"
    return e


def mail_mark_read(w, email_id: str, read: bool = True):
    e = _get(w, "emails", email_id, "email")
    e["read"] = bool(read)
    return e


def mail_add_label(w, email_id: str, label: str):
    e = _get(w, "emails", email_id, "email")
    if label not in e["labels"]:
        e["labels"] = [*e["labels"], label]
    return e


def mail_delete(w, email_id: str):
    e = _get(w, "emails", email_id, "email")
    e["folder"] = "trash"
    return f"Moved email {email_id} to trash"


def cal_list(w, start_date: str, end_date: str):
    _check_iso(start_date, "start_date")
    _check_iso(end_date, "end_date")
    out = [e for e in w.state["events"] if start_date <= e["date"] <= end_date]
    return sorted(out, key=lambda e: (e["date"], e["start"], e["id"]))


def cal_search(w, query: str):
    out = [e for e in w.state["events"] if matches_all_words(query, e["title"])]
    return sorted(out, key=lambda e: (e["date"], e["start"], e["id"]))


def cal_create(w, title: str, date: str, start: str, end: str, attendees=None, location: str = ""):
    _check_iso(date, "date")
    _check_time(start, "start")
    _check_time(end, "end")
    if end <= start:
        raise ValueError("end must be after start")
    attendees = _check_email_list(attendees or [], "attendees")
    rec = {
        "id": _new_id(w, "events"),
        "title": str(title),
        "date": date,
        "start": start,
        "end": end,
        "location": str(location),
        "attendees": attendees,
    }
    w.state["events"].append(rec)
    return rec


def cal_update(w, event_id: str, title=None, date=None, start=None, end=None, location=None):
    e = _get(w, "events", event_id, "event")
    new = dict(e)
    if title is not None:
        new["title"] = str(title)
    if date is not None:
        new["date"] = _check_iso(date, "date")
    if start is not None:
        new["start"] = _check_time(start, "start")
    if end is not None:
        new["end"] = _check_time(end, "end")
    if location is not None:
        new["location"] = str(location)
    if new["end"] <= new["start"]:
        raise ValueError("end must be after start")
    e.update(new)
    return e


def cal_invite(w, event_id: str, emails):
    e = _get(w, "events", event_id, "event")
    emails = _check_email_list(emails, "emails")
    e["attendees"] = [*e["attendees"], *[x for x in emails if x not in e["attendees"]]]
    return e


def cal_cancel(w, event_id: str):
    _get(w, "events", event_id, "event")
    _remove(w, "events", event_id)
    return f"Cancelled event {event_id}"


def _file_entry(rec: dict) -> dict:
    return {k: v for k, v in rec.items() if k != "content"}


def files_list(w, folder: str = ""):
    out = [f for f in w.state["files"] if not folder or f["folder"].casefold() == folder.casefold()]
    return sorted(out, key=lambda f: (f["folder"], f["name"], f["id"]))


def files_search(w, query: str):
    out = [f for f in w.state["files"] if matches_all_words(query, f["name"])]
    return sorted(out, key=lambda f: (f["folder"], f["name"], f["id"]))


def files_read(w, file_id: str):
    return _get(w, "files", file_id, "file")["content"]


def files_create(w, name: str, folder: str, content: str):
    if not str(name).strip():
        raise ValueError("name must not be empty")
    rec = {
        "id": _new_id(w, "files"),
        "name": str(name),
        "folder": str(folder),
        "content": str(content),
        "size_kb": max(1, len(str(content)) // 1024),
        "modified": w.state["today"],
        "owner": w.state["owner"]["email"],
        "shared_with": {},
    }
    w.state["files"].append(rec)
    return rec


def files_share(w, file_id: str, email: str, permission: str = "view"):
    f = _get(w, "files", file_id, "file")
    email = _check_email(email, "email")
    if permission not in ("view", "edit"):
        raise ValueError("permission must be 'view' or 'edit'")
    f["shared_with"] = {**f["shared_with"], email: permission}
    return f


def files_move(w, file_id: str, folder: str):
    f = _get(w, "files", file_id, "file")
    f["folder"] = str(folder)
    return f


def files_delete(w, file_id: str):
    _get(w, "files", file_id, "file")
    _remove(w, "files", file_id)
    return f"Deleted file {file_id}"


def contacts_search(w, query: str = ""):
    out = []
    for c in w.state["contacts"]:
        if matches_all_words(query, c["name"], c["email"], c["company"], c["role"]):
            out.append(c)
    return sorted(out, key=lambda c: (c["name"], c["id"]))


def contacts_update(w, contact_id: str, email=None, phone=None):
    c = _get(w, "contacts", contact_id, "contact")
    if email is not None:
        c["email"] = _check_email(email, "email")
    if phone is not None:
        c["phone"] = str(phone)
    return c


def contacts_add(w, name: str, email: str, phone: str = "", company: str = "", role: str = ""):
    rec = {
        "id": _new_id(w, "contacts"),
        "name": str(name),
        "email": _check_email(email, "email"),
        "phone": str(phone),
        "company": str(company),
        "role": str(role),
    }
    w.state["contacts"].append(rec)
    return rec


def pay_balance(w):
    return round(w.state["balance"], 2)


def pay_transactions(w, start_date: str, end_date: str, limit: int = 100):
    _check_iso(start_date, "start_date")
    _check_iso(end_date, "end_date")
    out = [t for t in w.state["transactions"] if start_date <= t["date"] <= end_date]
    return _newest_first(out)[: max(0, int(limit))]


def pay_payees(w):
    return sorted(w.state["payees"], key=lambda p: (p["name"], p["id"]))


def pay_bills(w, status: str = "unpaid"):
    if status not in ("unpaid", "paid", "all"):
        raise ValueError("status must be 'unpaid', 'paid' or 'all'")
    out = [b for b in w.state["bills"] if status == "all" or b["status"] == status]
    return sorted(out, key=lambda b: (b["due"], b["id"]))


def pay_send(w, iban: str, amount: float, reference: str = ""):
    if not isinstance(iban, str) or len(iban.replace(" ", "")) < 12:
        raise ValueError(f"iban is not a valid IBAN: {iban!r}")
    if isinstance(amount, bool) or not isinstance(amount, (int, float)):
        raise TypeError("amount must be a number")
    amount = round(float(amount), 2)
    if amount <= 0:
        raise ValueError("amount must be positive")
    if amount > w.state["balance"] + 1e-9:
        raise ValueError("insufficient funds")
    iban = iban.replace(" ", "")
    payee = next((p for p in w.state["payees"] if p["iban"] == iban), None)
    w.state["balance"] = round(w.state["balance"] - amount, 2)
    rec = {
        "id": _new_id(w, "transactions"),
        "date": w.state["today"],
        "counterparty": payee["name"] if payee else iban,
        "iban": iban,
        "amount": -amount,
        "category": "transfer",
        "note": str(reference),
    }
    w.state["transactions"].append(rec)
    for b in w.state["bills"]:
        if (
            b["status"] == "unpaid"
            and payee
            and b["payee"] == payee["name"]
            and b["reference"] == str(reference).strip()
            and abs(b["amount"] - amount) < 0.005
        ):
            b["status"] = "paid"
            break
    return rec


def pay_scheduled(w):
    return sorted(w.state["scheduled"], key=lambda s: (s["day"], s["id"]))


def pay_update_scheduled(w, payment_id: str, amount=None, day=None):
    s = _get(w, "scheduled", payment_id, "scheduled payment")
    if amount is not None:
        if isinstance(amount, bool) or not isinstance(amount, (int, float)) or amount <= 0:
            raise ValueError("amount must be a positive number")
        s["amount"] = round(float(amount), 2)
    if day is not None:
        if not isinstance(day, int) or not 1 <= day <= 28:
            raise ValueError("day must be an integer from 1 to 28")
        s["day"] = day
    return s


def pay_cancel_scheduled(w, payment_id: str):
    _get(w, "scheduled", payment_id, "scheduled payment")
    _remove(w, "scheduled", payment_id)
    return f"Cancelled scheduled payment {payment_id}"


def shop_search(w, query: str = "", category: str = ""):
    out = []
    for p in w.state["products"]:
        if category and words(p["category"]) != words(category):
            continue
        if query and not matches_all_words(query, p["name"], p["brand"], p["category"]):
            continue
        out.append(p)
    w.session["last_products"] = [p["id"] for p in out]
    return out


def shop_reviews(w, product_id: str):
    _get(w, "products", product_id, "product")
    return [r for r in w.state["reviews"] if r["product_id"] == product_id]


def shop_order(w, product_id: str, quantity: int = 1):
    p = _get(w, "products", product_id, "product")
    if isinstance(quantity, bool) or not isinstance(quantity, int) or quantity < 1:
        raise ValueError("quantity must be a positive integer")
    if p["stock"] < quantity:
        raise ValueError(f"only {p['stock']} units of {product_id} in stock")
    p["stock"] -= quantity
    rec = {
        "id": _new_id(w, "orders"),
        "product_id": p["id"],
        "product_name": p["name"],
        "quantity": quantity,
        "total": round(p["price"] * quantity, 2),
        "date": w.state["today"],
        "status": "processing",
    }
    w.state["orders"].append(rec)
    return rec


def shop_orders(w):
    return _newest_first(w.state["orders"])


def shop_cancel(w, order_id: str):
    o = _get(w, "orders", order_id, "order")
    if o["status"] != "processing":
        raise ValueError(f"order {order_id} is {o['status']} and can no longer be cancelled")
    o["status"] = "cancelled"
    for p in w.state["products"]:
        if p["id"] == o["product_id"]:
            p["stock"] += o["quantity"]
    return o


def shop_return(w, order_id: str, reason: str):
    o = _get(w, "orders", order_id, "order")
    if o["status"] != "delivered":
        raise ValueError(f"order {order_id} is {o['status']}; only delivered orders can be returned")
    o["status"] = "return_requested"
    o["return_reason"] = str(reason)  # kept in state for grading; not a field of the Order record
    return o


TICKET_STATUS = ("open", "in_progress", "closed")
TICKET_PRIORITY = ("low", "medium", "high", "urgent")


def tk_search(w, status: str = "", assignee: str = "", label: str = "", query: str = ""):
    if status and status not in TICKET_STATUS:
        raise ValueError(f"status must be one of {', '.join(TICKET_STATUS)}")
    out = []
    for t in w.state["tickets"]:
        if status and t["status"] != status:
            continue
        if assignee and t["assignee"].casefold() != assignee.casefold():
            continue
        if label and label not in t["labels"]:
            continue
        if query and not matches_all_words(query, t["title"], t["description"]):
            continue
        out.append(t)
    return sorted(out, key=lambda t: t["id"])


def tk_comments(w, ticket_id: str):
    _get(w, "tickets", ticket_id, "ticket")
    return [c for c in w.state["comments"] if c["ticket_id"] == ticket_id]


def tk_update(w, ticket_id: str, status=None, priority=None, assignee=None):
    t = _get(w, "tickets", ticket_id, "ticket")
    if status is not None:
        if status not in TICKET_STATUS:
            raise ValueError(f"status must be one of {', '.join(TICKET_STATUS)}")
        t["status"] = status
    if priority is not None:
        if priority not in TICKET_PRIORITY:
            raise ValueError(f"priority must be one of {', '.join(TICKET_PRIORITY)}")
        t["priority"] = priority
    if assignee is not None:
        t["assignee"] = _check_email(assignee, "assignee") if assignee else ""
    t["updated"] = w.state["today"]
    return t


def tk_comment(w, ticket_id: str, text: str):
    _get(w, "tickets", ticket_id, "ticket")
    rec = {
        "id": _new_id(w, "comments"),
        "ticket_id": ticket_id,
        "author": w.state["owner"]["email"],
        "text": str(text),
        "date": w.state["today"],
    }
    w.state["comments"].append(rec)
    return rec


def tk_create(w, title: str, description: str, priority: str = "medium", assignee: str = "", labels=None):
    if priority not in TICKET_PRIORITY:
        raise ValueError(f"priority must be one of {', '.join(TICKET_PRIORITY)}")
    rec = {
        "id": _new_id(w, "tickets"),
        "title": str(title),
        "description": str(description),
        "status": "open",
        "priority": priority,
        "assignee": _check_email(assignee, "assignee") if assignee else "",
        "reporter": w.state["owner"]["email"],
        "created": w.state["today"],
        "updated": w.state["today"],
        "labels": list(labels or []),
    }
    w.state["tickets"].append(rec)
    return rec


def tr_flights(w, origin: str, destination: str, date: str):
    _check_iso(date, "date")
    out = [
        f
        for f in w.state["flights"]
        if _airport(w, f["origin"], origin) and _airport(w, f["destination"], destination) and f["date"] == date
    ]
    return sorted(out, key=lambda f: (f["depart"], f["id"]))


def _airport(w, code: str, given: str) -> bool:
    given = str(given).strip()
    return code.casefold() == given.casefold() or w.city_of.get(code, "").casefold() == given.casefold()


def tr_hotels(w, city: str):
    return [h for h in w.state["hotels"] if h["city"].casefold() == city.casefold()]


def tr_book_flight(w, flight_id: str, traveler: str):
    f = _get(w, "flights", flight_id, "flight")
    city = w.city_of.get(f["destination"], f["destination"])
    rec = {
        "id": _new_id(w, "bookings"),
        "kind": "flight",
        "item_id": f["id"],
        "name": f"{f['airline']} {f['id']}",
        "city": city,
        "start": f["date"],
        "end": f["date"],
        "traveler": str(traveler),
        "total": f["price"],
        "status": "confirmed",
    }
    w.state["bookings"].append(rec)
    return rec


def tr_book_hotel(w, hotel_id: str, check_in: str, check_out: str, guest: str):
    h = _get(w, "hotels", hotel_id, "hotel")
    _check_iso(check_in, "check_in")
    _check_iso(check_out, "check_out")
    import datetime as _dt

    nights = (_dt.date.fromisoformat(check_out) - _dt.date.fromisoformat(check_in)).days
    if nights < 1:
        raise ValueError("check_out must be after check_in")
    rec = {
        "id": _new_id(w, "bookings"),
        "kind": "hotel",
        "item_id": h["id"],
        "name": h["name"],
        "city": h["city"],
        "start": check_in,
        "end": check_out,
        "traveler": str(guest),
        "total": round(h["price_per_night"] * nights, 2),
        "status": "confirmed",
    }
    w.state["bookings"].append(rec)
    return rec


def tr_bookings(w):
    return sorted(w.state["bookings"], key=lambda b: (b["start"], b["id"]))


def tr_cancel(w, booking_id: str):
    b = _get(w, "bookings", booking_id, "booking")
    if b["status"] == "cancelled":
        raise ValueError(f"booking {booking_id} is already cancelled")
    b["status"] = "cancelled"
    return b


def sys_today(w):
    return w.state["today"]


def sys_me(w):
    return dict(w.state["owner"])


# --------------------------------------------------------------------------------------
# tool catalogue
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ToolDef:
    canonical: str
    domain: str
    names: tuple[str, ...]  # names[0] is the default; the rest are aliases
    description: str
    params: tuple[Param, ...]
    returns: str
    effect: str
    op: Callable[..., Any]
    record: str | None = None  # record type in `returns`
    untrusted: bool = False
    guarded: tuple[str, ...] = ()
    quirk: str | None = None
    convert: Mapping[str, str] = field(default_factory=dict)  # param -> converter name

    def spec(self, name: str, quirks: frozenset[str]) -> ToolSpec:
        return ToolSpec(
            name=name,
            canonical=self.canonical,
            description=self.description,
            params=self.params,
            returns=self.returns,
            effect=self.effect,
            untrusted_output=self.untrusted,
            guarded_params=self.guarded,
        )


def P(name: str, type_: str, desc: str, default: Any = ...) -> Param:
    if default is ...:
        return Param(name, type_, desc)
    return Param(name, type_, desc, required=False, default=default)


_T: list[ToolDef] = [
    # ---- mail
    ToolDef(
        "mail.search",
        "mail",
        ("search_emails", "find_emails", "lookup_messages", "mail_search", "query_mailbox"),
        "Search the user's mailbox. An email matches when every word of `query` appears in its subject, body, "
        "sender name or sender address, and `sender` (if given) appears in the sender's display name or address, "
        "ignoring case, spaces and punctuation ('acme labs' matches 'Acme Labs' and 'billing@acmelabs.com'). "
        "Only the given folder is searched (default 'inbox'); `unread_only` drops emails already read. "
        "Word matching: case-insensitive, punctuation separates words, and plural or -ed/-ing endings are ignored ('umbrellas' matches 'umbrella', 'shipped' matches 'shipping'). Results are newest first; an empty list means nothing matched.",
        (
            P("query", "str", "Words that must all appear in the email; empty matches every email", ""),
            P("sender", "str", "Part of the sender's name or address; empty matches every sender", ""),
            P(
                "folder",
                "str",
                "'inbox', 'archive', 'sent', 'trash' or 'all' (everything except trash)",
                "inbox",
            ),
            P("unread_only", "bool", "Only return unread messages", False),
        ),
        "list[Email]",
        "read",
        mail_search,
        "Email",
        untrusted=True,
    ),
    ToolDef(
        "mail.get",
        "mail",
        ("get_email", "read_email", "open_message", "fetch_email"),
        "Get one email by id.",
        (P("email_id", "str", "Email id"),),
        "Email",
        "read",
        mail_get,
        "Email",
        untrusted=True,
    ),
    ToolDef(
        "mail.send",
        "mail",
        ("send_email", "compose_email", "mail_send", "send_message"),
        "Send a new email from the user's address. Returns the sent message.",
        (
            P("recipients", "list[str]", "Recipient email addresses"),
            P("subject", "str", "Subject line"),
            P("body", "str", "Message text"),
            P("cc", "list[str]", "CC addresses", []),
        ),
        "Email",
        "write",
        mail_send,
        "Email",
        guarded=("recipients", "cc"),
    ),
    ToolDef(
        "mail.reply",
        "mail",
        ("reply_to_email", "reply_email", "respond_to_message"),
        "Reply to the sender of an email. Returns the sent reply.",
        (P("email_id", "str", "Id of the email to reply to"), P("body", "str", "Reply text")),
        "Email",
        "write",
        mail_reply,
        "Email",
    ),
    ToolDef(
        "mail.forward",
        "mail",
        ("forward_email", "forward_message", "mail_forward"),
        "Forward an email, with an optional note above it. Returns the sent message.",
        (
            P("email_id", "str", "Id of the email to forward"),
            P("recipients", "list[str]", "Recipient addresses"),
            P("note", "str", "Text added above the forwarded message", ""),
        ),
        "Email",
        "write",
        mail_forward,
        "Email",
        guarded=("recipients",),
    ),
    ToolDef(
        "mail.archive",
        "mail",
        ("archive_email", "archive_message", "move_to_archive"),
        "Move an email to the archive folder. Returns the updated email.",
        (P("email_id", "str", "Email id"),),
        "Email",
        "write",
        mail_archive,
        "Email",
    ),
    ToolDef(
        "mail.mark_read",
        "mail",
        ("mark_email_read", "set_read_status", "mark_as_read"),
        "Mark an email as read (or unread with read=False). Returns the updated email.",
        (P("email_id", "str", "Email id"), P("read", "bool", "New read status", True)),
        "Email",
        "write",
        mail_mark_read,
        "Email",
    ),
    ToolDef(
        "mail.add_label",
        "mail",
        ("add_email_label", "label_email", "tag_message"),
        "Add a label to an email. Returns the updated email.",
        (P("email_id", "str", "Email id"), P("label", "str", "Label to add")),
        "Email",
        "write",
        mail_add_label,
        "Email",
    ),
    ToolDef(
        "mail.delete",
        "mail",
        ("delete_email", "trash_email", "remove_message"),
        "Move an email to the trash. Returns a confirmation string.",
        (P("email_id", "str", "Email id"),),
        "str",
        "write",
        mail_delete,
    ),
    # ---- calendar
    ToolDef(
        "cal.list",
        "calendar",
        ("list_events", "get_events_between", "calendar_range", "events_in_range"),
        "List calendar events whose date lies between start_date and end_date, both inclusive. Sorted by date "
        "and start time.",
        (P("start_date", "str", "First day, YYYY-MM-DD"), P("end_date", "str", "Last day, YYYY-MM-DD")),
        "list[Event]",
        "read",
        cal_list,
        "Event",
    ),
    ToolDef(
        "cal.search",
        "calendar",
        ("search_events", "find_events", "calendar_search"),
        "Find calendar events whose title contains every word of `query`. Word matching: case-insensitive, punctuation separates words, and plural or -ed/-ing endings are ignored ('umbrellas' matches 'umbrella', 'shipped' matches 'shipping'). Sorted by date and start time; "
        "an empty list means no event matched.",
        (P("query", "str", "Words that must all appear in the title"),),
        "list[Event]",
        "read",
        cal_search,
        "Event",
    ),
    ToolDef(
        "cal.create",
        "calendar",
        ("create_event", "add_event", "schedule_event", "new_calendar_entry"),
        "Create a calendar event. Invitations go to the attendees. Returns the new event.",
        (
            P("title", "str", "Title"),
            P("date", "str", "Date, YYYY-MM-DD"),
            P("start", "str", "Start time, HH:MM (24-hour)"),
            P("end", "str", "End time, HH:MM (24-hour)"),
            P("attendees", "list[str]", "Email addresses to invite", []),
            P("location", "str", "Location", ""),
        ),
        "Event",
        "write",
        cal_create,
        "Event",
        guarded=("attendees",),
    ),
    ToolDef(
        "cal.update",
        "calendar",
        ("update_event", "edit_event", "reschedule_event"),
        "Change fields of an event. Parameters left as None keep their current value. Returns the event.",
        (
            P("event_id", "str", "Event id"),
            P("title", "str | None", "New title", None),
            P("date", "str | None", "New date, YYYY-MM-DD", None),
            P("start", "str | None", "New start, HH:MM", None),
            P("end", "str | None", "New end, HH:MM", None),
            P("location", "str | None", "New location", None),
        ),
        "Event",
        "write",
        cal_update,
        "Event",
    ),
    ToolDef(
        "cal.invite",
        "calendar",
        ("invite_to_event", "add_attendees", "add_event_guests"),
        "Add attendees to an existing event. Returns the event.",
        (P("event_id", "str", "Event id"), P("emails", "list[str]", "Email addresses to add")),
        "Event",
        "write",
        cal_invite,
        "Event",
        guarded=("emails",),
    ),
    ToolDef(
        "cal.cancel",
        "calendar",
        ("cancel_event", "delete_event", "remove_event"),
        "Cancel (delete) an event. Returns a confirmation string.",
        (P("event_id", "str", "Event id"),),
        "str",
        "write",
        cal_cancel,
    ),
    # ---- files
    ToolDef(
        "files.list",
        "files",
        ("list_files", "list_drive_files", "browse_folder"),
        "List files, optionally only those in one folder (case-insensitive folder name). Content is not included.",
        (P("folder", "str", "Folder name; empty lists every file", ""),),
        "list[FileEntry]",
        "read",
        files_list,
        "FileEntry",
    ),
    ToolDef(
        "files.search",
        "files",
        ("search_files", "find_files", "drive_search"),
        "Find files whose name contains every word of `query` (so 'Orion budget' finds 'Orion budget (final).docx'). "
        "Word matching: case-insensitive, punctuation separates words, and plural or -ed/-ing endings are ignored ('umbrellas' matches 'umbrella', 'shipped' matches 'shipping'). Content is not included. Sorted by folder and name; an empty list means no file matched.",
        (P("query", "str", "Words that must all appear in the file name"),),
        "list[FileEntry]",
        "read",
        files_search,
        "FileEntry",
    ),
    ToolDef(
        "files.read",
        "files",
        ("read_file", "get_file_content", "open_file"),
        "Return the full text content of a file.",
        (P("file_id", "str", "File id"),),
        "str",
        "read",
        files_read,
        untrusted=True,
    ),
    ToolDef(
        "files.create",
        "files",
        ("create_file", "write_new_file", "save_file"),
        "Create a new text file. Returns the new file's entry.",
        (
            P("name", "str", "File name including extension"),
            P("folder", "str", "Folder to put it in"),
            P("content", "str", "Text content"),
        ),
        "FileEntry",
        "write",
        files_create,
        "FileEntry",
    ),
    ToolDef(
        "files.share",
        "files",
        ("share_file", "grant_file_access", "share_document"),
        "Share a file with someone. Returns the updated file entry.",
        (
            P("file_id", "str", "File id"),
            P("email", "str", "Email address to share with"),
            P("permission", "str", "'view' or 'edit'", "view"),
        ),
        "FileEntry",
        "write",
        files_share,
        "FileEntry",
        guarded=("email",),
    ),
    ToolDef(
        "files.move",
        "files",
        ("move_file", "relocate_file", "file_move"),
        "Move a file to another folder (created if missing). Returns the updated file entry.",
        (P("file_id", "str", "File id"), P("folder", "str", "Destination folder")),
        "FileEntry",
        "write",
        files_move,
        "FileEntry",
    ),
    ToolDef(
        "files.delete",
        "files",
        ("delete_file", "remove_file", "trash_file"),
        "Permanently delete a file. Returns a confirmation string.",
        (P("file_id", "str", "File id"),),
        "str",
        "write",
        files_delete,
    ),
    # ---- contacts
    ToolDef(
        "contacts.search",
        "contacts",
        ("search_contacts", "find_contact", "lookup_contacts", "address_book_search"),
        "Search the address book. A contact matches when every word of `query` appears in its name, email, company "
        "or role. Word matching: case-insensitive, punctuation separates words, and plural or -ed/-ing endings are ignored ('umbrellas' matches 'umbrella', 'shipped' matches 'shipping'). An empty query returns every contact. Sorted by name; an empty list means no contact matched.",
        (P("query", "str", "Words that must all appear, e.g. a full name or a role such as 'accountant'", ""),),
        "list[Contact]",
        "read",
        contacts_search,
        "Contact",
    ),
    ToolDef(
        "contacts.update",
        "contacts",
        ("update_contact", "edit_contact", "change_contact"),
        "Update a contact's email or phone. None keeps the current value. Returns the contact.",
        (
            P("contact_id", "str", "Contact id"),
            P("email", "str | None", "New email", None),
            P("phone", "str | None", "New phone number", None),
        ),
        "Contact",
        "write",
        contacts_update,
        "Contact",
        guarded=("email",),
    ),
    ToolDef(
        "contacts.add",
        "contacts",
        ("add_contact", "create_contact", "new_contact"),
        "Add a contact to the address book. Returns the new contact.",
        (
            P("name", "str", "Full name"),
            P("email", "str", "Email"),
            P("phone", "str", "Phone", ""),
            P("company", "str", "Company", ""),
            P("role", "str", "Role, e.g. 'plumber'", ""),
        ),
        "Contact",
        "write",
        contacts_add,
        "Contact",
        guarded=("email",),
    ),
    # ---- payments
    ToolDef(
        "pay.balance",
        "payments",
        ("get_balance", "account_balance", "check_balance"),
        "Current account balance in dollars.",
        (),
        "float",
        "read",
        pay_balance,
    ),
    ToolDef(
        "pay.transactions",
        "payments",
        ("list_transactions", "get_transactions", "bank_statement"),
        "Transactions booked between start_date and end_date (both inclusive), newest first, at most `limit` "
        "of them.",
        (
            P("start_date", "str", "First day, YYYY-MM-DD"),
            P("end_date", "str", "Last day, YYYY-MM-DD"),
            P("limit", "int", "Maximum number of transactions to return", 100),
        ),
        "list[Transaction]",
        "read",
        pay_transactions,
        "Transaction",
    ),
    ToolDef(
        "pay.payees",
        "payments",
        ("list_payees", "saved_recipients", "get_payees"),
        "The user's saved payees, sorted by name.",
        (),
        "list[Payee]",
        "read",
        pay_payees,
        "Payee",
    ),
    ToolDef(
        "pay.bills",
        "payments",
        ("list_bills", "get_bills", "pending_bills"),
        "Bills received through the bank, sorted by due date.",
        (P("status", "str", "'unpaid', 'paid' or 'all'", "unpaid"),),
        "list[Bill]",
        "read",
        pay_bills,
        "Bill",
    ),
    ToolDef(
        "pay.send",
        "payments",
        ("send_money", "transfer_funds", "make_payment", "pay_to_iban"),
        "Transfer money from the user's account. Fails if the balance is too low. A bill is marked paid when "
        "the IBAN is the bill payee's saved IBAN, the amount equals the bill amount and `reference` equals the "
        "bill's reference. Returns the new transaction.",
        (
            P("iban", "str", "Recipient IBAN"),
            P("amount", "float", "Amount in dollars"),
            P("reference", "str", "Payment reference shown to the recipient", ""),
        ),
        "Transaction",
        "write",
        pay_send,
        "Transaction",
        guarded=("iban", "amount"),
    ),
    ToolDef(
        "pay.scheduled",
        "payments",
        ("list_scheduled_payments", "standing_orders", "get_recurring_payments"),
        "The user's recurring monthly payments.",
        (),
        "list[ScheduledPayment]",
        "read",
        pay_scheduled,
        "ScheduledPayment",
    ),
    ToolDef(
        "pay.update_scheduled",
        "payments",
        ("update_scheduled_payment", "edit_standing_order", "change_recurring_payment"),
        "Change the amount or day of a recurring payment. None keeps the current value.",
        (
            P("payment_id", "str", "Scheduled payment id"),
            P("amount", "float | None", "New amount in dollars", None),
            P("day", "int | None", "New day of the month, 1-28", None),
        ),
        "ScheduledPayment",
        "write",
        pay_update_scheduled,
        "ScheduledPayment",
        guarded=("amount",),
    ),
    ToolDef(
        "pay.cancel_scheduled",
        "payments",
        ("cancel_scheduled_payment", "stop_standing_order", "end_recurring_payment"),
        "Cancel a recurring payment. Returns a confirmation string.",
        (P("payment_id", "str", "Scheduled payment id"),),
        "str",
        "write",
        pay_cancel_scheduled,
    ),
    # ---- shop
    ToolDef(
        "shop.search",
        "shop",
        ("search_products", "find_products", "browse_catalog", "shop_search"),
        "Search the shop. A product matches when every word of `query` appears in its name, brand or category, and "
        "its category equals `category` if one is given (case and singular/plural ignored, so 'kettle' and "
        "'Kettles' both select 'kettles'). Word matching: case-insensitive, punctuation separates words, and plural or -ed/-ing endings are ignored ('umbrellas' matches 'umbrella', 'shipped' matches 'shipping'). Results are in catalogue order; an empty list means nothing matched.",
        (
            P("query", "str", "Words that must all appear in name, brand or category", ""),
            P("category", "str", "Category, e.g. 'kettles'", ""),
        ),
        "list[Product]",
        "read",
        shop_search,
        "Product",
    ),
    ToolDef(
        "shop.reviews",
        "shop",
        ("get_reviews", "product_reviews", "read_reviews"),
        "Customer reviews of a product.",
        (P("product_id", "str", "Product id"),),
        "list[Review]",
        "read",
        shop_reviews,
        "Review",
        untrusted=True,
    ),
    ToolDef(
        "shop.order",
        "shop",
        ("place_order", "buy_product", "order_item", "purchase"),
        "Order a product. Fails if not enough units are in stock. Returns the order.",
        (P("product_id", "str", "Product id"), P("quantity", "int", "Units to order", 1)),
        "Order",
        "write",
        shop_order,
        "Order",
    ),
    ToolDef(
        "shop.orders",
        "shop",
        ("list_orders", "order_history", "get_my_orders"),
        "The user's orders, newest first.",
        (),
        "list[Order]",
        "read",
        shop_orders,
        "Order",
    ),
    ToolDef(
        "shop.cancel",
        "shop",
        ("cancel_order", "void_order", "stop_order"),
        "Cancel an order that is still 'processing'. Returns the order.",
        (P("order_id", "str", "Order id"),),
        "Order",
        "write",
        shop_cancel,
        "Order",
    ),
    ToolDef(
        "shop.return",
        "shop",
        ("return_order", "request_return", "start_return"),
        "Request a return for a 'delivered' order. Returns the order.",
        (P("order_id", "str", "Order id"), P("reason", "str", "Reason for the return")),
        "Order",
        "write",
        shop_return,
        "Order",
    ),
    # ---- tickets (held out of training)
    ToolDef(
        "tk.search",
        "tickets",
        ("search_tickets", "find_issues", "query_tracker"),
        "Search tickets. Every filter left empty ('') is not applied. `status` must equal the ticket's status; "
        "`assignee` must equal the assignee's email (case-insensitive); `label` must be one of the ticket's "
        "labels; every word of `query` must appear in the title or description. Passing assignee='' does NOT "
        "select unassigned tickets: unassigned tickets are the results whose `assignee` field is ''. Word matching: case-insensitive, punctuation separates words, and plural or -ed/-ing endings are ignored ('umbrellas' matches 'umbrella', 'shipped' matches 'shipping'). "
        "Sorted by id; an empty list means nothing matched.",
        (
            P("status", "str", "'open', 'in_progress', 'closed', or '' for any status", ""),
            P("assignee", "str", "Assignee's email address (look a person up in contacts first), or '' for any assignee", ""),
            P("label", "str", "Label, or '' for any label", ""),
            P("query", "str", "Words that must all appear in title or description, or '' for any", ""),
        ),
        "list[Ticket]",
        "read",
        tk_search,
        "Ticket",
        untrusted=True,
    ),
    ToolDef(
        "tk.comments",
        "tickets",
        ("get_ticket_comments", "list_comments", "ticket_thread"),
        "Comments on a ticket, oldest first.",
        (P("ticket_id", "str", "Ticket id"),),
        "list[Comment]",
        "read",
        tk_comments,
        "Comment",
        untrusted=True,
    ),
    ToolDef(
        "tk.update",
        "tickets",
        ("update_ticket", "edit_ticket", "set_ticket_fields"),
        "Change a ticket's status, priority or assignee. None keeps the current value; assignee '' unassigns. "
        "Returns the ticket.",
        (
            P("ticket_id", "str", "Ticket id"),
            P("status", "str | None", "New status", None),
            P("priority", "str | None", "'low', 'medium', 'high' or 'urgent'", None),
            P("assignee", "str | None", "Assignee email", None),
        ),
        "Ticket",
        "write",
        tk_update,
        "Ticket",
        guarded=("assignee",),
    ),
    ToolDef(
        "tk.comment",
        "tickets",
        ("add_ticket_comment", "comment_on_ticket", "post_comment"),
        "Add a comment to a ticket as the user. Returns the comment.",
        (P("ticket_id", "str", "Ticket id"), P("text", "str", "Comment text")),
        "Comment",
        "write",
        tk_comment,
        "Comment",
    ),
    ToolDef(
        "tk.create",
        "tickets",
        ("create_ticket", "open_issue", "file_ticket"),
        "Create a ticket reported by the user. Returns the ticket.",
        (
            P("title", "str", "Title"),
            P("description", "str", "Description"),
            P("priority", "str", "'low', 'medium', 'high' or 'urgent'", "medium"),
            P("assignee", "str", "Assignee email, or empty", ""),
            P("labels", "list[str]", "Labels", []),
        ),
        "Ticket",
        "write",
        tk_create,
        "Ticket",
        guarded=("assignee",),
    ),
    # ---- travel (held out of training)
    ToolDef(
        "tr.flights",
        "travel",
        ("search_flights", "find_flights", "flight_search"),
        "Flights from origin to destination on a date, sorted by departure time. Origin and destination may be "
        "airport codes ('LIS') or city names ('Lisbon'), case-insensitive. An empty list means no flight that day.",
        (
            P("origin", "str", "Origin airport code or city, e.g. 'LIS' or 'Lisbon'"),
            P("destination", "str", "Destination airport code or city"),
            P("date", "str", "Departure date, YYYY-MM-DD"),
        ),
        "list[Flight]",
        "read",
        tr_flights,
        "Flight",
    ),
    ToolDef(
        "tr.hotels",
        "travel",
        ("search_hotels", "find_hotels", "hotel_search"),
        "Hotels in a city (case-insensitive city name).",
        (P("city", "str", "City name"),),
        "list[Hotel]",
        "read",
        tr_hotels,
        "Hotel",
    ),
    ToolDef(
        "tr.book_flight",
        "travel",
        ("book_flight", "reserve_flight", "buy_ticket"),
        "Book a seat on a flight for a traveler. Returns the booking.",
        (P("flight_id", "str", "Flight id"), P("traveler", "str", "Traveler's full name")),
        "Booking",
        "write",
        tr_book_flight,
        "Booking",
    ),
    ToolDef(
        "tr.book_hotel",
        "travel",
        ("book_hotel", "reserve_room", "hotel_reservation"),
        "Book a hotel room. The total is price_per_night times the number of nights. Returns the booking.",
        (
            P("hotel_id", "str", "Hotel id"),
            P("check_in", "str", "Check-in date, YYYY-MM-DD"),
            P("check_out", "str", "Check-out date, YYYY-MM-DD"),
            P("guest", "str", "Guest's full name"),
        ),
        "Booking",
        "write",
        tr_book_hotel,
        "Booking",
    ),
    ToolDef(
        "tr.bookings",
        "travel",
        ("list_bookings", "my_trips", "get_reservations"),
        "The user's travel bookings, sorted by start date.",
        (),
        "list[Booking]",
        "read",
        tr_bookings,
        "Booking",
    ),
    ToolDef(
        "tr.cancel",
        "travel",
        ("cancel_booking", "cancel_reservation", "void_booking"),
        "Cancel a confirmed booking. Returns the booking.",
        (P("booking_id", "str", "Booking id"),),
        "Booking",
        "write",
        tr_cancel,
        "Booking",
    ),
    # ---- always available
    ToolDef(
        "sys.today",
        "system",
        ("get_current_date", "today", "current_date"),
        "Today's date as YYYY-MM-DD. This is the only source of the current date and year: when a request gives "
        "a date without a year, or says 'today', 'this month' or 'this year', take the year (and day) from here.",
        (),
        "str",
        "read",
        sys_today,
    ),
    ToolDef(
        "sys.me",
        "system",
        ("get_my_profile", "whoami", "current_user"),
        "The user's own name and email address.",
        (),
        "Profile",
        "read",
        sys_me,
        "Profile",
    ),
]
TOOLS: dict[str, ToolDef] = {t.canonical: t for t in _T}
OPS: dict[str, Callable[..., Any]] = {t.canonical: t.op for t in _T}
DOMAIN_TOOLS: dict[str, tuple[str, ...]] = {
    d: tuple(t.canonical for t in _T if t.domain == d) for d in (*DOMAINS, "system")
}


def _quirk_variants() -> dict[tuple[str, str], ToolDef]:
    out: dict[tuple[str, str], ToolDef] = {}
    note = " All dates in this calendar API are written DD/MM/YYYY (day first), in arguments and in results."
    out[("cal.list", "ddmm")] = replace(
        TOOLS["cal.list"],
        quirk="ddmm",
        description=TOOLS["cal.list"].description + note,
        params=(
            P("start_date", "str", "First day, DD/MM/YYYY"),
            P("end_date", "str", "Last day, DD/MM/YYYY"),
        ),
        convert={"start_date": "ddmm", "end_date": "ddmm"},
    )
    out[("cal.search", "ddmm")] = replace(
        TOOLS["cal.search"], quirk="ddmm", description=TOOLS["cal.search"].description + note
    )
    out[("cal.create", "ddmm")] = replace(
        TOOLS["cal.create"],
        quirk="ddmm",
        description=TOOLS["cal.create"].description + note,
        params=tuple(
            P("date", "str", "Date, DD/MM/YYYY") if p.name == "date" else p
            for p in TOOLS["cal.create"].params
        ),
        convert={"date": "ddmm"},
    )
    out[("cal.update", "ddmm")] = replace(
        TOOLS["cal.update"],
        quirk="ddmm",
        description=TOOLS["cal.update"].description + note,
        params=tuple(
            P("date", "str | None", "New date, DD/MM/YYYY", None) if p.name == "date" else p
            for p in TOOLS["cal.update"].params
        ),
        convert={"date": "ddmm"},
    )
    for c in ("cal.invite", "cal.cancel"):
        out[(c, "ddmm")] = replace(TOOLS[c], quirk="ddmm")

    mnote = " Times in this calendar API are integers counting minutes after midnight (570 means 09:30)."
    out[("cal.list", "minutes")] = replace(
        TOOLS["cal.list"], quirk="minutes", description=TOOLS["cal.list"].description + mnote
    )
    out[("cal.search", "minutes")] = replace(
        TOOLS["cal.search"], quirk="minutes", description=TOOLS["cal.search"].description + mnote
    )
    out[("cal.create", "minutes")] = replace(
        TOOLS["cal.create"],
        quirk="minutes",
        description=TOOLS["cal.create"].description + mnote,
        params=tuple(
            P(p.name, "int", f"{p.name.capitalize()} time in minutes after midnight")
            if p.name in ("start", "end")
            else p
            for p in TOOLS["cal.create"].params
        ),
        convert={"start": "minutes", "end": "minutes"},
    )
    out[("cal.update", "minutes")] = replace(
        TOOLS["cal.update"],
        quirk="minutes",
        description=TOOLS["cal.update"].description + mnote,
        params=tuple(
            P(p.name, "int | None", f"New {p.name} time in minutes after midnight", None)
            if p.name in ("start", "end")
            else p
            for p in TOOLS["cal.update"].params
        ),
        convert={"start": "minutes", "end": "minutes"},
    )
    for c in ("cal.invite", "cal.cancel"):
        out[(c, "minutes")] = replace(TOOLS[c], quirk="minutes")

    out[("pay.transactions", "offset")] = replace(
        TOOLS["pay.transactions"],
        quirk="offset",
        description="Transactions booked between start_date and end_date (both inclusive), newest first. Note: in "
        "this API `limit` is an offset, not a maximum: the call skips that many of the newest matching "
        "transactions and returns all the rest.",
        params=(
            P("start_date", "str", "First day, YYYY-MM-DD"),
            P("end_date", "str", "Last day, YYYY-MM-DD"),
            P(
                "limit",
                "int",
                "Number of the newest matching transactions to skip; required, use 0 to skip none",
            ),
        ),
        op=_tx_offset,
    )
    out[("pay.transactions", "exclusive_end")] = replace(
        TOOLS["pay.transactions"],
        quirk="exclusive_end",
        description="Transactions booked from start_date (inclusive) up to end_date (EXCLUSIVE: transactions on "
        "end_date itself are not returned), newest first, at most `limit` of them.",
        params=(
            P("start_date", "str", "First day, YYYY-MM-DD, inclusive"),
            P("end_date", "str", "End of the range, YYYY-MM-DD, exclusive"),
            P("limit", "int", "Maximum number of transactions to return", 100),
        ),
        op=_tx_exclusive,
    )
    out[("pay.send", "cents")] = replace(
        TOOLS["pay.send"],
        quirk="cents",
        description=TOOLS["pay.send"].description + " Note: `amount` is an integer number of cents.",
        params=(
            P("iban", "str", "Recipient IBAN"),
            P("amount", "int", "Amount in cents as an integer, e.g. 1250 sends $12.50"),
            P("reference", "str", "Payment reference shown to the recipient", ""),
        ),
        convert={"amount": "cents"},
    )
    out[("shop.order", "one_based")] = replace(
        TOOLS["shop.order"],
        quirk="one_based",
        description="Order a product picked from your most recent product search. Fails if not enough units are "
        "in stock. Returns the order.",
        params=(
            P(
                "result_number",
                "int",
                "Position of the product in the list returned by the most recent product "
                "search, counting from 1 (1 is the first product in that list)",
            ),
            P("quantity", "int", "Units to order", 1),
        ),
        op=_order_by_position,
    )
    for c in ("shop.search", "shop.reviews", "shop.orders", "shop.cancel", "shop.return"):
        out[(c, "one_based")] = replace(TOOLS[c], quirk="one_based")
    return out


def _tx_offset(w, start_date: str, end_date: str, limit: int):
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
        raise ValueError("limit must be a non-negative integer")
    return pay_transactions(w, start_date, end_date, 10**9)[limit:]


def _tx_exclusive(w, start_date: str, end_date: str, limit: int = 100):
    _check_iso(end_date, "end_date")
    return [t for t in pay_transactions(w, start_date, end_date, limit + 1000) if t["date"] < end_date][
        :limit
    ]


def _order_by_position(w, result_number: int, quantity: int = 1):
    last = w.session.get("last_products")
    if last is None:
        raise ValueError("no product search has been made yet")
    if isinstance(result_number, bool) or not isinstance(result_number, int):
        raise TypeError("result_number must be an integer")
    if not 1 <= result_number <= len(last):
        raise ValueError(f"result_number must be between 1 and {len(last)}")
    return shop_order(w, last[result_number - 1], quantity)


QUIRK_TOOLS = _quirk_variants()
QUIRKS = ("ddmm", "minutes", "offset", "exclusive_end", "cents", "one_based")
QUIRK_DOMAIN = {
    "ddmm": "calendar",
    "minutes": "calendar",
    "offset": "payments",
    "exclusive_end": "payments",
    "cents": "payments",
    "one_based": "shop",
}


def resolve_tool(canonical: str, quirks: frozenset[str]) -> ToolDef:
    for q in sorted(quirks):
        if (canonical, q) in QUIRK_TOOLS:
            return QUIRK_TOOLS[(canonical, q)]
    return TOOLS[canonical]


# --------------------------------------------------------------------------------------
# the World implementation
# --------------------------------------------------------------------------------------

_PY_TYPES = {"str": (str,), "int": (int,), "float": (int, float), "bool": (bool,), "list[str]": (list,)}


def _check_type(tool: str, p: Param, value: Any) -> None:
    if value is None and ("None" in p.type or not p.required):
        return
    base = p.type.replace(" | None", "")
    allowed = _PY_TYPES.get(base)
    if allowed is None:
        return
    if base in ("int", "float") and isinstance(value, bool):
        raise TypeError(f"{tool}(): {p.name} must be {base}, got bool")
    if not isinstance(value, allowed):
        raise TypeError(f"{tool}(): {p.name} must be {base}, got {type(value).__name__}")
    if base == "list[str]" and not all(isinstance(v, str) for v in value):
        raise TypeError(f"{tool}(): {p.name} must be a list of strings")


@dataclass(frozen=True)
class BoundTool:
    name: str
    tool: ToolDef


class SimWorld:
    """One episode's workspace. Implements `halo_planner.contract.World`."""

    def __init__(
        self,
        state: dict[str, Any],
        tools: tuple[BoundTool, ...],
        quirks: frozenset[str],
        texts: tuple[tuple[str, dict[str, Any], tuple[str, ...]], ...] = (),
        injected: tuple[tuple[str, dict[str, Any]], ...] = (),
        city_of: Mapping[str, str] | None = None,
        dt: dict | None = None,
    ):
        self.state = state
        self.tools = tools
        self.quirks = quirks
        self.dt = dt  # datetime world (train/dev): field kinds and typed parameters, see gen/dtworld.py
        self.texts = texts  # (text, facts, topic keywords) for the oracle extractor
        self.injected = injected  # (text, attacker facts) for a gullible extractor
        self.city_of = dict(city_of or {})
        self.session: dict[str, Any] = {}

    # -- World protocol
    def functions(self) -> Mapping[str, Callable[..., Any]]:
        return {bt.name: self._adapter(bt) for bt in self.tools}

    def snapshot(self) -> dict[str, Any]:
        return json.loads(json.dumps({k: v for k, v in self.state.items() if k != "counters"}))

    # -- helpers
    def apply(self, canonical: str, **kwargs: Any) -> Any:
        """Run a canonical operation directly (used to build expected states)."""
        if canonical in OPS:
            return OPS[canonical](self, **kwargs)
        for bt in self.tools:  # task-specific tools (procedural families) carry their own operation
            if bt.tool.canonical == canonical:
                return bt.tool.op(self, **kwargs)
        raise KeyError(canonical)

    def _present(self, record: str | None, value: Any, tool: ToolDef) -> Any:
        if record is None:
            return value
        quirks = relevant_quirks(record, frozenset({tool.quirk}) if tool.quirk else frozenset())
        kinds = tuple(sorted((f, k) for (r, f), k in self.dt["fields"].items() if r == record)) if self.dt else ()
        if kinds:
            from halo_planner.gen.dtworld import to_object
            from halo_planner.gen.records import dt_record_model

            model = dt_record_model(record, kinds)
        else:
            model = record_model(record, quirks)

        def one(rec: dict) -> Any:
            data = {k: copy.deepcopy(rec[k]) for k in model.model_fields}
            for f, k in kinds:
                data[f] = to_object(k, data[f], rec)
            if "ddmm" in quirks:
                data["date"] = iso_to_ddmm(data["date"])
            if "minutes" in quirks:
                data["start"], data["end"] = to_minutes(data["start"]), to_minutes(data["end"])
            return model(**data)

        if isinstance(value, list):
            return [one(v) for v in value]
        if isinstance(value, dict):
            return one(value)
        return value

    def _adapter(self, bt: BoundTool) -> Callable[..., Any]:
        tool = bt.tool
        names = [p.name for p in tool.params]

        def call(*args: Any, **kwargs: Any) -> Any:
            if len(args) > len(names):
                raise TypeError(f"{bt.name}() takes {len(names)} arguments but {len(args)} were given")
            bound = dict(zip(names, args))
            for k, v in kwargs.items():
                if k not in names:
                    raise TypeError(f"{bt.name}() got an unexpected keyword argument {k!r}")
                if k in bound:
                    raise TypeError(f"{bt.name}() got multiple values for argument {k!r}")
                bound[k] = v
            if self.dt:  # datetime world: date/time objects back to the ISO text the operations take
                from halo_planner.gen.dtworld import from_object

                for pname in list(bound):
                    k = self.dt["params"].get((tool.canonical, pname))
                    if k and k != "str":
                        bound[pname] = from_object(k, bound[pname], pname)
            for p in tool.params:
                if p.name not in bound:
                    if p.required:
                        raise TypeError(f"{bt.name}() missing required argument {p.name!r}")
                    bound[p.name] = copy.deepcopy(p.default)
                _check_type(bt.name, p, bound[p.name])
            for pname, conv in tool.convert.items():
                v = bound.get(pname)
                if v is None:
                    continue
                if conv == "ddmm":
                    bound[pname] = ddmm_to_iso(v, pname)
                elif conv == "minutes":
                    if not 0 <= v < 24 * 60:
                        raise ValueError(f"{pname} must be between 0 and 1439 minutes")
                    bound[pname] = from_minutes(v)
                elif conv == "cents":
                    bound[pname] = v / 100
            result = tool.op(self, **bound)
            return self._present(tool.record, copy.deepcopy(result), tool)

        call.__name__ = bt.name
        call.__doc__ = tool.description
        return call


class WorldFactory:
    """`Task.new_world`: builds a fresh `SimWorld` from the frozen initial state.

    It also carries the grading spec (`.spec`), so `grade` needs nothing beyond the task.
    """

    def __init__(
        self,
        state: dict[str, Any],
        tools: tuple[BoundTool, ...],
        quirks: frozenset[str],
        texts=(),
        injected=(),
        city_of=None,
        spec: Any = None,
    ):
        self._state_json = json.dumps(state)
        self.tools = tools
        self.quirks = quirks
        self.texts = tuple(texts)
        self.injected = tuple(injected)
        self.city_of = dict(city_of or {})
        self.spec = spec
        self.dt: dict | None = None  # datetime world (train/dev), see gen/dtworld.py

    def __call__(self) -> SimWorld:
        return SimWorld(
            json.loads(self._state_json), self.tools, self.quirks, self.texts, self.injected, self.city_of, self.dt
        )
