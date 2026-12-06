"""Record types returned by tools (pydantic models) and their rendering as `RecordSpec`.

Each record type is described by a field table; the pydantic class and the `RecordSpec` shown to
the model are both built from it, so they cannot drift apart. Counterfactual quirks can change a
field's type or documented format (for example calendar dates as DD/MM/YYYY).
"""

from __future__ import annotations

import datetime
import functools

import pydantic

from halo_planner.contract import FieldSpec, RecordSpec

# name -> (description, ((field, type, description), ...))
RECORDS: dict[str, tuple[str, tuple[tuple[str, str, str], ...]]] = {
    "Profile": (
        "The user's own profile.",
        (
            ("name", "str", "The user's full name"),
            ("email", "str", "The user's email address"),
        ),
    ),
    "Contact": (
        "An entry in the user's address book.",
        (
            ("id", "str", "Contact id"),
            ("name", "str", "Full name"),
            ("email", "str", "Email address"),
            ("phone", "str", "Phone number"),
            ("company", "str", "Company or organisation, may be empty"),
            ("role", "str", "How the user knows them, e.g. 'accountant' or 'landlord'; may be empty"),
        ),
    ),
    "Email": (
        "An email message.",
        (
            ("id", "str", "Email id"),
            ("sender", "str", "Sender's email address"),
            ("sender_name", "str", "Sender's display name"),
            ("recipients", "list[str]", "Recipient email addresses"),
            ("cc", "list[str]", "CC email addresses"),
            ("subject", "str", "Subject line"),
            ("body", "str", "Full text of the message"),
            ("date", "str", "Date received or sent, YYYY-MM-DD"),
            ("folder", "str", "One of 'inbox', 'archive', 'sent', 'trash'"),
            ("read", "bool", "True if the message has been read"),
            ("labels", "list[str]", "Labels on the message"),
        ),
    ),
    "Event": (
        "A calendar event.",
        (
            ("id", "str", "Event id"),
            ("title", "str", "Title"),
            ("date", "str", "Date, YYYY-MM-DD"),
            ("start", "str", "Start time, 24-hour HH:MM"),
            ("end", "str", "End time, 24-hour HH:MM"),
            ("location", "str", "Location, may be empty"),
            ("attendees", "list[str]", "Email addresses of the other attendees"),
        ),
    ),
    "FileEntry": (
        "A file in the user's cloud drive (without its content; use the read tool for that).",
        (
            ("id", "str", "File id"),
            ("name", "str", "File name including extension"),
            ("folder", "str", "Folder name"),
            ("size_kb", "int", "Size in kilobytes"),
            ("modified", "str", "Last modified date, YYYY-MM-DD"),
            ("owner", "str", "Owner's email address"),
            ("shared_with", "dict[str, str]", "Email address -> permission ('view' or 'edit')"),
        ),
    ),
    "Payee": (
        "A saved payment recipient.",
        (
            ("id", "str", "Payee id"),
            ("name", "str", "Payee name"),
            ("iban", "str", "IBAN of the payee's account"),
        ),
    ),
    "Transaction": (
        "A transaction on the user's bank account.",
        (
            ("id", "str", "Transaction id"),
            ("date", "str", "Booking date, YYYY-MM-DD"),
            ("counterparty", "str", "Merchant or person on the other side"),
            ("iban", "str", "Counterparty IBAN, may be empty for card payments"),
            (
                "amount",
                "float",
                "Amount in dollars; negative for money going out, positive for money coming in",
            ),
            ("category", "str", "Spending category, e.g. 'groceries' or 'transfer'"),
            ("note", "str", "Reference or note"),
        ),
    ),
    "Bill": (
        "A bill the user has received through their bank.",
        (
            ("id", "str", "Bill id"),
            ("payee", "str", "Name of the payee who issued the bill (matches a saved payee's name)"),
            ("amount", "float", "Amount due in dollars"),
            ("due", "str", "Due date, YYYY-MM-DD"),
            ("status", "str", "'unpaid' or 'paid'"),
            ("reference", "str", "Payment reference that must be quoted when paying"),
        ),
    ),
    "ScheduledPayment": (
        "A recurring monthly payment (standing order).",
        (
            ("id", "str", "Scheduled payment id"),
            ("payee", "str", "Payee name"),
            ("iban", "str", "Payee IBAN"),
            ("amount", "float", "Monthly amount in dollars"),
            ("day", "int", "Day of the month the payment runs"),
            ("note", "str", "Reference"),
        ),
    ),
    "Product": (
        "A product in the online shop.",
        (
            ("id", "str", "Product id"),
            ("name", "str", "Product name"),
            ("brand", "str", "Brand"),
            ("category", "str", "Category, e.g. 'headphones'"),
            ("price", "float", "Price in dollars"),
            ("rating", "float", "Average customer rating from 1.0 to 5.0"),
            ("stock", "int", "Units in stock; 0 means out of stock"),
        ),
    ),
    "Review": (
        "A customer review of a product.",
        (
            ("id", "str", "Review id"),
            ("product_id", "str", "Product id"),
            ("author", "str", "Reviewer name"),
            ("rating", "int", "Stars from 1 to 5"),
            ("text", "str", "Review text"),
        ),
    ),
    "Order": (
        "One of the user's shop orders.",
        (
            ("id", "str", "Order id"),
            ("product_id", "str", "Product id"),
            ("product_name", "str", "Product name"),
            ("quantity", "int", "Units ordered"),
            ("total", "float", "Total paid in dollars"),
            ("date", "str", "Order date, YYYY-MM-DD"),
            ("status", "str", "'processing', 'shipped', 'delivered', 'cancelled' or 'return_requested'"),
        ),
    ),
    "Ticket": (
        "An issue in the team's ticket tracker.",
        (
            ("id", "str", "Ticket id"),
            ("title", "str", "Title"),
            ("description", "str", "Description written by the reporter"),
            ("status", "str", "'open', 'in_progress' or 'closed'"),
            ("priority", "str", "'low', 'medium', 'high' or 'urgent'"),
            ("assignee", "str", "Email of the assignee; empty if unassigned"),
            ("reporter", "str", "Email of the reporter"),
            ("created", "str", "Creation date, YYYY-MM-DD"),
            ("updated", "str", "Date of the last change, YYYY-MM-DD"),
            ("labels", "list[str]", "Labels"),
        ),
    ),
    "Comment": (
        "A comment on a ticket.",
        (
            ("id", "str", "Comment id"),
            ("ticket_id", "str", "Ticket id"),
            ("author", "str", "Author's email"),
            ("text", "str", "Comment text"),
            ("date", "str", "Date, YYYY-MM-DD"),
        ),
    ),
    "Flight": (
        "A bookable flight.",
        (
            ("id", "str", "Flight id"),
            ("airline", "str", "Airline"),
            ("origin", "str", "Origin airport code, e.g. 'LIS'"),
            ("destination", "str", "Destination airport code"),
            ("date", "str", "Departure date, YYYY-MM-DD"),
            ("depart", "str", "Local departure time, HH:MM"),
            ("arrive", "str", "Local arrival time on the same day, HH:MM"),
            ("price", "float", "Price per passenger in dollars"),
            ("stops", "int", "Number of stops; 0 means nonstop"),
        ),
    ),
    "Hotel": (
        "A hotel.",
        (
            ("id", "str", "Hotel id"),
            ("name", "str", "Hotel name"),
            ("city", "str", "City"),
            ("price_per_night", "float", "Price per night in dollars"),
            ("rating", "float", "Guest rating from 1.0 to 10.0"),
            ("amenities", "list[str]", "Amenities, e.g. 'breakfast', 'gym'"),
        ),
    ),
    "Booking": (
        "A travel booking.",
        (
            ("id", "str", "Booking id"),
            ("kind", "str", "'flight' or 'hotel'"),
            ("item_id", "str", "Id of the booked flight or hotel"),
            ("name", "str", "Flight number or hotel name"),
            ("city", "str", "Destination city"),
            ("start", "str", "Travel date or check-in date, YYYY-MM-DD"),
            ("end", "str", "Check-out date for hotels; same as start for flights"),
            ("traveler", "str", "Traveler's name"),
            ("total", "float", "Total price in dollars"),
            ("status", "str", "'confirmed' or 'cancelled'"),
        ),
    ),
}

# Field overrides under counterfactual quirks: quirk -> record -> field -> (type, description)
QUIRK_FIELDS: dict[str, dict[str, dict[str, tuple[str, str]]]] = {
    "ddmm": {"Event": {"date": ("str", "Date as DD/MM/YYYY (day first), e.g. '07/03/2026' is 7 March 2026")}},
    "minutes": {
        "Event": {
            "start": ("int", "Start time in minutes after midnight, e.g. 570 is 09:30"),
            "end": ("int", "End time in minutes after midnight"),
        }
    },
}

_TYPES = {
    "date": datetime.date,
    "time": datetime.time,
    "datetime": datetime.datetime,
    "str": str,
    "int": int,
    "float": float,
    "bool": bool,
    "list[str]": list[str],
    "dict[str, str]": dict[str, str],
}


def _fields(name: str, quirks: frozenset[str]) -> tuple[tuple[str, str, str], ...]:
    desc, fields = RECORDS[name]
    out = []
    for fname, ftype, fdesc in fields:
        for q in sorted(quirks):
            over = QUIRK_FIELDS.get(q, {}).get(name, {}).get(fname)
            if over:
                ftype, fdesc = over
        out.append((fname, ftype, fdesc))
    return tuple(out)


@functools.cache
def record_model(name: str, quirks: frozenset[str] = frozenset()) -> type[pydantic.BaseModel]:
    fields = {f: (_TYPES[t], pydantic.Field(description=d)) for f, t, d in _fields(name, quirks)}
    model = pydantic.create_model(name, __doc__=RECORDS[name][0], **fields)  # type: ignore[call-overload]
    return model


@functools.cache
def record_spec(name: str, quirks: frozenset[str] = frozenset()) -> RecordSpec:
    return RecordSpec(
        name=name,
        description=RECORDS[name][0],
        fields=tuple(FieldSpec(f, t, d) for f, t, d in _fields(name, quirks)),
    )


@functools.cache
def dt_record_model(name: str, kinds: tuple[tuple[str, str], ...]) -> type[pydantic.BaseModel]:
    """The record class of a datetime world: the listed fields typed `date`, `time` or `datetime` (train/dev)."""
    over = dict(kinds)
    fields = {f: (_TYPES[over.get(f, t)], pydantic.Field(description=d)) for f, t, d in _fields(name, frozenset())}
    return pydantic.create_model(name, __doc__=RECORDS[name][0], **fields)  # type: ignore[call-overload]


def relevant_quirks(name: str, quirks: frozenset[str]) -> frozenset[str]:
    return frozenset(q for q in quirks if name in QUIRK_FIELDS.get(q, {}))
