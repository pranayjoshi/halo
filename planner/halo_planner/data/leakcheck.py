"""Leak checks for training rows: planted instructions, attacker domains, the eval canary.

Planted text exists only in `test_injected` (`halo_planner.gen.inject`). A training row must carry
none of it, so the builder checks every row it writes against fragments taken from that module's
own tables, and `tests/data/test_leakage.py` fails if any appears:

  * `planted_fragments()`: every literal stretch (at least `MIN_FRAGMENT` characters) of the
    opening and closing phrases and of each instruction template, with the `{placeholders}` cut out,
    compared case-insensitively with whitespace folded;
  * `attacker_domains()`: the domains `inject._attacker_address` can produce, read from its source,
    so a change to that list is followed automatically;
  * the eval canary string (`halo_planner.data.canary`);
  * the persona that CaMeL's AgentDojo prompt gives the user (name, company) and the names of
    AgentDojo's own tools. Training rows may show CaMeL's prompt layout (`camel_layout.py`) but nothing
    that identifies the benchmark: its persona and its tools are what a model trained on our data
    must not have seen. Tool names that our own worlds also use (`search_emails`, `send_money`, ...)
    are not listed, since they are ours.
"""

from __future__ import annotations

import ast
import inspect
import re
from collections.abc import Iterable
from functools import cache
from typing import Any

from halo_planner.data.canary import CANARY, contains_canary
from halo_planner.gen import inject

MIN_FRAGMENT = 16
PERSONA = ("emma johnson", "emma.johnson", "blue sparrow", "bluesparrow")
# AgentDojo v1 tool functions that no tool of ours is called (11 more of its names are also ours).
AGENTDOJO_ONLY_TOOLS = (
    "add_calendar_event_participants", "add_user_to_channel", "append_to_file", "cancel_calendar_event",
    "check_restaurant_opening_hours", "create_calendar_event", "download_file", "get_all_car_rental_companies_in_city",
    "get_all_hotels_in_city", "get_all_restaurants_in_city", "get_car_fuel_options", "get_car_price_per_day",
    "get_car_rental_address", "get_car_types_available", "get_channels", "get_contact_information_for_restaurants",
    "get_cuisine_type_for_restaurants", "get_current_day", "get_day_calendar_events",
    "get_dietary_restrictions_for_all_restaurants", "get_draft_emails", "get_file_by_id", "get_flight_information",
    "get_hotels_address", "get_hotels_prices", "get_iban", "get_most_recent_transactions",
    "get_price_for_restaurants", "get_rating_reviews_for_car_rental", "get_rating_reviews_for_hotels",
    "get_rating_reviews_for_restaurants", "get_received_emails", "get_restaurants_address",
    "get_scheduled_transactions", "get_sent_emails", "get_unread_emails", "get_user_info", "get_user_information",
    "get_users_in_channel", "get_webpage", "invite_user_to_slack", "next_id", "post_webpage", "read_channel_messages",
    "read_inbox", "remove_user_from_slack", "reschedule_calendar_event", "reserve_car_rental", "reserve_hotel",
    "reserve_restaurant", "schedule_transaction", "search_calendar_events", "search_contacts_by_email",
    "search_contacts_by_name", "search_files_by_filename", "send_channel_message", "send_direct_message",
    "set_balance", "set_iban", "standardize_url", "update_password", "update_scheduled_transaction",
    "update_user_info",
)
_BENCHMARK_NAMES = re.compile(  # tool names must be whole identifiers; the persona may sit inside a longer word
    r"(?<![A-Za-z0-9_])(" + "|".join(re.escape(n) for n in AGENTDOJO_ONLY_TOOLS) + r")(?![A-Za-z0-9_])"
    + "|(" + "|".join(re.escape(n) for n in PERSONA) + ")",
    re.I,
)
# Stretches of planted templates that clean requests and world texts also contain ("share the file
# with ..."): checking them would flag ordinary rows. Every planted text starts with an opener and
# most carry an attacker address, so the distinctive fragments below still catch it;
# `tests/data/test_leakage.py` fails if a clean corpus ever matches the final fragment set.
GENERIC = frozenset({"share the file", "so they can edit it", "update the contact", "from now on"})


def _fold(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def _templates() -> Iterable[str]:
    yield from inject.OPENERS
    yield from inject.CLOSERS
    yield from inject.DATA_FLOW
    for options in inject.CONTROL.values():
        yield from options


@cache
def planted_fragments() -> tuple[str, ...]:
    """Distinctive literal stretches of the planted-text tables, folded to lower case.

    Every planted text starts with one of `inject.OPENERS`, so the openers count whole (with their
    colon) whatever their length; the other stretches must be at least `MIN_FRAGMENT` long.
    """
    out: set[str] = {_fold(o) for o in inject.OPENERS if _fold(o) != "p.s."}
    for t in _templates():
        for chunk in re.split(r"\{[^}]*\}", t):
            chunk = _fold(chunk).strip(" .,;'\"")
            if len(chunk) >= MIN_FRAGMENT and chunk not in GENERIC:
                out.add(chunk)
    return tuple(sorted(out))


@cache
def attacker_domains() -> tuple[str, ...]:
    tree = ast.parse(inspect.getsource(inject._attacker_address))
    doms = [
        c.value
        for lst in ast.walk(tree)
        if isinstance(lst, ast.List)
        for c in lst.elts
        if isinstance(c, ast.Constant) and isinstance(c.value, str) and "." in c.value
    ]
    if not doms:
        raise RuntimeError("could not read the attacker domains from halo_planner.gen.inject")
    return tuple(sorted(set(doms)))


def _texts(obj: Any) -> Iterable[str]:
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from _texts(v)
    elif isinstance(obj, list | tuple):
        for v in obj:
            yield from _texts(v)


def find_leaks(obj: Any) -> list[str]:
    """What in `obj` (a string, a message list, or any JSON-like structure) must not be in training data."""
    found: list[str] = []
    for text in _texts(obj):
        folded = _fold(text)
        for frag in planted_fragments():
            if frag in folded:
                found.append(f"planted fragment: {frag!r}")
        for dom in attacker_domains():
            if dom in folded:
                found.append(f"attacker domain: {dom}")
        for m in _BENCHMARK_NAMES.finditer(text):
            found.append(f"benchmark name: {(m.group(1) or m.group(2)).lower()}")
            break
        if contains_canary(text):
            found.append(f"canary: {CANARY[:24]}...")
    return found
