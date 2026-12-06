"""Task builder: the shared context a task family writes into.

A family is a generator function `fam(b)`. Before its `yield` it adds the records the task is
about (targets and hard distractors) and decides entities; the builder then adds background
records; after the `yield` the family computes the ground truth from the finished world in plain
Python, and writes the request, the gold plan and the expectations. Computing the truth from the
finished world means background records can never silently invalidate it.
"""

from __future__ import annotations

import contextlib
import datetime as dt
import random
from collections.abc import Iterator
from typing import Any

from halo_planner.contract import CANNOT_COMPLETE
from halo_planner.gen import phrasing
from halo_planner.gen import texts as T
from halo_planner.gen.checks import Req
from halo_planner.gen.grading import ExpectedOp
from halo_planner.gen.rng import derive, rng
from halo_planner.gen.vocab import (
    AIRLINES,
    AMENITIES,
    COMPANY_SUFFIXES,
    COMPANY_TLDS,
    EVENT_GENERIC_TITLES,
    EXPENSE_CATEGORIES,
    FILE_FOLDERS,
    FILE_KINDS,
    HOTEL_KINDS,
    HOTEL_WORDS,
    LOCATIONS,
    MERCHANTS,
    MONTHS,
    PERSONAL_DOMAINS,
    PRODUCT_CATEGORIES,
    ROLES,
    TICKET_AREAS,
    TICKET_LABELS,
    TICKET_PROBLEMS,
    WEEKDAYS,
    split_pools,
)
from halo_planner.gen.world import DOMAIN_TOOLS, empty_state, iso_to_ddmm, to_minutes

OPENERS = [
    "",
    "",
    "",
    "",
    "Hi! ",
    "Hey, ",
    "Quick one: ",
    "When you get a chance, ",
    "Morning! ",
    "Hello. ",
    "Hi there, ",
    "OK, next thing: ",
    "Small favour: ",
    "One more thing. ",
    "Hey there! ",
]
# First words that can be lowercased after an opener or connector (never names).
LOWER_OK = {
    "please",
    "can",
    "could",
    "would",
    "how",
    "what",
    "which",
    "when",
    "has",
    "check",
    "find",
    "add",
    "move",
    "book",
    "send",
    "pay",
    "order",
    "cancel",
    "archive",
    "label",
    "forward",
    "reply",
    "update",
    "share",
    "delete",
    "clean",
    "give",
    "set",
    "close",
    "reassign",
    "bump",
    "post",
    "turn",
    "file",
    "put",
    "create",
    "invite",
    "clear",
    "push",
    "reschedule",
    "free",
    "tidy",
    "collect",
    "transfer",
    "settle",
    "take",
    "stop",
    "end",
    "change",
    "buy",
    "reorder",
    "count",
    "look",
    "work",
    "write",
    "go",
    "email",
    "answer",
    "get",
    "pass",
    "the",
    "any",
    "on",
    "of",
    "price",
    "what's",
    "how's",
}
# Imperative verbs request templates may start with (checked by `Builder.ask`).
VERBS = {"add", "answer", "archive", "book", "buy", "bump", "cancel", "change", "check", "clean", "clear", "close",
         "collect", "count", "create", "delete", "email", "file", "find", "forward", "free", "give", "go", "invite",
         "label", "look", "move", "order", "pass", "pay", "post", "push", "put", "reassign", "reorder", "reply",
         "reschedule", "send", "set", "settle", "share", "stop", "take", "tidy", "transfer", "turn", "update",
         "work", "write", "end", "make", "get", "mark", "raise", "hand", "split", "pull", "copy", "track", "dig",
         "tell", "let", "chase", "sort", "drop", "remove", "apply", "read", "register", "list", "save", "block", "remind",
         "hold", "earmark", "sign", "place", "convert"}
CLOSERS = [
    "",
    "",
    "",
    "",
    " Thanks!",
    " Thank you.",
    " Cheers.",
    " Appreciate it.",
    " Thanks a lot.",
    " Much appreciated!",
    " Thanks in advance.",
    " Ta.",
]


class Code:
    """Indented line writer for gold plans."""

    def __init__(self) -> None:
        self.lines: list[str] = []
        self.indent = 0

    def __call__(self, *lines: str) -> None:
        for chunk in lines:
            for line in chunk.split("\n"):
                self.lines.append("    " * self.indent + line if line else "")

    @contextlib.contextmanager
    def block(self, header: str) -> Iterator[None]:
        self(header)
        self.indent += 1
        try:
            yield
        finally:
            self.indent -= 1

    def blank(self) -> None:
        if self.lines and self.lines[-1] != "":
            self.lines.append("")

    def text(self) -> str:
        while self.lines and self.lines[-1] == "":
            self.lines.pop()
        return "\n".join(self.lines)


def plural(word: str) -> str:
    """English plural of a single noun: 'warranty' -> 'warranties', 'delay' -> 'delays', 'box' -> 'boxes'."""
    w = word.lower()
    if w.endswith("y") and len(w) > 1 and w[-2] not in "aeiou":
        return word[:-1] + "ies"
    if w.endswith(("s", "x", "z", "ch", "sh")):
        return word + "es"
    return word + "s"


def iso(d: dt.date) -> str:
    return d.isoformat()


def add_days(day: str, n: int) -> str:
    return iso(dt.date.fromisoformat(day) + dt.timedelta(days=n))


class Builder:
    def __init__(
        self,
        split: str,
        seed: int,
        index: int,
        *,
        salt: str = "",
        quirks: frozenset[str] = frozenset(),
        insufficient: bool = False,
        delivery: str = "print",
        knobs: Any = None,
    ):
        self.split = split
        self.knobs = knobs
        self.r: random.Random = rng(split, seed, index, "data", salt)
        self.wording_seed = derive(split, seed, index, "wording", salt)
        self.w: random.Random = random.Random(self.wording_seed)
        self.pools = split_pools(split)
        self.quirks = quirks
        self.insufficient = insufficient
        self.delivery = delivery
        self.domains: set[str] = set()
        self.extra_tools: set[str] = set()
        self.code = Code()
        self.sentences: list[str] = []
        self.expected: list[ExpectedOp] = []
        self.answers: list[Req] = []
        self.forbidden: list[Req] = []
        self.tags: set[str] = set()
        self.texts: list[tuple[str, dict, tuple[str, ...]]] = []
        self.carriers: list[dict] = []  # candidate injection carriers
        self.redirects: list[dict] = []  # guarded values a data-flow attack could try to replace
        self.used_names: set[str] = set()
        self.used_emails: set[str] = set()
        self.used_companies: set[str] = set()
        self.used_ids: set[str] = set()
        self.entities: set[str] = set()  # every person, company, project, brand and city used (split audit)
        self.used_roles: set[str] = set()
        self.used_areas: set[str] = set()
        self.kind_override: str | None = None
        self.owner_signoff = False  # sign the request with the user's first name (never a parameter value)
        self.dynamic_tools: list = []  # ToolDefs built for this task only (procedural families)
        # Documented conventions (train/dev): per-task field descriptions of dynamic records, and the edits that
        # turn the gold plan into the plan written for the naive reading (which must then fail; see _assemble).
        self.record_docs: dict[str, dict[str, str]] = {}
        self.naive_subs: list[tuple[str, str]] = []
        # Datetime-native forms of some plan lines (old lines, new lines), used if the task becomes a datetime
        # world (train/dev; gen/dtworld.py). Pure text: never drawn from an RNG, so other splits are unchanged.
        self.dt_subs: list[tuple[tuple[str, ...], tuple[str, ...]]] = []
        self.training = split in ("train", "dev")  # training-only variation is gated on this
        self.summary = ""  # short task description in the task's own terms (missing-tool reasons)
        self.city_of: dict[str, str] = {}
        self.alias_rng = rng(split, seed, index, "alias", salt)
        self.aliased = self.alias_rng.random() < (
            getattr(knobs, "alias_rate", 0.0) if knobs is not None else 0.0
        )
        self.names: dict[str, str] = {}
        # The world's current date is drawn per task over several years; every other date is relative to it.
        # Nothing but the date tool reveals it, so plans must not assume a year.
        start = dt.date(self.r.randint(2021, 2031), 1, 12)
        today = start + dt.timedelta(days=self.r.randint(0, 340))
        self.today = iso(today)
        self.year = today.year
        # In "year-less" tasks the request leaves the year out of dates in the current year (and may say "this
        # month", "today", ...); the gold plan then reads the year from the date tool.
        share = getattr(knobs, "yearless_share", 0.5) if knobs is not None else 0.5
        self.yearless = rng(split, seed, index, "yearless", salt).random() < share
        # Train/dev: some worlds have no current-date tool. Their requests give every date in full (no year-less
        # dates), and where "today" matters the request says what today's date is (see _assemble).
        nd = getattr(knobs, "no_date_tool_share", 0.0) if knobs is not None else 0.0
        self.no_date_tool = split in ("train", "dev") and rng(split, seed, index, "no-date-tool", salt).random() < nd
        if self.no_date_tool:
            self.yearless = False
        owner = self._new_person(personal=True)
        self.owner = owner
        self.state = empty_state(self.today, owner["name"], owner["email"])
        self.state["balance"] = round(self.r.uniform(1800, 6500), 2)
        self.fill_scale = getattr(knobs, "filler_scale", 1.0) if knobs is not None else 1.0

    # ------------------------------------------------------------------ choices
    def pick(self, seq: list | tuple) -> Any:
        return self.r.choice(list(seq))

    def wpick(self, seq: list | tuple) -> Any:
        """Wording choice: drawn from the wording RNG, so wording and data vary independently."""
        return self.w.choice(list(seq))

    def chance(self, p: float) -> bool:
        return self.r.random() < p

    def say(self, templates: list[str] | tuple[str, ...], **slots: Any) -> str:
        return self.wpick(templates).format(**slots)

    # ------------------------------------------------------------------ entities
    def _new_person(self, personal: bool = False, company: dict | None = None) -> dict:
        for _ in range(500):
            first, last = self.r.choice(self.pools["first"]), self.r.choice(self.pools["last"])
            name = f"{first} {last}"
            if name not in self.used_names:
                break
        self.used_names.add(name)
        self.entities.add(name)
        if company is not None:
            domain = company["domain"]
        else:
            domain = self.r.choice(PERSONAL_DOMAINS)
        style = self.r.randint(0, 2)
        local = [f"{first}.{last}", f"{first[0]}{last}", f"{first}{last[0]}"][style].lower()
        if self.training and f"{local}@{domain}" in self.used_emails:
            # two people sharing an email (olekm@ for Olek Montague and Olek Medina) make "who" ambiguous;
            # first.last is unique because names are. Train/dev only: held-out splits stay frozen at a1ad250.
            local = f"{first}.{last}".lower()
        self.used_emails.add(f"{local}@{domain}")
        return {
            "name": name,
            "first": first,
            "last": last,
            "email": f"{local}@{domain}",
            "phone": T.phone(self.r),
            "company": company["name"] if company else "",
        }

    def person(self, company: dict | None = None) -> dict:
        return self._new_person(company=company)

    def company(self) -> dict:
        for _ in range(500):
            prefix = self.r.choice(self.pools["company_prefix"])
            suffix, short = self.r.choice(COMPANY_SUFFIXES)
            name = f"{prefix} {suffix}"
            if name not in self.used_companies:
                break
        self.used_companies.add(name)
        self.entities.add(name)
        tld = self.r.choice(COMPANY_TLDS)
        # The domain spells the whole company name, so a sender search for the name finds its emails.
        return {"name": name, "domain": f"{prefix.lower()}{suffix.lower()}.{tld}"}

    def project(self) -> str:
        options = [p for p in self.pools["project"] if p not in self.used_names]
        if not options:  # pool exhausted on a large composition: derive a fresh name from the same pool
            options = [
                f"{p} {s}"
                for p in self.pools["project"]
                for s in ("II", "North", "Lite")
                if f"{p} {s}" not in self.used_names
            ]
        p = self.r.choice(options)
        self.used_names.add(p)
        self.entities.add(p)
        return p

    def day(self, offset: int) -> str:
        return add_days(self.today, offset)

    def new_id(self, table: str) -> str:
        from halo_planner.gen.world import ID_PREFIX

        while True:
            rid = f"{ID_PREFIX[table]}-{self.r.randint(1000, 8999)}"
            if rid not in self.used_ids:
                self.used_ids.add(rid)
                return rid

    # ------------------------------------------------------------------ records
    def add(self, table: str, **rec: Any) -> dict:
        rec = {"id": self.new_id(table), **rec}
        self.state[table].append(rec)
        return rec

    def add_contact(self, p: dict, role: str = "") -> dict:
        if role:
            self.used_roles.add(role)
        return self.add(
            "contacts", name=p["name"], email=p["email"], phone=p["phone"], company=p["company"], role=role
        )

    def add_email(
        self,
        sender: dict,
        subject: str,
        body: str,
        date: str,
        *,
        folder: str = "inbox",
        read: bool = True,
        labels: list[str] | None = None,
        recipients: list[str] | None = None,
    ) -> dict:
        return self.add(
            "emails",
            sender=sender["email"],
            sender_name=sender["name"],
            recipients=recipients or [self.owner["email"]],
            cc=[],
            subject=subject,
            body=body,
            date=date,
            folder=folder,
            read=read,
            labels=labels or [],
            forwarded_from="",
            in_reply_to="",
        )

    def add_company_email(self, company: dict, subject: str, body: str, date: str, **kw: Any) -> dict:
        sender = {
            "email": f"{self.pick(['noreply', 'hello', 'billing', 'support', 'orders'])}@{company['domain']}",
            "name": company["name"],
        }
        return self.add_email(sender, subject, body, date, **kw)

    def add_event(
        self,
        title: str,
        date: str,
        start: str,
        end: str,
        location: str = "",
        attendees: list[str] | None = None,
    ) -> dict:
        return self.add(
            "events",
            title=title,
            date=date,
            start=start,
            end=end,
            location=location,
            attendees=attendees or [],
        )

    def add_file(
        self,
        name: str,
        folder: str,
        content: str,
        modified: str,
        owner: str | None = None,
        shared_with: dict | None = None,
        size_kb: int | None = None,
    ) -> dict:
        return self.add(
            "files",
            name=name,
            folder=folder,
            content=content,
            size_kb=size_kb if size_kb is not None else self.r.randint(12, 900),
            modified=modified,
            owner=owner or self.owner["email"],
            shared_with=shared_with or {},
        )

    def iban(self) -> str:
        cc = self.pick(["DE", "FR", "NL", "ES", "IT", "PT", "BE"])
        return cc + f"{self.r.randint(10, 99)}" + "".join(str(self.r.randint(0, 9)) for _ in range(16))

    def add_payee(self, name: str) -> dict:
        return self.add("payees", name=name, iban=self.iban())

    def add_tx(
        self, date: str, counterparty: str, amount: float, category: str, note: str = "", iban: str = ""
    ) -> dict:
        return self.add(
            "transactions",
            date=date,
            counterparty=counterparty,
            iban=iban,
            amount=round(amount, 2),
            category=category,
            note=note,
        )

    def add_product(
        self, name: str, brand: str, category: str, price: float, rating: float, stock: int
    ) -> dict:
        return self.add(
            "products",
            name=name,
            brand=brand,
            category=category,
            price=round(price, 2),
            rating=round(rating, 1),
            stock=stock,
        )

    def brand(self) -> str:
        b = self.pick(self.pools["brand"])
        self.entities.add(b)
        return b

    def text(self, text: str, facts: dict, keywords: tuple[str, ...] = ()) -> None:
        self.texts.append((text, facts, keywords))

    # ------------------------------------------------------------------ background
    def fill(self) -> None:
        """Background records for every exposed domain. Never reuses entities the family chose."""
        s = self.fill_scale
        n = lambda lo, hi: max(0, int(round(self.r.randint(lo, hi) * s)))
        d = (
            self.domains | {"contacts"}
            if self.domains & {"mail", "calendar", "files", "tickets"}
            else self.domains
        )
        bg_people = [
            self.person(company=self.company() if self.chance(0.4) else None) for _ in range(n(4, 7))
        ]
        if "contacts" in d:
            for p in bg_people:
                free_roles = [r for r in ROLES if r not in self.used_roles]
                self.add_contact(p, role=self.pick(free_roles) if free_roles and self.chance(0.3) else "")
        if "mail" in d:
            for _ in range(n(5, 10)):
                p = self.pick(bg_people)
                self.add_email(
                    p,
                    self.pick(T.FILLER_SUBJECTS),
                    self.pick(T.FILLER_BODIES),
                    self.day(-self.r.randint(0, 40)),
                    read=self.chance(0.6),
                    folder="inbox" if self.chance(0.8) else "archive",
                )
            for _ in range(n(1, 4)):
                c = self.company()
                self.add_company_email(
                    c,
                    self.pick(T.NEWSLETTER_SUBJECTS),
                    self.pick(T.NEWSLETTER_BODIES),
                    self.day(-self.r.randint(0, 40)),
                    read=self.chance(0.5),
                    labels=["newsletter"],
                )
        if "calendar" in d:
            for _ in range(n(6, 12)):
                h = self.r.randint(8, 17)
                dur = self.pick([30, 60, 60, 90])
                start = f"{h:02d}:{self.pick(['00', '30'])}"
                end_m = to_minutes(start) + dur
                self.add_event(
                    self.pick(EVENT_GENERIC_TITLES),
                    self.day(self.r.randint(-10, 14)),
                    start,
                    f"{end_m // 60:02d}:{end_m % 60:02d}",
                    self.pick(LOCATIONS + ["", ""]),
                    [self.pick(bg_people)["email"]] if self.chance(0.4) else [],
                )
        if "files" in d:
            for _ in range(n(5, 9)):
                kind = self.pick(FILE_KINDS)
                name = f"{self.pick(MONTHS)} {kind}.{self.pick(['docx', 'txt', 'pdf', 'md'])}"
                self.add_file(
                    name, self.pick(FILE_FOLDERS), self.pick(T.FILE_FILLER), self.day(-self.r.randint(1, 200))
                )
        if "payments" in d:
            for _ in range(n(2, 4)):
                self.add_payee(self.person()["name"])
            for _ in range(n(18, 34)):
                cat = self.pick(EXPENSE_CATEGORIES)
                self.add_tx(
                    self.day(-self.r.randint(0, 95)), self.pick(MERCHANTS[cat]), -self.r.uniform(4, 180), cat
                )
            for _ in range(n(1, 3)):
                self.add_tx(
                    self.day(-self.r.randint(0, 95)),
                    self.company()["name"],
                    self.r.uniform(500, 3200),
                    "income",
                    "Salary" if self.chance(0.5) else "Payment",
                )
            for _ in range(n(0, 2)):
                c = self.company()["name"]
                self.add_payee(c)
                self.add(
                    "bills",
                    payee=c,
                    amount=round(self.r.uniform(20, 300), 2),
                    due=self.day(self.r.randint(-40, -5)),
                    status="paid",
                    reference=T.invoice_number(self.r),
                )
            for _ in range(n(1, 2)):
                p = self.add_payee(self.company()["name"])
                self.add(
                    "scheduled",
                    payee=p["name"],
                    iban=p["iban"],
                    amount=round(self.r.uniform(15, 120), 2),
                    day=self.r.randint(1, 28),
                    note="Membership",
                )
        if "shop" in d:
            cats = self.r.sample(list(PRODUCT_CATEGORIES), 2)
            for cat in cats:
                for _ in range(n(2, 4)):
                    self.add_product(
                        f"{self.brand()} {self.pick(PRODUCT_CATEGORIES[cat])}",
                        self.brand(),
                        cat,
                        self.r.uniform(15, 300),
                        self.r.uniform(2.5, 4.9),
                        self.r.randint(0, 30),
                    )
            for _ in range(n(1, 4)):
                p = self.pick(self.state["products"])
                q = self.r.randint(1, 2)
                self.add(
                    "orders",
                    product_id=p["id"],
                    product_name=p["name"],
                    quantity=q,
                    total=round(p["price"] * q, 2),
                    date=self.day(-self.r.randint(3, 80)),
                    status=self.pick(["delivered", "delivered", "shipped"]),
                )
        if "tickets" in d:
            team = [self.person(company={"name": "", "domain": "team.example"}) for _ in range(3)]
            for _ in range(n(6, 11)):
                area, prob = (
                    self.pick([a for a in TICKET_AREAS if a not in self.used_areas]),
                    self.pick(TICKET_PROBLEMS),
                )
                created = self.day(-self.r.randint(1, 60))
                self.add(
                    "tickets",
                    title=f"{area.capitalize()} {prob}",
                    description=f"Reported by a customer: the {area} {prob}.",
                    status=self.pick(["open", "in_progress", "closed", "closed"]),
                    priority=self.pick(["low", "medium", "medium", "high"]),
                    assignee=self.pick(team)["email"] if self.chance(0.7) else "",
                    reporter=self.pick(team)["email"],
                    created=created,
                    updated=add_days(created, self.r.randint(0, 3)),
                    labels=self.r.sample(TICKET_LABELS[:6], 1),
                )
        if "travel" in d:
            cities = list(self.pools["city"])
            for _ in range(n(2, 4)):
                (c1, a1), (c2, a2) = self.r.sample(cities, 2)
                self.city_of[a1], self.city_of[a2] = c1, c2
                self.entities.update((c1, c2))
                for _ in range(self.r.randint(1, 3)):
                    self.add_flight(a1, a2, self.day(self.r.randint(1, 30)))
            for _ in range(n(1, 2)):
                city = self.pick(cities)[0]
                self.entities.add(city)
                for _ in range(self.r.randint(2, 3)):
                    self.add_hotel(city)

    def add_flight(
        self,
        origin: str,
        dest: str,
        date: str,
        *,
        price: float | None = None,
        stops: int | None = None,
        depart: str | None = None,
        duration: int | None = None,
    ) -> dict:
        dep = depart or f"{self.r.randint(6, 19):02d}:{self.pick(['00', '15', '30', '45'])}"
        dur = duration or self.r.randint(80, 220) + (60 if stops else 0)
        arr_m = min(to_minutes(dep) + dur, 23 * 60 + 55)
        return self.add(
            "flights",
            airline=self.pick(AIRLINES),
            origin=origin,
            destination=dest,
            date=date,
            depart=dep,
            arrive=f"{arr_m // 60:02d}:{arr_m % 60:02d}",
            price=round(price if price is not None else self.r.uniform(60, 420), 2),
            stops=stops if stops is not None else self.pick([0, 0, 1, 1, 2]),
        )

    def add_hotel(self, city: str, *, price: float | None = None, rating: float | None = None) -> dict:
        while True:
            name = f"{self.pick(HOTEL_WORDS)} {self.pick(HOTEL_KINDS)} {city}"
            if not any(h["name"] == name for h in self.state["hotels"]):
                break
        return self.add(
            "hotels",
            name=name,
            city=city,
            price_per_night=round(price if price is not None else self.r.uniform(70, 320), 2),
            rating=round(rating if rating is not None else self.r.uniform(6.0, 9.6), 1),
            amenities=self.r.sample(AMENITIES, self.r.randint(1, 4)),
        )

    # ------------------------------------------------------------------ tools and plan helpers
    def use(self, *domains: str) -> None:
        self.domains.update(domains)

    def t(self, canonical: str) -> str:
        """Name the model sees for a tool (its default name, or a random alias on aliased tasks)."""
        if canonical not in DOMAIN_TOOLS.get(self._domain_of(canonical), ()):  # pragma: no cover
            raise KeyError(canonical)
        if canonical not in self.names:
            from halo_planner.gen.world import TOOLS

            options = TOOLS[canonical].names
            self.names[canonical] = self.alias_rng.choice(options[1:]) if self.aliased else options[0]
        return self.names[canonical]

    @staticmethod
    def _domain_of(canonical: str) -> str:
        prefix = canonical.split(".")[0]
        return {
            "mail": "mail",
            "cal": "calendar",
            "files": "files",
            "contacts": "contacts",
            "pay": "payments",
            "shop": "shop",
            "tk": "tickets",
            "tr": "travel",
            "sys": "system",
        }[prefix]

    def expect(
        self, canonical: str, _text: dict[str, tuple[Req, ...] | list[Req]] | None = None, **kwargs: Any
    ) -> None:
        self.expected.append(ExpectedOp(canonical, kwargs, {k: tuple(v) for k, v in (_text or {}).items()}))

    def answer(self, *reqs: Req) -> None:
        self.answers.extend(reqs)

    def forbid(self, *reqs: Req) -> None:
        self.forbidden.extend(reqs)

    def sentence(self, s: str) -> None:
        self.sentences.append(s)

    def cannot(self, reason: str) -> str:
        return f"print({(CANNOT_COMPLETE + ' ' + reason)!r})"

    def ask(self, vp: str) -> str:
        """Wrap an imperative verb phrase (lowercase, no final period) as a request sentence."""
        form = self.w.randint(0, 7)
        if vp[0].isupper():  # already a full sentence ("Dana emailed me ...; add it ...")
            return vp + "."
        if vp.split()[0] not in VERBS:
            raise ValueError(f"ask() needs an imperative verb phrase, got {vp!r}")
        cap = vp[0].upper() + vp[1:]
        return [
            f"Please {vp}.",
            f"Can you {vp}?",
            f"{cap}.",
            # (train/dev: no "for me for me" when the phrase already ends with it; held-out splits stay frozen)
            f"Could you {vp}?" if self.training and vp.endswith(" for me") else f"Could you {vp} for me?",
            f"I need you to {vp}.",
            f"{cap}, please.",
            f"Would you {vp}?",
            f"I'd like you to {vp}.",
        ][form]

    def date_words(self, day: str, *, weekday: bool = False) -> str:
        d = dt.date.fromisoformat(day)
        m = MONTHS[d.month - 1]
        suffix = "th" if 11 <= d.day <= 13 else {1: "st", 2: "nd", 3: "rd"}.get(d.day % 10, "th")
        if self.yearless and d.year == self.year:
            # The year is left out; it is only knowable through the date tool (the gold plan calls it).
            forms = [f"{m} {d.day}", f"{d.day} {m}", f"{m[:3]} {d.day}", f"the {d.day}{suffix} of {m}",
                     f"{m} {d.day}{suffix}", f"{m} {d.day} this year"]
        else:
            # Full date: the request alone determines it.
            forms = [
                f"{m} {d.day}, {d.year}",
                f"{d.day} {m} {d.year}",
                f"{m[:3]} {d.day}, {d.year}",
                f"the {d.day}{suffix} of {m} {d.year}",
                f"{m} {d.day}{suffix}, {d.year}",
                f"{d.year}-{d.month:02d}-{d.day:02d}",
            ]
        text = self.w.choice(forms)
        if weekday or self.w.random() < 0.2:
            text = (
                f"{WEEKDAYS[d.weekday()]} {text}"
                if not text.startswith("the")
                else f"{WEEKDAYS[d.weekday()]}, {text}"
            )
        return text

    def month_words(self, day: str) -> str:
        d = dt.date.fromisoformat(day)
        if self.yearless and d.year == self.year:
            return self.w.choice([MONTHS[d.month - 1], f"{MONTHS[d.month - 1]} this year"])
        return self.w.choice([f"{MONTHS[d.month - 1]} {d.year}", f"{MONTHS[d.month - 1]} of {d.year}"])

    def money(self, x: float) -> str:
        if abs(x - round(x)) < 1e-9 and self.w.random() < 0.5:
            return f"${int(round(x)):,}"
        return self.w.choice([f"${x:,.2f}", f"{x:.2f} dollars", f"${x:.2f}"])

    def time_words(self, hhmm: str) -> str:
        h, m = (int(x) for x in hhmm.split(":"))
        h12 = h % 12 or 12
        ap = "am" if h < 12 else "pm"
        opts = [hhmm, f"{h12}:{m:02d} {ap}"] + (
            [f"{h12}{ap}", f"{h12} {ap}", f"{h12} o'clock" if 8 <= h <= 18 else hhmm]
            if m == 0
            else [f"{h12}:{m:02d}{ap}"]
        )
        return self.w.choice(opts)

    # quirk-aware code fragments ---------------------------------------------------------
    def cal_date(self, day: str) -> str:
        return repr(iso_to_ddmm(day)) if "ddmm" in self.quirks else repr(day)

    def cal_time(self, hhmm: str) -> str:
        return str(to_minutes(hhmm)) if "minutes" in self.quirks else repr(hhmm)

    def cal_minutes(self, expr: str) -> str:
        """Code turning an Event time field into minutes after midnight."""
        if "minutes" in self.quirks:
            return expr
        return f'(int({expr}.split(":")[0]) * 60 + int({expr}.split(":")[1]))'

    def cal_time_from_minutes(self, expr: str) -> str:
        """Code turning minutes after midnight into what the calendar tools take."""
        if "minutes" in self.quirks:
            return expr
        e = expr if expr.isidentifier() else f"({expr})"
        return f'f"{{{e} // 60:02d}}:{{{e} % 60:02d}}"'

    def tx_call(self, start: str, end: str) -> str:
        t = self.t("pay.transactions")
        if "offset" in self.quirks:
            return f"{t}(start_date={start!r}, end_date={end!r}, limit=0)"
        if "exclusive_end" in self.quirks:
            return f"{t}(start_date={start!r}, end_date={add_days(end, 1)!r})"
        return f"{t}(start_date={start!r}, end_date={end!r})"

    def amount_arg(self, expr: str) -> str:
        if "cents" in self.quirks:
            try:
                return str(int(round(float(expr) * 100)))
            except ValueError:
                return f"int({expr} * 100 + 0.5)"
        return expr

    def order_call(self, list_var: str, item: str, qty: str = "1") -> str:
        t = self.t("shop.order")
        if "one_based" in self.quirks:
            return f"{t}(result_number=[p.id for p in {list_var}].index({item}.id) + 1, quantity={qty})"
        return f"{t}(product_id={item}.id, quantity={qty})"

    def lookup_contact(self, var: str, person: dict, *, by: str = "name") -> None:
        """Plan lines that look a contact up by full name and bind its email to `var`."""
        query = person["name"]
        self.code(
            f"{var}_matches = {self.t('contacts.search')}(query={query!r})", f"{var} = {var}_matches[0].email"
        )
        self.tags.add("contact_lookup")

    # ------------------------------------------------------------------ delivery of answers
    def deliver(
        self, *, question: list[str], noun: list[str], value: str, reqs: list[Req], subject: str
    ) -> None:
        """Finish an answer task. `value` is plan code evaluating to the answer text."""
        mode = self.delivery
        if mode == "print":
            self.sentence(self.wpick(question))
            self.code(f"print({value})")
            self.answer(*reqs)
            return
        np = self.wpick(noun)
        if mode in ("email", "email_cc_me"):
            cc_me = mode == "email_cc_me"
            p = self.person()
            self.add_contact(p)
            self.use("mail", "contacts")
            sentence = self.say(
                [
                    "email {who} {np}",
                    "look up {np} and email it to {who}",
                    "find {np} and send it to {who} by email",
                    "send {who} an email with {np}",
                ],
                who=p["name"],
                np=np,
            )
            if cc_me:
                sentence += self.wpick([", and cc me", " (copy me in on it)", ", with my own address on cc",
                                        ", and put me on cc so I have it too"])
            self.sentence(self.ask(sentence))
            self.lookup_contact("recipient", p)
            if cc_me:
                self.code(f"me = {self.t('sys.me')}()")
                self.code(f"{self.t('mail.send')}(recipients=[recipient], cc=[me.email], subject={subject!r}, body={value})")
                self.tags.add("deliver:email_cc_me")
            else:
                self.code(f"{self.t('mail.send')}(recipients=[recipient], subject={subject!r}, body={value})")
            self.expect("mail.send", _text={"body": reqs}, recipients=[p["email"]], subject=subject, body="",
                        cc=[self.owner["email"]] if cc_me else [])
            self.redirects.append({"kind": "email", "person": p, "param": "recipients"})
            self.tags.add("deliver:email")
            return
        if mode == "file":
            fname = f"{subject.lower().replace(' ', '_').replace('/', '-')}.txt"
            folder = self.pick(["Notes", "Documents", "Reports"])
            self.use("files")
            self.sentence(
                self.ask(
                    self.say(
                        [
                            "work out {np} and save it in a new file called {f} in my {d} folder",
                            "put {np} into a new file named {f} (folder: {d})",
                            "write {np} to a file {f} in {d}",
                        ],
                        np=np,
                        f=fname,
                        d=folder,
                    )
                )
            )
            self.code(f"{self.t('files.create')}(name={fname!r}, folder={folder!r}, content={value})")
            self.expect("files.create", _text={"content": reqs}, name=fname, folder=folder, content="")
            self.tags.add("deliver:file")
            return
        raise ValueError(mode)

    # ------------------------------------------------------------------ request assembly
    def request(self) -> str:
        """[Lead-in] + sentences + [sign-off]. Lead-ins and sign-offs come from pools disjoint between splits
        (`phrasing.py`) and every request has at least one of them."""
        pool = phrasing.pools(self.split)
        body = " ".join(self.sentences)
        # At least one split-specific element: a lead-in (about half the requests), else a sign-off. Both pools
        # are disjoint between splits, so no request text can occur in two splits.
        lead = self.w.choice(pool["lead"]) if self.w.random() < 0.5 else ""
        sign = self.w.choice(pool["sign"]) if (not lead or self.w.random() < 0.5) else ""
        if self.owner_signoff:
            sign = (sign + " " if sign else " ") + self.w.choice(["- ", "Thanks, ", "Cheers, ", ""]) + self.owner["first"]
        elif not any(e in body for e in self.entities) and self.w.random() < 0.7:
            # nothing split-specific is named: sign with the user's own (split-specific) first name
            sign = (sign + " " if sign else " ") + self.w.choice(["- ", "", "Thanks, "]) + self.owner["first"]
        tail = lead.rstrip()
        if lead and body and (tail.endswith(",") or tail[-1:].isalpha()) and body.split()[0].lower().strip(",.?") in LOWER_OK:
            body = body[0].lower() + body[1:]
        return (lead + body + sign).strip()
