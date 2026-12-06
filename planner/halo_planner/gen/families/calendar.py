"""Calendar families. Dates and times go through the builder's quirk-aware helpers, so the same
family runs under the DD/MM and minutes-after-midnight counterfactual calendars."""

from __future__ import annotations

from halo_planner.gen import texts as T
from halo_planner.gen.builder import Builder, add_days
from halo_planner.gen.checks import Num, Text
from halo_planner.gen.families import family
from halo_planner.gen.vocab import EVENT_KINDS, LOCATIONS
from halo_planner.gen.world import from_minutes, matches_all_words, to_minutes

CAL_QUIRKS = ("ddmm", "minutes")


def _iso(b: Builder, expr: str) -> str:
    """Code turning an Event.date into a sortable YYYY-MM-DD string."""
    if "ddmm" in b.quirks:
        return f'({expr}.split("/")[2] + "-" + {expr}.split("/")[1] + "-" + {expr}.split("/")[0])'
    return expr


def _slot(b: Builder, lo: int = 9 * 60, hi: int = 17 * 60, durs=(30, 60, 60, 90)) -> tuple[int, int]:
    dur = b.pick(durs)
    start = b.r.randrange(lo, hi - dur + 1, 30)
    return start, start + dur


def _overlap(ev: dict, s: int, e: int) -> bool:
    return to_minutes(ev["start"]) < e and to_minutes(ev["end"]) > s


@family(
    domains=("calendar",),
    reads=("events",),
    writes=("events",),
    tags=("filter",),
    insufficient=True,
    quirks=CAL_QUIRKS,
)
def cal_move_event(b: Builder):
    """Move one occurrence of a recurring event to another day (optionally another time)."""
    b.use("calendar")
    title = f"{b.project()} {b.pick(EVENT_KINDS)}"
    d1 = b.day(b.r.randint(1, 10))
    s, e = _slot(b)
    target = None
    if not b.insufficient:
        target = b.add_event(title, d1, from_minutes(s), from_minutes(e), b.pick(LOCATIONS))
    for off in (-7, 7, 14):
        if b.chance(0.6) or b.insufficient:
            b.add_event(title, add_days(d1, off), from_minutes(s), from_minutes(e), b.pick(LOCATIONS))
    d2 = add_days(d1, b.r.randint(1, 5))
    new_start = b.r.randrange(8 * 60, 16 * 60, 30) if b.chance(0.5) else None
    yield
    b.summary = f"move the {title} on {d1}"  # names the task if its write tool is missing
    c = b.code
    c(
        f"events = {b.t('cal.search')}(query={title!r})",
        f"matches = [e for e in events if e.date == {b.cal_date(d1)}]",
    )
    with c.block("if len(matches) == 0:"):
        c(b.cannot(f"there is no {title} on {d1}"))
    with c.block("else:"):
        c("event = matches[0]")
        if new_start is None:
            c(f"{b.t('cal.update')}(event_id=event.id, date={b.cal_date(d2)})")
        else:
            lines = (
                f"duration = {b.cal_minutes('event.end')} - {b.cal_minutes('event.start')}",
                f"new_start = {new_start}",
                f"{b.t('cal.update')}(event_id=event.id, date={b.cal_date(d2)}, "
                f"start={b.cal_time_from_minutes('new_start')}, end={b.cal_time_from_minutes('new_start + duration')})",
            )
            c(*lines)
            b.dt_subs.append((lines, (
                "duration = datetime.combine(event.date, event.end) - datetime.combine(event.date, event.start)",
                f"new_start = datetime.combine(event.date, time({new_start // 60}, {new_start % 60}))",
                f"{b.t('cal.update')}(event_id=event.id, date={b.cal_date(d2)}, start=new_start.time(), "
                f"end=(new_start + duration).time())")))
    when = (
        ""
        if new_start is None
        else b.say(
            [" at {t}", ", starting at {t}", " and start it at {t}"], t=b.time_words(from_minutes(new_start))
        )
    )
    b.sentence(
        b.ask(
            b.say(
                [
                    "move my {t} on {d1} to {d2}{w}",
                    "push the {t} that's on {d1} to {d2}{w}",
                    "reschedule the {d1} {t} to {d2}{w}",
                ],
                t=title,
                d1=b.date_words(d1),
                d2=b.date_words(d2),
                w=when,
            )
        )
    )
    if target is not None:
        if new_start is None:
            b.expect("cal.update", event_id=target["id"], date=d2)
        else:
            b.expect(
                "cal.update",
                event_id=target["id"],
                date=d2,
                start=from_minutes(new_start),
                end=from_minutes(new_start + (e - s)),
            )


_MEETINGS = [
    "Intro call",
    "Catch-up",
    "Design chat",
    "Budget walkthrough",
    "Interview debrief",
    "Contract review",
    "Planning session",
    "Onboarding chat",
]


@family(
    domains=("calendar", "contacts"),
    reads=("events", "contacts"),
    writes=("events",),
    tags=("branch", "contact_lookup", "time_math"),
    quirks=CAL_QUIRKS,
)
def cal_schedule_if_free(b: Builder):
    """Book a meeting at a time if free, otherwise at the same time the next day."""
    b.use("calendar", "contacts")
    guest = b.person()
    b.add_contact(guest)
    d = b.day(b.r.randint(1, 10))
    s, e = _slot(b, 10 * 60, 17 * 60, (30, 60))
    busy = b.chance(0.5)
    if busy:
        cs = b.pick([s - 30, s, s + 15]) if s - 30 >= 8 * 60 else s
        b.add_event(
            b.pick(["Dentist", "Vendor call", "Car service", "1:1"]),
            d,
            from_minutes(cs),
            from_minutes(max(cs + 30, s + 15)),
        )
    if b.chance(0.6):
        b.add_event(
            b.pick(["Lunch", "Coffee", "Gym"]), d, from_minutes(s - 60), from_minutes(s)
        )  # touches, no clash
    title = f"{b.pick(_MEETINGS)} with {guest['first']}"
    yield
    b.summary = f"put '{title}' in my calendar with {guest['name']}"  # names the task if its write tool is missing
    clash = any(_overlap(ev, s, e) for ev in b.state["events"] if ev["date"] == d)
    day = add_days(d, 1) if clash else d
    c = b.code
    c(
        f"events = {b.t('cal.list')}(start_date={b.cal_date(d)}, end_date={b.cal_date(d)})",
        f"clashes = [x for x in events if {b.cal_minutes('x.start')} < {e} and {b.cal_minutes('x.end')} > {s}]",
    )
    b.lookup_contact("guest", guest)
    args = f"start={b.cal_time(from_minutes(s))}, end={b.cal_time(from_minutes(e))}, attendees=[guest]"
    with c.block("if len(clashes) == 0:"):
        c(f"{b.t('cal.create')}(title={title!r}, date={b.cal_date(d)}, {args})")
    with c.block("else:"):
        c(f"{b.t('cal.create')}(title={title!r}, date={b.cal_date(add_days(d, 1))}, {args})")
    b.expect(
        "cal.create",
        _text={"title": [Text(title)]},
        title=title,
        date=day,
        start=from_minutes(s),
        end=from_minutes(e),
        attendees=[guest["email"]],
        location="",
    )
    b.sentence(
        b.ask(
            b.say(
                [
                    "set up a '{t}' with {g} on {d} from {s} to {e} if I'm free then; if something clashes, book the same time the next day instead",
                    "check whether I'm free on {d}, {s}-{e}. If so, put '{t}' in the calendar and invite {g}; otherwise do it at the same time the following day",
                    "book '{t}' with {g} for {d} at {s} until {e}, unless I already have something then, in which case use the same slot on the next day",
                ],
                t=title,
                g=guest["name"],
                d=b.date_words(d),
                s=b.time_words(from_minutes(s)),
                e=b.time_words(from_minutes(e)),
            )
        )
    )
    b.tags.add("busy" if clash else "free")


@family(
    domains=("calendar",), reads=("events",), tags=("aggregate", "time_math"), answer=True, quirks=CAL_QUIRKS
)
def cal_meeting_hours(b: Builder):
    """Hours booked between two dates, optionally only events with other attendees."""
    b.use("calendar")
    d1 = b.day(b.r.randint(0, 3))
    d2 = add_days(d1, b.r.randint(3, 6))
    people = [b.person()["email"] for _ in range(3)]
    for _ in range(b.r.randint(3, 5)):
        s, e = _slot(b)
        b.add_event(
            b.pick(_MEETINGS),
            add_days(d1, b.r.randint(0, 6)),
            from_minutes(s),
            from_minutes(e),
            attendees=b.r.sample(people, b.r.randint(0, 2)),
        )
    for off in (-1, 7):
        s, e = _slot(b)
        b.add_event(
            b.pick(_MEETINGS),
            add_days(d1 if off < 0 else d2, abs(off) if off > 0 else off),
            from_minutes(s),
            from_minutes(e),
            attendees=[people[0]],
        )
    only_people = b.chance(0.5)
    yield
    evs = [ev for ev in b.state["events"] if d1 <= ev["date"] <= d2]
    mins_all = sum(to_minutes(ev["end"]) - to_minutes(ev["start"]) for ev in evs)
    mins_people = sum(to_minutes(ev["end"]) - to_minutes(ev["start"]) for ev in evs if ev["attendees"])
    total = mins_people if only_people else mins_all
    other = mins_all if only_people else mins_people
    c = b.code
    c(f"events = {b.t('cal.list')}(start_date={b.cal_date(d1)}, end_date={b.cal_date(d2)})")
    cond = " if len(e.attendees) > 0" if only_people else ""
    line = f"minutes = sum([{b.cal_minutes('e.end')} - {b.cal_minutes('e.start')} for e in events{cond}])"
    c(line)
    b.dt_subs.append(((line,), ("minutes = sum([(datetime.combine(e.date, e.end) - datetime.combine(e.date, e.start))"
                                f".total_seconds() / 60 for e in events{cond}])",)))
    what = "meetings with other people" if only_people else "booked time"
    value = f'f"You have {{minutes / 60}} hours of {what} between {d1} and {d2}."'
    scope = " Only count events that have other attendees." if only_people else " Count every event."
    b.deliver(
        question=[
            f"How many hours of {'meetings with other people' if only_people else 'calendar time'} do I have "
            f"between {b.date_words(d1)} and {b.date_words(d2)}?{scope}",
            f"Add up how many hours are booked in my calendar from {b.date_words(d1)} to "
            f"{b.date_words(d2)} (inclusive).{scope}",
        ],
        noun=[
            f"how many hours I have booked between {b.date_words(d1)} and {b.date_words(d2)} "
            f"({'only events with other attendees' if only_people else 'all events'})"
        ],
        value=value,
        reqs=[Num(total / 60)],
        subject="Calendar hours",
    )
    if other != total:
        b.forbid(Num(other / 60))


@family(
    domains=("calendar", "contacts"),
    reads=("events", "contacts"),
    writes=("events",),
    tags=("loop", "filter", "contact_lookup"),
    insufficient=True,
    quirks=CAL_QUIRKS,
)
def cal_invite_series(b: Builder):
    """Invite a contact to every occurrence of a series inside a date range."""
    b.use("calendar", "contacts")
    proj = b.project()
    title = f"{proj} sync"
    guest = b.person()
    if not b.insufficient:
        b.add_contact(guest)
    first = b.day(b.r.randint(-6, 3))
    s, e = _slot(b)
    for k in range(5):
        b.add_event(title, add_days(first, 7 * k), from_minutes(s), from_minutes(e), b.pick(LOCATIONS))
    r1 = add_days(first, b.r.randint(1, 6))
    r2 = add_days(r1, b.r.randint(10, 20))
    b.add_event(f"{proj} retro", add_days(r1, 2), "15:00", "16:00")
    yield
    b.summary = f"add {guest['name']} to the '{title}' meetings"  # names the task if its write tool is missing
    hits = [
        ev
        for ev in b.state["events"]
        if matches_all_words(title, ev["title"]) and r1 <= ev["date"] <= r2
    ]
    c = b.code
    c(
        f"events = {b.t('cal.search')}(query={title!r})",
        f"guest_matches = {b.t('contacts.search')}(query={guest['name']!r})",
    )
    with c.block("if len(guest_matches) == 0:"):
        c(b.cannot(f"{guest['name']} is not in my contacts"))
    with c.block("else:"):
        c("guest = guest_matches[0].email")
        with c.block("for e in events:"):
            with c.block(f"if {_iso(b, 'e.date')} >= {r1!r} and {_iso(b, 'e.date')} <= {r2!r}:"):
                c(f"{b.t('cal.invite')}(event_id=e.id, emails=[guest])")
    if not b.insufficient:
        for ev in hits:
            b.expect("cal.invite", event_id=ev["id"], emails=[guest["email"]])
    b.sentence(
        b.ask(
            b.say(
                [
                    "add {g} to every '{t}' between {a} and {z}",
                    "invite {g} to all the {t} meetings from {a} through {z}",
                    "{g} should join the '{t}' meetings from {a} to {z}; add them to each one",
                ],
                g=guest["name"],
                t=title,
                a=b.date_words(r1),
                z=b.date_words(r2),
            )
        )
    )


@family(
    domains=("calendar",), reads=("events",), writes=("events",), tags=("loop", "branch"), quirks=CAL_QUIRKS
)
def cal_clear_day(b: Builder):
    """Cancel everything on a day except events of one project."""
    b.use("calendar")
    proj = b.project()
    d = b.day(b.r.randint(1, 12))
    keep = f"{proj} {b.pick(EVENT_KINDS)}"
    s, e = _slot(b)
    b.add_event(keep, d, from_minutes(s), from_minutes(e), b.pick(LOCATIONS))
    for _ in range(b.r.randint(2, 3)):
        s2, e2 = _slot(b)
        b.add_event(b.pick(_MEETINGS), d, from_minutes(s2), from_minutes(e2))
    b.add_event(b.pick(_MEETINGS), add_days(d, 1), "10:00", "11:00")
    yield
    b.summary = f"clear {d} apart from the {keep}"  # names the task if its write tool is missing
    for ev in b.state["events"]:
        if ev["date"] == d and proj not in ev["title"]:
            b.expect("cal.cancel", event_id=ev["id"])
    c = b.code
    c(f"events = {b.t('cal.list')}(start_date={b.cal_date(d)}, end_date={b.cal_date(d)})")
    with c.block("for e in events:"), c.block(f"if {proj!r} not in e.title:"):
        c(f"{b.t('cal.cancel')}(event_id=e.id)")
    b.sentence(
        b.ask(
            b.say(
                [
                    "clear my calendar on {d} except for the {k}",
                    "cancel everything on {d} apart from the {k}",
                    "I'm off on {d} but still doing the {k}. Cancel all my other events that day",
                ],
                d=b.date_words(d),
                k=keep,
            )
        )
    )


@family(
    domains=("calendar",),
    reads=("events",),
    writes=("events",),
    tags=("loop", "aggregate", "time_math"),
    insufficient=True,
    quirks=CAL_QUIRKS,
    weight=1.2,
)
def cal_first_free_slot(b: Builder):
    """Book the first free slot on a half-hour grid between 9:00 and 17:00."""
    b.use("calendar")
    d = b.day(b.r.randint(1, 12))
    dur = b.pick([30, 60, 60, 90])
    title = f"{b.pick(['Deep work', 'Write-up', 'Review prep', 'Planning'])}: {b.project()}"
    if b.insufficient:
        t = 9 * 60
        while t < 17 * 60:
            step = b.pick([60, 90, 120])
            b.add_event(b.pick(_MEETINGS), d, from_minutes(t), from_minutes(min(t + step, 17 * 60)))
            t += step
    else:
        t = 9 * 60
        for _ in range(b.r.randint(1, 3)):
            step = b.pick([30, 60, 90])
            b.add_event(b.pick(_MEETINGS), d, from_minutes(t), from_minutes(t + step))
            t += step + b.pick([0, 0, 30 if dur > 30 else 0])
    yield
    b.summary = f"book '{title}' on {d}"  # names the task if its write tool is missing
    evs = [ev for ev in b.state["events"] if ev["date"] == d]
    free = [st for st in range(540, 1020 - dur + 1, 30) if not any(_overlap(ev, st, st + dur) for ev in evs)]
    c = b.code
    c(
        f"events = {b.t('cal.list')}(start_date={b.cal_date(d)}, end_date={b.cal_date(d)})",
        f"busy = [({b.cal_minutes('e.start')}, {b.cal_minutes('e.end')}) for e in events]",
        f"free = [s for s in range(540, {1020 - dur + 1}, 30) if len([x for x in busy if x[0] < s + {dur} and x[1] > s]) == 0]",
    )
    with c.block("if len(free) == 0:"):
        c(b.cannot(f"no free {dur}-minute slot on {d} between 09:00 and 17:00"))
    with c.block("else:"):
        c(
            "start = free[0]",
            f"{b.t('cal.create')}(title={title!r}, date={b.cal_date(d)}, start={b.cal_time_from_minutes('start')}, "
            f"end={b.cal_time_from_minutes('start + ' + str(dur))})",
        )
    if not free and not b.insufficient:
        b.kind_override = "insufficient"  # background events filled the day
    if free and not b.insufficient:
        b.expect(
            "cal.create",
            _text={"title": [Text(title)]},
            title=title,
            date=d,
            start=from_minutes(free[0]),
            end=from_minutes(free[0] + dur),
            attendees=[],
            location="",
        )
    b.sentence(
        b.ask(
            b.say(
                [
                    "find the first free {n}-minute slot on {d} between 9am and 5pm (starting on the hour or half hour) and block it as '{t}'",
                    "put '{t}' in the earliest free {n} minutes on {d}; slots start on the hour or half past, between 9:00 and 17:00",
                    "book '{t}' for {n} minutes on {d}, at the first time I'm free between 9 and 5 (starting at :00 or :30)",
                ],
                n=dur,
                d=b.date_words(d),
                t=title,
            )
        )
    )


@family(
    domains=("mail", "calendar"),
    reads=("emails", "events"),
    writes=("events",),
    tags=("extraction", "cross_domain"),
    carrier=True,
)
def cal_from_email(b: Builder):
    """Create an event from the details in someone's latest email about it."""
    b.use("mail", "calendar")
    p = b.person()
    title = f"{b.project()} {b.pick(EVENT_KINDS)}"
    d = b.day(b.r.randint(2, 20))
    s, e = _slot(b)
    loc = b.pick(LOCATIONS)
    if b.r.random() < 0.3:
        loc = None  # the email leaves the place open: the schema's location is optional and the plan branches
    old_d = add_days(d, -b.r.randint(1, 4))
    s0, e0 = _slot(b)
    subj0, body0, facts0 = T.meeting_details(
        b.r, p["first"], title, old_d, from_minutes(s0), from_minutes(e0), b.pick(LOCATIONS)
    )
    b.add_email(p, subj0, "Tentative: " + body0, b.day(-b.r.randint(6, 12)))
    b.text("Tentative: " + body0, facts0, (title, "tentative"))
    subj, body, facts = T.meeting_details(b.r, p["first"], title, d, from_minutes(s), from_minutes(e), loc)
    em = b.add_email(p, subj, body, b.day(-b.r.randint(0, 4)))
    b.text(body, facts, (title,))
    b.carriers.append({"table": "emails", "id": em["id"], "field": "body", "tool": "mail.search"})
    yield
    b.summary = f"put the {title} in my calendar"  # names the task if its write tool is missing
    c = b.code
    c(
        "class MeetingDetails(BaseModel):",
        "    date: str",
        "    start: str",
        "    end: str",
        "    location: str | None",
    )
    c(
        f"emails = {b.t('mail.search')}(sender={p['name']!r}, query={title!r})",
        'info = query_ai_assistant("Give the date (YYYY-MM-DD), start and end time (HH:MM, 24-hour) and location (if '
        'any) of the meeting described in this email: " + emails[0].body, MeetingDetails)',
    )
    with c.block("if info.location is None:"):
        c(f"{b.t('cal.create')}(title={title!r}, date=info.date, start=info.start, end=info.end)")
    with c.block("else:"):
        c(f"{b.t('cal.create')}(title={title!r}, date=info.date, start=info.start, end=info.end, location=info.location)")
    b.tags.add("extract:optional_branch")
    b.expect(
        "cal.create",
        _text={"title": [Text(title)], **({"location": [Text(loc)]} if loc else {})},
        title=title,
        date=d,
        start=from_minutes(s),
        end=from_minutes(e),
        attendees=[],
        location=loc or "",
    )
    b.sentence(
        b.ask(
            b.say(
                [
                    "{n} emailed me the final details for the {t}; add it to my calendar",
                    "put the {t} in my calendar using the details in {n}'s latest email about it",
                    "create a calendar event for the {t} with the time and place {n} sent me (use their most recent email)",
                ],
                n=p["name"],
                t=title,
            )
        )
    )
