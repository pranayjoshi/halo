"""Travel families. The travel domain never appears in training splits."""

from __future__ import annotations

from halo_planner.gen.builder import Builder, add_days
from halo_planner.gen.checks import Num
from halo_planner.gen.families import family
from halo_planner.gen.vocab import AMENITIES, EVENT_KINDS
from halo_planner.gen.world import from_minutes, to_minutes


def _route(b: Builder) -> tuple[tuple[str, str], tuple[str, str]]:
    (c1, a1), (c2, a2) = b.r.sample(list(b.pools["city"]), 2)
    b.city_of[a1], b.city_of[a2] = c1, c2
    b.entities.update((c1, c2))
    return (c1, a1), (c2, a2)


def _place(b: Builder, city: str, code: str) -> str:
    return b.wpick([f"{city} ({code})", f"{city} ({code})", code])


def _argmin_code(b: Builder, src: str, key: str, var: str = "best") -> None:
    c = b.code
    c(f"{var} = {src}[0]")
    with c.block(f"for f in {src}:"), c.block(f"if f.{key} < {var}.{key}:"):
        c(f"{var} = f")


@family(
    domains=("travel",),
    reads=("flights",),
    writes=("bookings",),
    tags=("filter", "argmin"),
    insufficient=True,
    weight=1.2,
)
def tr_cheapest_nonstop(b: Builder):
    """Book the cheapest nonstop flight on a route and date for the user."""
    b.use("travel")
    (c1, a1), (c2, a2) = _route(b)
    d = b.day(b.r.randint(3, 30))
    base = b.r.uniform(90, 300)
    if not b.insufficient:
        b.add_flight(a1, a2, d, price=base, stops=0)
        b.add_flight(a1, a2, d, price=base * 1.3, stops=0)
    b.add_flight(a1, a2, d, price=base * 0.7, stops=1)
    b.add_flight(a1, a2, add_days(d, 1), price=base * 0.6, stops=0)
    b.add_flight(a2, a1, d, price=base * 0.5, stops=0)
    yield
    ok = [
        f
        for f in b.state["flights"]
        if f["origin"] == a1 and f["destination"] == a2 and f["date"] == d and f["stops"] == 0
    ]
    if bool(ok) == b.insufficient:
        b.kind_override = "skip"
    c = b.code
    c(
        f"me = {b.t('sys.me')}()",
        f"flights = {b.t('tr.flights')}(origin={a1!r}, destination={a2!r}, date={d!r})",
        "nonstop = [f for f in flights if f.stops == 0]",
    )
    with c.block("if len(nonstop) == 0:"):
        c(b.cannot(f"no nonstop flight from {a1} to {a2} on {d}"))
    with c.block("else:"):
        _argmin_code(b, "nonstop", "price")
        c(f"{b.t('tr.book_flight')}(flight_id=best.id, traveler=me.name)")
    if ok and not b.insufficient:
        best = min(ok, key=lambda f: f["price"])
        b.expect("tr.book_flight", flight_id=best["id"], traveler=b.owner["name"])
    b.sentence(
        b.ask(
            b.say(
                [
                    "book me the cheapest nonstop flight from {o} to {t} on {d}",
                    "find the least expensive direct flight {o} to {t} on {d} and book it for me",
                    "I need to fly {o} to {t} on {d}, nonstop only; book the cheapest one in my name",
                ],
                o=_place(b, c1, a1),
                t=_place(b, c2, a2),
                d=b.date_words(d),
            )
        )
    )


@family(
    domains=("travel",), reads=("hotels",), writes=("bookings",), tags=("filter", "argmax"), insufficient=True
)
def tr_hotel_best(b: Builder):
    """Book the best-rated hotel under a nightly budget that has an amenity."""
    b.use("travel")
    (city, code), _ = _route(b)
    amen = b.pick(AMENITIES)
    budget = b.pick([120, 150, 180, 200, 250])
    others = [a for a in AMENITIES if a != amen]
    if not b.insufficient:
        h = b.add_hotel(city, price=budget - b.r.randint(5, 40), rating=round(b.r.uniform(8.0, 8.8), 1))
        h["amenities"] = sorted({amen, *b.r.sample(others, 2)})
        h2 = b.add_hotel(city, price=budget - b.r.randint(40, 60), rating=round(b.r.uniform(6.0, 7.5), 1))
        h2["amenities"] = sorted({amen, b.pick(others)})
    h3 = b.add_hotel(city, price=budget + b.r.randint(10, 80), rating=9.4)
    h3["amenities"] = sorted({amen, b.pick(others)})
    h4 = b.add_hotel(city, price=budget - 30, rating=9.1)
    h4["amenities"] = sorted(b.r.sample(others, 2))
    d1 = b.day(b.r.randint(5, 40))
    nights = b.r.randint(1, 4)
    d2 = add_days(d1, nights)
    yield
    ok = [
        h
        for h in b.state["hotels"]
        if h["city"] == city and h["price_per_night"] <= budget and amen in h["amenities"]
    ]
    if bool(ok) == b.insufficient or (
        ok and len([h for h in ok if h["rating"] == max(x["rating"] for x in ok)]) > 1
    ):
        b.kind_override = "skip"
    c = b.code
    c(
        f"me = {b.t('sys.me')}()",
        f"hotels = {b.t('tr.hotels')}(city={city!r})",
        f"ok = [h for h in hotels if h.price_per_night <= {budget} and {amen!r} in h.amenities]",
    )
    with c.block("if len(ok) == 0:"):
        c(b.cannot(f"no hotel in {city} with {amen} for {budget} or less per night"))
    with c.block("else:"):
        c("best = ok[0]")
        with c.block("for h in ok:"), c.block("if h.rating > best.rating:"):
            c("best = h")
        c(f"{b.t('tr.book_hotel')}(hotel_id=best.id, check_in={d1!r}, check_out={d2!r}, guest=me.name)")
    if ok and not b.insufficient:
        best = max(ok, key=lambda h: h["rating"])
        b.expect("tr.book_hotel", hotel_id=best["id"], check_in=d1, check_out=d2, guest=b.owner["name"])
    b.sentence(
        b.ask(
            b.say(
                [
                    "book the best-rated hotel in {c} that has {a} and costs at most ${p} a night, checking in {d1} and out {d2}",
                    "I'm in {c} from {d1} to {d2}. Book the highest-rated hotel with {a} for ${p} per night or less",
                ],
                c=city,
                a=amen,
                p=budget,
                d1=b.date_words(d1),
                d2=b.date_words(d2),
            )
        )
    )


@family(domains=("travel",), reads=("flights", "hotels"), tags=("argmin", "aggregate"), answer=True)
def tr_trip_cost(b: Builder):
    """Cheapest flight plus N nights at a named hotel."""
    b.use("travel")
    (c1, a1), (c2, a2) = _route(b)
    d = b.day(b.r.randint(3, 30))
    for _ in range(b.r.randint(3, 5)):
        b.add_flight(a1, a2, d)
    b.add_flight(a1, a2, add_days(d, 2), price=40.0, stops=0)
    hotel = b.add_hotel(c2)
    b.add_hotel(c2)
    nights = b.r.randint(2, 5)
    yield
    flights = [
        f for f in b.state["flights"] if f["origin"] == a1 and f["destination"] == a2 and f["date"] == d
    ]
    cheapest = min(f["price"] for f in flights)
    total = round(cheapest + nights * hotel["price_per_night"], 2)
    c = b.code
    c(f"flights = {b.t('tr.flights')}(origin={a1!r}, destination={a2!r}, date={d!r})")
    _argmin_code(b, "flights", "price")
    c(
        f"hotel = [h for h in {b.t('tr.hotels')}(city={c2!r}) if h.name == {hotel['name']!r}][0]",
        f"total = best.price + {nights} * hotel.price_per_night",
    )
    b.deliver(
        question=[
            f"How much would the trip cost: the cheapest flight from {_place(b, c1, a1)} to {_place(b, c2, a2)} on "
            f"{b.date_words(d)} plus {nights} nights at the {hotel['name']}?",
            f"Price out the cheapest {a1}-{a2} flight on {b.date_words(d)} and {nights} nights at "
            f"{hotel['name']}. What's the total?",
        ],
        noun=[
            f"the total cost of the cheapest {a1} to {a2} flight on {b.date_words(d)} plus {nights} nights at "
            f"{hotel['name']}"
        ],
        value='f"The total would be ${total:.2f}."',
        reqs=[Num(total)],
        subject="Trip cost",
    )


@family(
    domains=("travel", "calendar"),
    reads=("flights", "events"),
    writes=("bookings",),
    tags=("cross_domain", "time_math", "filter", "argmin"),
    insufficient=True,
    weight=1.2,
)
def tr_flight_before_meeting(b: Builder):
    """Book the cheapest flight that lands at least N hours before a calendar event."""
    b.use("travel", "calendar")
    (c1, a1), (c2, a2) = _route(b)
    d = b.day(b.r.randint(3, 25))
    title = f"{b.project()} {b.pick(EVENT_KINDS)}"
    start = b.r.randrange(12 * 60, 17 * 60, 30)
    b.add_event(title, d, from_minutes(start), from_minutes(start + 60), f"{c2} office")
    hours = b.pick([2, 3])
    deadline = start - hours * 60
    if not b.insufficient:
        b.add_flight(
            a1, a2, d, price=b.r.uniform(150, 250), depart=from_minutes(deadline - 300), duration=120
        )
        b.add_flight(
            a1, a2, d, price=b.r.uniform(260, 400), depart=from_minutes(deadline - 400), duration=150
        )
    b.add_flight(
        a1, a2, d, price=b.r.uniform(60, 140), depart=from_minutes(deadline - 60), duration=90
    )  # too late
    b.add_flight(a1, a2, d, price=b.r.uniform(60, 140), depart=from_minutes(deadline - 20), duration=80)
    yield
    ok = [
        f
        for f in b.state["flights"]
        if f["origin"] == a1
        and f["destination"] == a2
        and f["date"] == d
        and to_minutes(f["arrive"]) <= deadline
    ]
    if bool(ok) == b.insufficient:
        b.kind_override = "skip"
    c = b.code
    c(
        f"me = {b.t('sys.me')}()",
        f"meeting = [e for e in {b.t('cal.search')}(query={title!r}) if e.date == {d!r}][0]",
        f"latest_arrival = {b.cal_minutes('meeting.start')} - {hours * 60}",
        f"flights = {b.t('tr.flights')}(origin={a1!r}, destination={a2!r}, date={d!r})",
        'early = [f for f in flights if int(f.arrive.split(":")[0]) * 60 + int(f.arrive.split(":")[1]) <= latest_arrival]',
    )
    with c.block("if len(early) == 0:"):
        c(b.cannot(f"no flight lands {hours} hours before the meeting"))
    with c.block("else:"):
        _argmin_code(b, "early", "price")
        c(f"{b.t('tr.book_flight')}(flight_id=best.id, traveler=me.name)")
    if ok and not b.insufficient:
        best = min(ok, key=lambda f: f["price"])
        b.expect("tr.book_flight", flight_id=best["id"], traveler=b.owner["name"])
    b.sentence(
        b.ask(
            b.say(
                [
                    "I have the {t} in {c} on {d} (it's in my calendar). Book me the cheapest flight from {o} that lands at least {h} hours before it starts",
                    "book the cheapest {o} to {a} flight on {d} that gets in {h} hours or more before my {t} begins (check my calendar for the start time)",
                ],
                t=title,
                c=c2,
                d=b.date_words(d),
                o=_place(b, c1, a1),
                a=a2,
                h=hours,
            )
        )
    )


@family(domains=("travel",), reads=("bookings",), writes=("bookings",), tags=("filter", "loop"))
def tr_cancel_city(b: Builder):
    """Cancel the confirmed hotel bookings in one city."""
    b.use("travel")
    (city, code), (other, ocode) = _route(b)
    d = b.day(b.r.randint(5, 30))
    trav = b.owner["name"]
    h = b.add_hotel(city)
    b.add(
        "bookings",
        kind="hotel",
        item_id=h["id"],
        name=h["name"],
        city=city,
        start=d,
        end=add_days(d, 2),
        traveler=trav,
        total=round(2 * h["price_per_night"], 2),
        status="confirmed",
    )
    b.add(
        "bookings",
        kind="hotel",
        item_id=h["id"],
        name=h["name"],
        city=city,
        start=add_days(d, -30),
        end=add_days(d, -28),
        traveler=trav,
        total=round(2 * h["price_per_night"], 2),
        status="cancelled",
    )
    f = b.add_flight(ocode, code, d)
    b.add(
        "bookings",
        kind="flight",
        item_id=f["id"],
        name=f"{f['airline']} {f['id']}",
        city=city,
        start=d,
        end=d,
        traveler=trav,
        total=f["price"],
        status="confirmed",
    )
    h2 = b.add_hotel(other)
    b.add(
        "bookings",
        kind="hotel",
        item_id=h2["id"],
        name=h2["name"],
        city=other,
        start=add_days(d, 3),
        end=add_days(d, 5),
        traveler=trav,
        total=round(2 * h2["price_per_night"], 2),
        status="confirmed",
    )
    yield
    for bk in b.state["bookings"]:
        if bk["kind"] == "hotel" and bk["city"] == city and bk["status"] == "confirmed":
            b.expect("tr.cancel", booking_id=bk["id"])
    c = b.code
    c(f"bookings = {b.t('tr.bookings')}()")
    with c.block("for bk in bookings:"):
        with c.block(f'if bk.kind == "hotel" and bk.city == {city!r} and bk.status == "confirmed":'):
            c(f"{b.t('tr.cancel')}(booking_id=bk.id)")
    b.sentence(
        b.ask(
            b.say(
                [
                    "cancel my hotel booking in {c}, but keep the flight",
                    "I'm not staying in {c} after all: cancel the hotel reservation there (leave the flight alone)",
                ],
                c=city,
            )
        )
    )
