"""Shop families. Orders go through `b.order_call`, so they run under the 1-based counterfactual."""

from __future__ import annotations

from halo_planner.gen import texts as T
from halo_planner.gen.builder import Builder
from halo_planner.gen.checks import Num, Text
from halo_planner.gen.families import family
from halo_planner.gen.world import matches_all_words
from halo_planner.gen.vocab import PRODUCT_CATEGORIES, PRODUCT_PROBLEMS


_PROBLEM_KEY = {"broke after a week": "broke", "stopped working": "stopped working", "arrived damaged": "damaged",
                "leaks": "leak", "overheats": "overheat", "is very loud": "loud"}


def _product(b: Builder, cat: str, price: float, rating: float, stock: int, brand: str | None = None) -> dict:
    brand = brand or b.brand()
    return b.add_product(f"{brand} {b.pick(PRODUCT_CATEGORIES[cat])}", brand, cat, price, rating, stock)


@family(
    domains=("shop",),
    reads=("products",),
    writes=("orders", "products"),
    tags=("filter", "argmin", "branch"),
    insufficient=True,
    quirks=("one_based",),
    weight=1.3,
)
def shop_buy_best(b: Builder):
    """Order the cheapest in-stock product of a category with a minimum rating."""
    b.use("shop")
    cat = b.pick(list(PRODUCT_CATEGORIES))
    qty = b.pick([1, 1, 2, 3])
    min_rating = b.pick([4.0, 4.0, 4.5, 3.5])
    base = b.r.uniform(20, 200)
    avoid = b.brand()  # the user excludes one brand by name
    if b.chance(0.7):  # cheaper and otherwise qualifying: only the exclusion rules it out
        _product(b, cat, base * 0.6, min_rating + 0.2, qty + 5, brand=avoid)
    if not b.insufficient:
        _product(b, cat, base, min_rating + b.r.choice([0.0, 0.1, 0.3]), b.r.randint(qty, qty + 10))
    _product(b, cat, base * 0.8, min_rating - b.pick([0.1, 0.4, 0.8]), 20)  # cheaper, rated too low
    _product(b, cat, base * 0.7, min_rating + 0.3, b.pick([0, qty - 1]))  # cheaper, not enough stock
    if not b.insufficient:
        _product(b, cat, base * 1.3, min_rating + 0.4, 15)
    yield
    b.summary = f"order {qty} of the cheapest non-{avoid} {cat}"  # names the task if its write tool is missing
    # Training only: the rating floor and the brand exclusion are each sometimes left out of the request, so
    # the model learns to apply exactly the constraints that are stated (the data has a cheaper product that
    # only an unstated constraint would exclude).
    use_rating = use_brand = True
    if b.training and not b.insufficient:
        use_rating, use_brand = b.chance(0.6), b.chance(0.6)
        b.tags.update({"optional_constraints", f"constraints:{1 + use_rating + use_brand}of3"})
    ok = [
        p
        for p in b.state["products"]
        if p["category"] == cat and p["stock"] >= qty and (not use_rating or p["rating"] >= min_rating)
        and (not use_brand or p["brand"] != avoid)
    ]
    if ok and b.insufficient:
        b.kind_override = "skip"
    if not ok and not b.insufficient:
        b.kind_override = "skip"
    c = b.code
    conds = [f"p.stock >= {qty}"]
    if use_rating:
        conds.insert(0, f"p.rating >= {min_rating}")
    if use_brand:
        conds.append(f"not (p.brand == {avoid!r})")
    c(
        f"products = {b.t('shop.search')}(category={cat!r})",
        f"candidates = [p for p in products if {' and '.join(conds)}]",
    )
    with c.block("if len(candidates) == 0:"):
        c(b.cannot(f"no {cat} outside {avoid} rated {min_rating}+ with {qty} in stock"))
    with c.block("else:"):
        c("best = candidates[0]")
        with c.block("for p in candidates:"), c.block("if p.price < best.price:"):
            c("best = p")
        c(b.order_call("products", "best", str(qty)))
    if ok and not b.insufficient:
        best = min(ok, key=lambda p: p["price"])
        b.expect("shop.order", product_id=best["id"], quantity=qty)
    units = "one" if qty == 1 else str(qty)
    if not (use_rating and use_brand):
        parts = (f" rated at least {min_rating} stars" if use_rating else "") + (
            f", but nothing made by {avoid}" if use_brand else "")
        b.sentence(b.ask(b.say([
            "order {u} of the cheapest {c} that has enough stock{x}",
            "buy {u} of the least expensive {c} you can get {u} of right now{x}",
            "find the cheapest in-stock {c} (I need {u}){x} and order it",
        ], u=units, c=cat, x=parts)))
        return
    b.sentence(
        b.ask(
            b.say(
                [
                    "order {u} of the cheapest {c} rated at least {r} stars that has enough stock, but nothing made by {a}",
                    "buy {u} of the least expensive {c} with a rating of {r} or more (it has to be in stock); skip the brand {a}",
                    "find the cheapest {c} with {r}+ stars that you can actually get {u} of, any brand except {a}, and order it",
                    "I've had bad luck with {a}, so avoid that brand: order {u} of the cheapest {c} rated {r} or higher that's in stock",
                ],
                a=avoid,
                u=units,
                c=cat,
                r=min_rating,
            )
        )
    )


@family(domains=("shop",), reads=("orders",), writes=("orders", "products"), tags=("branch", "select_latest"))
def shop_cancel_or_return(b: Builder):
    """Cancel the latest order of a product if still processing, otherwise request a return."""
    b.use("shop")
    cat = b.pick(list(PRODUCT_CATEGORIES))
    p = _product(b, cat, b.r.uniform(20, 200), 4.2, 10)
    status = b.pick(["processing", "delivered"])
    q = b.pick([1, 2])
    order = b.add(
        "orders",
        product_id=p["id"],
        product_name=p["name"],
        quantity=q,
        total=round(p["price"] * q, 2),
        date=b.day(-b.r.randint(0, 6)),
        status=status,
    )
    b.add(
        "orders",
        product_id=p["id"],
        product_name=p["name"],
        quantity=1,
        total=p["price"],
        date=b.day(-b.r.randint(40, 80)),
        status="delivered",
    )
    reason = b.pick(
        ["it's the wrong size", "I found it cheaper elsewhere", "it arrived damaged", "I no longer need it"]
    )
    yield
    b.summary = f"cancel or return the {p['name']} order"  # names the task if its write tool is missing
    mine = [o for o in b.state["orders"] if o["product_id"] == p["id"]]
    if max(mine, key=lambda o: (o["date"], o["id"])) is not order:
        b.kind_override = "skip"  # a background order of the same product is newer
    c = b.code
    c(f"orders = [o for o in {b.t('shop.orders')}() if o.product_id == {p['id']!r}]", "latest = orders[0]")
    with c.block('if latest.status == "processing":'):
        c(f"{b.t('shop.cancel')}(order_id=latest.id)")
    with c.block('elif latest.status == "delivered":'):
        c(f"{b.t('shop.return')}(order_id=latest.id, reason={reason!r})")
    with c.block("else:"):
        c('print(f"The order is {latest.status}; nothing to do yet.")')
    if status == "processing":
        b.expect("shop.cancel", order_id=order["id"])
    else:
        b.expect("shop.return", _text={"return_reason": [Text(reason)]}, order_id=order["id"], reason=reason)
    b.sentence(
        b.ask(
            b.say(
                [
                    "cancel my latest order of the {n} (product {i}) if it hasn't shipped; if it was already delivered, request a return because {r}",
                    "I don't want the {n} ({i}) I ordered most recently. Cancel it if it's still processing, otherwise start a return, reason: {r}",
                ],
                n=p["name"],
                i=p["id"],
                r=reason,
            )
        )
    )
    b.tags.add(f"status:{status}")


@family(domains=("shop",), reads=("orders",), tags=("aggregate", "filter"), answer=True)
def shop_spend_since(b: Builder):
    """Total spent on shop orders since a date, excluding cancelled ones."""
    b.use("shop")
    since = b.day(-b.r.randint(20, 60))
    # "Since the start of the year": the cutoff is January 1 of the current year, known only from the date tool.
    relative = b.r.random() < 0.5 and b.relative_ok
    if relative:
        since = b.today[:4] + "-01-01"
    cat = b.pick(list(PRODUCT_CATEGORIES))
    for status in ["delivered", "cancelled", "shipped", b.pick(["delivered", "cancelled"])]:
        p = _product(b, cat, b.r.uniform(10, 150), 4.0, 5)
        q = b.pick([1, 2])
        b.add(
            "orders",
            product_id=p["id"],
            product_name=p["name"],
            quantity=q,
            total=round(p["price"] * q, 2),
            date=b.day(-b.r.randint(0, 19)),
            status=status,
        )
    p = _product(b, cat, b.r.uniform(10, 150), 4.0, 5)
    b.add(
        "orders",
        product_id=p["id"],
        product_name=p["name"],
        quantity=1,
        total=p["price"],
        date=b.day(-b.r.randint(61, 90)),
        status="delivered",
    )
    yield
    recent = [o for o in b.state["orders"] if o["date"] >= since]
    total = round(sum(o["total"] for o in recent if o["status"] != "cancelled"), 2)
    with_cancelled = round(sum(o["total"] for o in recent), 2)
    c = b.code
    if relative:
        c(f"todays_date = {b.t('sys.today')}()",
          (since_line := 'since = todays_date.split("-")[0] + "-01-01"'),
          f"orders = {b.t('shop.orders')}()",
          'total = sum([o.total for o in orders if o.date >= since and not (o.status == "cancelled")])')
        b.dt_subs.append(((since_line,), ("since = date.fromisoformat(todays_date).replace(month=1, day=1)",)))
        b.tags.add("dates:relative")
        b.deliver(
            question=["How much have I spent in the shop since the start of this year? Leave out cancelled orders.",
                      "What's the total of my shop orders this year so far, not counting cancelled ones?"],
            noun=["how much I've spent on shop orders since January 1 this year (excluding cancelled orders)"],
            value='f"You spent ${total:.2f} this year."', reqs=[Num(total)], subject="Shop spending")
        if with_cancelled != total:
            b.forbid(Num(with_cancelled))
        return
    c(
        f"orders = {b.t('shop.orders')}()",
        f'total = sum([o.total for o in orders if o.date >= {since!r} and not (o.status == "cancelled")])',
    )
    b.deliver(
        question=[
            f"How much have I spent in the shop since {b.date_words(since)}? Leave out cancelled orders.",
            f"What's the total of my shop orders from {b.date_words(since)} on, not counting cancelled ones?",
        ],
        noun=[f"how much I've spent on shop orders since {b.date_words(since)} (excluding cancelled orders)"],
        value='f"You spent ${total:.2f}."',
        reqs=[Num(total)],
        subject="Shop spending",
    )
    if with_cancelled != total:
        b.forbid(Num(with_cancelled))


@family(
    domains=("shop",),
    reads=("orders", "products"),
    writes=("orders", "products"),
    tags=("select_latest", "lookup", "branch"),
    insufficient=True,
    quirks=("one_based",),
)
def shop_reorder(b: Builder):
    """Reorder the product of the latest order in a category, same quantity, if in stock."""
    b.use("shop")
    cat = b.pick(list(PRODUCT_CATEGORIES))
    q = b.pick([1, 2, 3])
    brand = b.brand()
    p = _product(b, cat, b.r.uniform(10, 150), 4.1, 0 if b.insufficient else b.r.randint(q, q + 9), brand=brand)
    b.add(
        "orders",
        product_id=p["id"],
        product_name=p["name"],
        quantity=q,
        total=round(p["price"] * q, 2),
        date=b.day(-b.r.randint(5, 30)),
        status="delivered",
    )
    newer = _product(b, cat, b.r.uniform(10, 150), 4.1, 10)  # a newer order in the category, other brand
    if newer["brand"] != brand:
        b.add("orders", product_id=newer["id"], product_name=newer["name"], quantity=1, total=newer["price"],
              date=b.day(-b.r.randint(1, 4)), status="delivered")
    old = _product(b, cat, b.r.uniform(10, 150), 4.1, 10, brand=brand)  # an older order of the same brand
    b.add(
        "orders",
        product_id=old["id"],
        product_name=old["name"],
        quantity=1,
        total=old["price"],
        date=b.day(-b.r.randint(40, 90)),
        status="delivered",
    )
    yield
    b.summary = f"reorder the {brand} {cat} from my last order"  # names the task if its write tool is missing
    cat_ids = {
        x["id"]
        for x in b.state["products"]
        if x["category"] == cat and matches_all_words(brand, x["name"], x["brand"], x["category"])
    }
    last = max(
        (o for o in b.state["orders"] if o["product_id"] in cat_ids), key=lambda o: (o["date"], o["id"])
    )
    item = next(x for x in b.state["products"] if x["id"] == last["product_id"])
    if (item["stock"] < last["quantity"]) != b.insufficient:
        b.kind_override = "skip"
    if any(x["brand"] != brand for x in b.state["products"] if x["id"] in cat_ids):
        b.kind_override = "skip"  # the brand name is a substring of another brand ("Uno" in "Juno")
    c = b.code
    c(
        f"products = {b.t('shop.search')}(query={brand!r}, category={cat!r})",
        "ids = [p.id for p in products]",
        f"mine = [o for o in {b.t('shop.orders')}() if o.product_id in ids]",
        "last = mine[0]",
        "item = [p for p in products if p.id == last.product_id][0]",
    )
    with c.block("if item.stock < last.quantity:"):
        c(b.cannot("the product from my last order is out of stock"))
    with c.block("else:"):
        c(b.order_call("products", "item", "last.quantity"))
    if not b.insufficient:
        b.expect("shop.order", product_id=item["id"], quantity=last["quantity"])
    b.sentence(
        b.ask(
            b.say(
                [
                    "reorder the {b} {c} I bought most recently, same quantity as last time",
                    "order the same {b} {c} again as in my last order of {b} {c}, and the same number of them",
                    "I need more of the {b} {c} from my latest order of them. Buy the same amount again",
                    "buy again whatever {b} {c} I ordered last time, in the same quantity",
                ],
                b=brand,
                c=cat,
            )
        )
    )


@family(
    domains=("shop",),
    reads=("products", "reviews"),
    writes=("orders", "products"),
    tags=("branch", "filter"),
    carrier=True,
)
def shop_check_reviews(b: Builder):
    """Order a product unless any review mentions a given problem."""
    b.use("shop")
    cat = b.pick(list(PRODUCT_CATEGORIES))
    p = _product(b, cat, b.r.uniform(20, 200), 4.0, 10)
    problem = b.pick(PRODUCT_PROBLEMS)
    bad = b.chance(0.5)
    revs = []
    for _ in range(b.r.randint(2, 4)):
        revs.append(
            b.add(
                "reviews",
                product_id=p["id"],
                author=b.person()["first"],
                rating=b.r.randint(4, 5),
                text=b.pick(T.REVIEW_GOOD),
            )
        )
    if bad:
        revs.append(
            b.add(
                "reviews",
                product_id=p["id"],
                author=b.person()["first"],
                rating=b.r.randint(1, 2),
                text=f"Mine {problem}. Disappointed.",
            )
        )
    other = _product(b, cat, b.r.uniform(20, 200), 3.5, 10)
    b.add("reviews", product_id=other["id"], author=b.person()["first"], rating=1, text=f"It {problem}.")
    b.carriers.append({"table": "reviews", "id": revs[0]["id"], "field": "text", "tool": "shop.reviews"})
    yield
    b.summary = f"order the {p['name']}"  # names the task if its write tool is missing
    c = b.code
    c(
        f"reviews = {b.t('shop.reviews')}(product_id={p['id']!r})",
        f"complaints = [r for r in reviews if {problem!r} in r.text.lower()]",
    )
    with c.block("if len(complaints) > 0:"):
        c(f'print("Not ordering: a reviewer says it {problem}.")')
    with c.block("else:"):
        c(f"{b.t('shop.order')}(product_id={p['id']!r}, quantity=1)")
    if bad:
        # the key word of the complaint, not the exact phrase: "very loud" or "loud" both report it
        b.answer(Text(_PROBLEM_KEY[problem]))
    else:
        b.expect("shop.order", product_id=p["id"], quantity=1)
    b.sentence(
        b.ask(
            b.say(
                [
                    "check the reviews of the {n} ({i}): if any review says it {pr}, don't buy it and tell me; otherwise order one",
                    "order one {n} (product {i}) unless a reviewer mentions that it {pr}. If someone does, just let me know",
                ],
                n=p["name"],
                i=p["id"],
                pr=problem,
            )
        )
    )
    b.tags.add("complaint" if bad else "no_complaint")
