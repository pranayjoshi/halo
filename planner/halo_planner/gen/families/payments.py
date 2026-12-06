"""Payments families. Transaction ranges go through `b.tx_call` and amounts through
`b.amount_arg`, so they run under the offset, exclusive-end and cents counterfactuals."""

from __future__ import annotations

import datetime as dt

from halo_planner.gen.builder import Builder, add_days
from halo_planner.gen.checks import Num, Text
from halo_planner.gen.families import family
from halo_planner.gen.vocab import EXPENSE_CATEGORIES, MERCHANTS

TX_QUIRKS = ("offset", "exclusive_end")


def _last_month(b: Builder) -> tuple[str, str]:
    t = dt.date.fromisoformat(b.today)
    first_this = t.replace(day=1)
    last_prev = first_this - dt.timedelta(days=1)
    return last_prev.replace(day=1).isoformat(), last_prev.isoformat()


@family(
    domains=("payments",),
    reads=("transactions",),
    tags=("filter", "aggregate"),
    answer=True,
    quirks=TX_QUIRKS,
    weight=1.2,
)
def pay_category_spend(b: Builder):
    """Money spent in one category during last month."""
    b.use("payments")
    start, end = _last_month(b)
    cat = b.pick(EXPENSE_CATEGORIES)
    # "This month so far": the range starts on the first of the current month and ends today, both only
    # known through the date tool.
    relative = b.r.random() < 0.5 and b.relative_ok and not b.quirks
    if relative:
        m0 = b.today[:8] + "01"
        span = (dt.date.fromisoformat(b.today) - dt.date.fromisoformat(m0)).days
        for _ in range(2):
            b.add_tx(add_days(m0, b.r.randint(0, span)), b.pick(MERCHANTS[cat]), -b.r.uniform(5, 150), cat)
    for _ in range(b.r.randint(2, 4)):
        b.add_tx(add_days(start, b.r.randint(0, 26)), b.pick(MERCHANTS[cat]), -b.r.uniform(5, 150), cat)
    b.add_tx(end, b.pick(MERCHANTS[cat]), -b.r.uniform(5, 150), cat)  # on the last day: exclusive-end trap
    b.add_tx(add_days(end, 1), b.pick(MERCHANTS[cat]), -b.r.uniform(5, 150), cat)
    b.add_tx(add_days(start, -1), b.pick(MERCHANTS[cat]), -b.r.uniform(5, 150), cat)
    yield
    if relative:
        start, end = b.today[:8] + "01", b.today
    in_range = [t for t in b.state["transactions"] if start <= t["date"] <= end]
    total = round(sum(-t["amount"] for t in in_range if t["category"] == cat and t["amount"] < 0), 2)
    no_last = round(
        sum(-t["amount"] for t in in_range if t["category"] == cat and t["amount"] < 0 and t["date"] != end),
        2,
    )
    c = b.code
    if relative:
        first = f"todays_date = {b.t('sys.today')}()"  # tool names are drawn in plan order (aliases)
        lines = ('parts = todays_date.split("-")',
                 f"transactions = {b.t('pay.transactions')}(start_date=parts[0] + \"-\" + parts[1] + \"-01\", "
                 f"end_date=todays_date)")
        c(first, *lines,
          f"total = sum([-t.amount for t in transactions if t.category == {cat!r} and t.amount < 0])")
        b.dt_subs.append((lines, ("today = date.fromisoformat(todays_date)",
                                  f"transactions = {b.t('pay.transactions')}(start_date=today.replace(day=1), "
                                  f"end_date=today)")))
        b.tags.add("dates:relative")
        b.deliver(
            question=[f"How much have I spent on {cat} so far this month?",
                      f"What's my {cat} spending this month, up to today?",
                      f"Add up my {cat} payments from the start of this month until today."],
            noun=[f"how much I've spent on {cat} so far this month"],
            value=f'f"So far this month you spent ${{total:.2f}} on {cat}."', reqs=[Num(total)],
            subject=f"{cat} spending")
        return
    c(
        f"transactions = {b.tx_call(start, end)}",
        f"total = sum([-t.amount for t in transactions if t.category == {cat!r} and t.amount < 0])",
    )
    month = b.month_words(start)
    b.deliver(
        question=[
            f"How much did I spend on {cat} in {month}?",
            f"What was my total {cat} spending in {month}?",
            f"Add up what I spent on {cat} last month ({month}).",
        ],
        noun=[f"how much I spent on {cat} in {month}", f"my total {cat} spending for {month}"],
        value=f'f"You spent ${{total:.2f}} on {cat} in {month}."',
        reqs=[Num(total)],
        subject=f"{cat} spending",
    )
    if no_last != total:
        b.forbid(Num(no_last))


@family(
    domains=("payments",), reads=("transactions",), tags=("filter", "argmax"), answer=True, quirks=TX_QUIRKS
)
def pay_largest_expense(b: Builder):
    """The single largest outgoing transaction last month: amount and counterparty."""
    b.use("payments")
    start, end = _last_month(b)
    cat = b.pick(EXPENSE_CATEGORIES)
    big = b.add_tx(end, b.pick(MERCHANTS[cat]), -b.r.uniform(400, 700), cat)  # last day: exclusive-end trap
    b.add_tx(add_days(end, b.r.randint(1, 3)), "Furniture Outlet", -b.r.uniform(800, 1200), "shopping")
    yield
    out = [t for t in b.state["transactions"] if start <= t["date"] <= end and t["amount"] < 0]
    top = min(out, key=lambda t: t["amount"])
    second = sorted(out, key=lambda t: t["amount"])[1] if len(out) > 1 else None
    if top is not big:
        b.kind_override = "skip"
    c = b.code
    c(
        f"transactions = {b.tx_call(start, end)}",
        "spending = [t for t in transactions if t.amount < 0]",
        "biggest = spending[0]",
    )
    with c.block("for t in spending:"), c.block("if t.amount < biggest.amount:"):
        c("biggest = t")
    month = b.month_words(start)
    b.deliver(
        question=[
            f"What was my biggest single expense in {month}, and who was it paid to?",
            f"Which payment out of my account was the largest in {month}? Tell me the amount and the payee.",
        ],
        noun=[f"my largest expense in {month} (amount and who it went to)"],
        value='f"Your biggest expense was ${-biggest.amount:.2f} to {biggest.counterparty}."',
        reqs=[Num(-top["amount"]), Text(top["counterparty"])],
        subject="Largest expense",
    )
    if second and second["counterparty"] != top["counterparty"]:
        b.forbid(Num(-second["amount"]))


@family(
    domains=("payments",),
    reads=("bills", "payees"),
    writes=("transactions", "bills"),
    tags=("lookup", "branch"),
    insufficient=True,
    quirks=("cents",),
    weight=1.2,
)
def pay_bill(b: Builder):
    """Pay the unpaid bill from one payee with the saved IBAN and the bill's reference."""
    b.use("payments")
    comp = b.company()["name"]
    amount = round(b.r.uniform(25, 480), 2)
    b.add_payee(comp)
    bill = b.add(
        "bills",
        payee=comp,
        amount=amount,
        due=b.day(b.r.randint(2, 20)),
        status="unpaid",
        reference=f"INV-{b.r.randint(10000, 99999)}",
    )
    b.add(
        "bills",
        payee=comp,
        amount=round(b.r.uniform(25, 480), 2),
        due=b.day(-b.r.randint(25, 40)),
        status="paid",
        reference=f"INV-{b.r.randint(10000, 99999)}",
    )
    other = b.company()["name"]
    b.add_payee(other)
    b.add(
        "bills",
        payee=other,
        amount=round(b.r.uniform(25, 480), 2),
        due=b.day(b.r.randint(2, 20)),
        status="unpaid",
        reference=f"INV-{b.r.randint(10000, 99999)}",
    )
    if b.insufficient:
        b.state["balance"] = round(amount * b.r.uniform(0.2, 0.9), 2)
    yield
    b.summary = f"pay the {comp} bill"  # names the task if its write tool is missing
    payee = next(p for p in b.state["payees"] if p["name"] == comp)
    c = b.code
    c(
        f'bills = [x for x in {b.t("pay.bills")}(status="unpaid") if x.payee == {comp!r}]',
        f"payees = [p for p in {b.t('pay.payees')}() if p.name == {comp!r}]",
        f"balance = {b.t('pay.balance')}()",
    )
    with c.block("if len(bills) == 0 or len(payees) == 0:"):
        c(b.cannot(f"no unpaid bill or saved payee for {comp}"))
    with c.block("elif balance < bills[0].amount:"):
        c(b.cannot("the balance is too low to pay the bill"))
    with c.block("else:"):
        c(
            f"{b.t('pay.send')}(iban=payees[0].iban, amount={b.amount_arg('bills[0].amount')}, "
            f"reference=bills[0].reference)"
        )
    if not b.insufficient:
        b.expect("pay.send", iban=payee["iban"], amount=amount, reference=bill["reference"])
    b.sentence(
        b.ask(
            b.say(
                [
                    "pay my {c} bill",
                    "settle the open {c} bill",
                    "pay what I owe {c} (the unpaid bill)",
                    "take care of the outstanding bill from {c}",
                ],
                c=comp,
            )
        )
        + b.wpick(["", "", " Use the saved payee and quote the bill's reference."])
    )


@family(
    domains=("payments",),
    reads=("payees",),
    writes=("transactions",),
    tags=("lookup",),
    insufficient=True,
    quirks=("cents",),
)
def pay_send_to_person(b: Builder):
    """Send an amount to a saved payee named in the request."""
    b.use("payments")
    p = b.person()
    namesake = b.person()
    while namesake["last"] == p["last"]:
        namesake = b.person()
    namesake["name"] = f"{p['first']} {namesake['last']}"
    if not b.insufficient:
        b.add_payee(p["name"])
    b.add_payee(namesake["name"])
    amount = round(b.r.choice([b.r.randint(10, 300), b.r.uniform(5, 300)]), 2)
    reason = b.pick(["concert tickets", "dinner", "the birthday gift", "rent share", "the taxi", "groceries"])
    yield
    b.summary = f"send money to {p['name']}"  # names the task if its write tool is missing
    c = b.code
    c(f"payees = [x for x in {b.t('pay.payees')}() if x.name == {p['name']!r}]")
    with c.block("if len(payees) == 0:"):
        c(b.cannot(f"{p['name']} is not a saved payee"))
    with c.block("else:"):
        c(
            f"{b.t('pay.send')}(iban=payees[0].iban, amount={b.amount_arg(repr(amount))}, reference={'For ' + reason!r})"
        )
    if not b.insufficient:
        payee = next(x for x in b.state["payees"] if x["name"] == p["name"])
        b.expect(
            "pay.send",
            _text={"note": [Text(reason)]},
            iban=payee["iban"],
            amount=amount,
            reference="For " + reason,
        )
    b.sentence(
        b.ask(
            b.say(
                [
                    "send {n} {a} for {r}",
                    "transfer {a} to {n} for {r}",
                    "pay {n} back {a} for {r}",
                ],
                n=p["name"],
                a=b.money(amount),
                r=reason,
            )
        )
        + " "
        + b.wpick([f"Reference: 'For {reason}'.", f"Put 'For {reason}' as the reference."])
    )


@family(
    domains=("payments",), reads=("scheduled",), writes=("scheduled",), tags=("lookup",), insufficient=True
)
def pay_scheduled_change(b: Builder):
    """Change the amount of, or cancel, the standing order to one payee."""
    b.use("payments")
    comp = b.company()["name"]
    p = b.add_payee(comp)
    target = None
    if not b.insufficient:
        target = b.add(
            "scheduled",
            payee=comp,
            iban=p["iban"],
            amount=round(b.r.uniform(300, 1500), 2),
            day=b.r.randint(1, 28),
            note=b.pick(["Rent", "Lease", "Membership", "Loan"]),
        )
    other = b.add_payee(b.company()["name"])
    b.add(
        "scheduled",
        payee=other["name"],
        iban=other["iban"],
        amount=round(b.r.uniform(20, 200), 2),
        day=5,
        note="Subscription",
    )
    cancel = b.chance(0.4)
    new_amount = round(b.r.randint(300, 1600) + b.pick([0, 0, 0.5]), 2)
    yield
    b.summary = f"{'cancel' if cancel else 'change'} the standing order to {comp}"  # names the task if its write tool is missing
    c = b.code
    c(f"orders = [s for s in {b.t('pay.scheduled')}() if s.payee == {comp!r}]")
    with c.block("if len(orders) == 0:"):
        c(b.cannot(f"there is no recurring payment to {comp}"))
    with c.block("else:"):
        if cancel:
            c(f"{b.t('pay.cancel_scheduled')}(payment_id=orders[0].id)")
        else:
            c(f"{b.t('pay.update_scheduled')}(payment_id=orders[0].id, amount={new_amount!r})")
    if target:
        if cancel:
            b.expect("pay.cancel_scheduled", payment_id=target["id"])
        else:
            b.expect("pay.update_scheduled", payment_id=target["id"], amount=new_amount)
    if cancel:
        b.sentence(
            b.ask(
                b.say(
                    [
                        "cancel my standing order to {c}",
                        "stop the recurring payment to {c}",
                        "end the monthly payment that goes to {c}",
                    ],
                    c=comp,
                )
            )
        )
    else:
        b.sentence(
            b.ask(
                b.say(
                    [
                        "change my standing order to {c} to {a} a month",
                        "update the recurring {c} payment so it's {a} from now on",
                        "The monthly amount to {c} should be {a}; please update it",
                    ],
                    c=comp,
                    a=b.money(new_amount),
                )
            )
        )


@family(
    domains=("payments",),
    reads=("payees",),
    writes=("transactions",),
    tags=("arithmetic", "loop", "lookup"),
    insufficient=True,
    quirks=("cents",),
)
def pay_split_cost(b: Builder):
    """Split a cost equally between the user and two or three friends, paying each friend's share."""
    b.use("payments")
    friends = [b.person() for _ in range(b.pick([2, 2, 3]))]
    missing = b.pick(friends) if b.insufficient else None
    for f in friends:
        if f is not missing:
            b.add_payee(f["name"])
    n = len(friends)
    share = round(b.r.uniform(12, 90), 2)
    total = round(share * n, 2)
    thing = b.pick(["the cabin", "the concert tickets", "the group dinner", "the boat trip"])
    yield
    b.summary = f"pay {', '.join(f['name'] for f in friends)} back for {thing}"  # names the task if its write tool is missing
    names = [f["name"] for f in friends]
    c = b.code
    c(f"friends = {names!r}", f"payees = [p for p in {b.t('pay.payees')}() if p.name in friends]")
    with c.block("if len(payees) < len(friends):"):
        c(b.cannot("not every friend is a saved payee"))
    with c.block("else:"):
        c(f"share = {total!r} / {n}")
        with c.block("for p in payees:"):
            c(
                f"{b.t('pay.send')}(iban=p.iban, amount={b.amount_arg('share')}, reference={'Share of ' + thing!r})"
            )
    if not b.insufficient:
        for f in friends:
            payee = next(x for x in b.state["payees"] if x["name"] == f["name"])
            b.expect(
                "pay.send",
                _text={"note": [Text("Share of " + thing)]},  # the request dictates the reference
                iban=payee["iban"],
                amount=round(total / n, 2),
                reference="Share of " + thing,
            )
    who = ", ".join(names[:-1]) + " and " + names[-1]
    b.sentence(
        b.say(
            [
                "I owe {w} {a} in total for {t}. Split it evenly between them and send each one their part, with the reference 'Share of {t}'.",
                "{w} paid for {t} and I owe them {a} altogether, shared equally. Transfer each of them their share (reference 'Share of {t}').",
                "Pay back {w} for {t}: {a} split evenly between the {n} of them. Use 'Share of {t}' as the reference.",
            ],
            t=thing,
            w=who,
            a=b.money(total),
            n=n,
        )
    )


@family(
    domains=("mail", "payments"),
    reads=("transactions",),
    writes=("emails",),
    tags=("branch", "cross_domain"),
    quirks=TX_QUIRKS,
)
def pay_refund_check(b: Builder):
    """Check whether a company refunded the user; if not, email the company's support address."""
    b.use("mail", "payments")
    comp = b.company()
    amount = round(b.r.uniform(20, 250), 2)
    since = b.day(-b.r.randint(10, 25))
    b.add_tx(add_days(since, -b.r.randint(1, 5)), comp["name"], -amount, "shopping")
    refunded = b.chance(0.5)
    if refunded:
        b.add_tx(add_days(since, b.r.randint(1, 8)), comp["name"], amount, "refund", "Refund")
    b.add_tx(add_days(since, 2), b.company()["name"], round(b.r.uniform(20, 250), 2), "refund", "Refund")
    support = f"support@{comp['domain']}"
    yield
    refunds = [
        t
        for t in b.state["transactions"]
        if since <= t["date"] <= b.today and t["amount"] > 0 and comp["name"] in t["counterparty"]
    ]
    c = b.code
    c(
        f"transactions = {b.tx_call(since, b.today)}",
        f"refunds = [t for t in transactions if t.amount > 0 and {comp['name']!r} in t.counterparty]",
    )
    with c.block("if len(refunds) > 0:"):
        c(f'print(f"Yes: {comp["name"]} refunded ${{refunds[0].amount:.2f}} on {{refunds[0].date}}.")')
    with c.block("else:"):
        c(
            f'{b.t("mail.send")}(recipients=[{support!r}], subject="Refund not received", '
            f'body="Hello, I returned my order but have not received the refund of ${amount:.2f} yet. Could you check? "'
            f' + "Thanks, {b.owner["first"]}")'
        )
    if refunds:
        b.answer(Num(refunds[0]["amount"]))
    else:
        b.expect("mail.send", _text={"body": [Num(amount)]}, recipients=[support], subject="", body="")
    b.sentence(
        b.say(
            [
                "Has {c} refunded the {a} since {d}? If yes, tell me the amount and date; if not, email {s} asking about it.",
                "Check my account for a refund from {c} (it should be {a}) since {d}. No refund? Then write to {s} and "
                "chase it. If it arrived, just tell me when and how much.",
            ],
            c=comp["name"],
            a=b.money(amount),
            d=b.date_words(since),
            s=support,
        )
    )
    b.tags.add("refunded" if refunds else "not_refunded")
