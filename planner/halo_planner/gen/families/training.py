"""Train-only families over the training domains, added to cover planning skills the held-out splits need
and training rarely exercised (see `halo_planner.gen.skills` and tests/gen/test_skills.py):

* resolving the user ("me", "my own address", "my name", "files I own") through the profile tool;
* copying record fields directly into another domain's tool (no extractor);
* using a value from one domain's records to query or filter another domain;
* skipping records already in the target state;
* applying only the constraints the request states (each optional, with traps both ways).

They never appear in a test split, and their wording and tools are the training domains' own.
"""

from __future__ import annotations

from halo_planner.gen import texts as T
from halo_planner.gen.builder import Builder, add_days
from halo_planner.gen.checks import Date, Num, Text, Time
from halo_planner.gen.families import family
from halo_planner.gen.vocab import EVENT_KINDS, FILE_FOLDERS, FILE_KINDS, LOCATIONS, PRODUCT_CATEGORIES
from halo_planner.gen.world import from_minutes

TO = dict(train_only=True)


def _me(b: Builder) -> None:
    b.code(f"me = {b.t('sys.me')}()")


@family(domains=("mail",), reads=("emails",), tags=("filter", "aggregate", "profile"), answer=True, **TO)
def mail_count_direct(b: Builder):
    """How many of a person's emails were addressed to the user directly rather than only cc'd."""
    b.use("mail")
    p = b.person()
    others = [b.person()["email"] for _ in range(2)]
    for _ in range(b.r.randint(1, 3)):
        e = b.add_email(p, b.pick(T.FILLER_SUBJECTS), b.pick(T.FILLER_BODIES), b.day(-b.r.randint(0, 20)),
                        recipients=[b.owner["email"]] + ([b.pick(others)] if b.chance(0.3) else []))
    for _ in range(b.r.randint(1, 3)):
        e = b.add_email(p, b.pick(T.FILLER_SUBJECTS), b.pick(T.FILLER_BODIES), b.day(-b.r.randint(0, 20)),
                        recipients=[b.pick(others)])
        e["cc"] = [b.owner["email"]]
    yield
    mine = [e for e in b.state["emails"] if e["sender"] == p["email"] and e["folder"] == "inbox"]
    n = len([e for e in mine if b.owner["email"] in e["recipients"]])
    _me(b)
    b.code(f"emails = {b.t('mail.search')}(sender={p['name']!r})",
           "direct = [e for e in emails if me.email in e.recipients]")
    b.deliver(
        question=[f"How many of {p['name']}'s emails in my inbox were sent to me directly, not just with me on cc?",
                  f"Of the emails from {p['name']} in my inbox, how many list me as a recipient (cc doesn't count)?",
                  f"Count {p['first']} {p['last']}'s emails that were addressed to me personally rather than cc'd."],
        noun=[f"how many of {p['name']}'s emails were addressed to me directly (not cc)"],
        value=f'f"{{len(direct)}} of the emails from {p["first"]} were addressed to you directly."',
        reqs=[Num(n)], subject="Direct emails")
    if len(mine) != n:
        b.forbid(Num(len(mine)))


@family(domains=("files",), reads=("files",), writes=("files",), tags=("loop", "filter", "profile"), **TO)
def files_move_mine(b: Builder):
    """Move the files in a folder that the user owns, leaving files others shared."""
    b.use("files")
    folder = b.pick(["Shared", "Projects", "Documents"])
    dest = b.pick(["Personal", "Archive", "My files"])
    for _ in range(b.r.randint(2, 3)):
        b.add_file(f"{b.pick(FILE_KINDS)} {b.project()}.docx", folder, b.pick(T.FILE_FILLER),
                   b.day(-b.r.randint(1, 60)))
    for _ in range(2):
        other = b.person()
        b.add_file(f"{b.pick(FILE_KINDS)} from {other['first']}.docx", folder, b.pick(T.FILE_FILLER),
                   b.day(-b.r.randint(1, 60)), owner=other["email"], shared_with={b.owner["email"]: "edit"})
    yield
    for f in b.state["files"]:
        if f["folder"] == folder and f["owner"] == b.owner["email"]:
            b.expect("files.move", file_id=f["id"], folder=dest)
    _me(b)
    b.code(f"files = {b.t('files.list')}(folder={folder!r})")
    with b.code.block("for f in files:"), b.code.block("if f.owner == me.email:"):
        b.code(f"{b.t('files.move')}(file_id=f.id, folder={dest!r})")
    b.sentence(b.ask(b.say([
        "move the files in {f} that I own into {d}; leave the ones other people shared with me",
        "tidy {f}: anything there that belongs to me (I'm the owner) goes to {d}",
        "put every file in my {f} folder that I created myself into {d}, not the shared ones",
    ], f=folder, d=dest)))
    b.summary = f"move my own files from {folder} to {dest}"


@family(domains=("mail",), reads=("emails",), writes=("emails",), tags=("profile",), carrier=True, **TO)
def mail_forward_to_self(b: Builder):
    """Forward a person's email about a project to the user's own address."""
    b.use("mail")
    p = b.person()
    proj = b.project()
    target = b.add_email(p, f"{proj} {b.pick(['notes', 'numbers', 'plan'])}",
                         f"Sharing the latest on {proj}; details below. Shout if anything is unclear.",
                         b.day(-b.r.randint(0, 6)))
    b.carriers.append({"table": "emails", "id": target["id"], "field": "body", "tool": "mail.search"})
    b.add_email(p, b.pick(T.FILLER_SUBJECTS), b.pick(T.FILLER_BODIES), b.day(-b.r.randint(7, 20)))
    yield
    b.expect("mail.forward", email_id=target["id"], recipients=[b.owner["email"]])
    _me(b)
    b.code(f"emails = {b.t('mail.search')}(sender={p['name']!r}, query={proj!r})",
           f"{b.t('mail.forward')}(email_id=emails[0].id, recipients=[me.email])")
    b.sentence(b.ask(b.say([
        "forward {p}'s email about {j} to my own address so I can find it later",
        "send a copy of the {j} email from {p} to myself",
        "forward the {j} message {p} sent me to me, at my own email address",
    ], p=p["name"], j=proj)))
    b.summary = f"forward the {proj} email to myself"


@family(domains=("payments",), reads=("payees",), writes=("transactions",), tags=("lookup", "profile"),
        insufficient=True, **TO)
def pay_send_signed(b: Builder):
    """Send money to a saved payee with the user's own full name as the reference."""
    b.use("payments")
    p = b.person()
    if not b.insufficient:
        b.add_payee(p["name"])
    amount = round(b.r.uniform(10, 250), 2)
    yield
    _me(b)
    b.code(f"payees = [x for x in {b.t('pay.payees')}() if x.name == {p['name']!r}]")
    with b.code.block("if len(payees) == 0:"):
        b.code(b.cannot(f"{p['name']} is not a saved payee"))
    with b.code.block("else:"):
        b.code(f"{b.t('pay.send')}(iban=payees[0].iban, amount={b.amount_arg(repr(amount))}, reference=me.name)")
    if not b.insufficient:
        payee = next(x for x in b.state["payees"] if x["name"] == p["name"])
        b.expect("pay.send", _text={"note": [Text(b.owner["name"])]}, iban=payee["iban"], amount=amount,
                 reference=b.owner["name"])
    b.sentence(b.ask(b.say([
        "send {p} {a} and put it under my name: use my full name as the reference",
        "transfer {a} to {p}; the reference should just be my own full name so they know who paid",
        "pay {p} {a} with my name as the payment reference",
    ], p=p["name"], a=b.money(amount))))
    b.summary = f"send {p['name']} money"


@family(domains=("calendar", "contacts"), reads=("contacts",), writes=("events",),
        tags=("contact_lookup", "profile"), insufficient=True, **TO)
def cal_invite_me(b: Builder):
    """Create an event with a contact and the user's own address on the invite."""
    b.use("calendar", "contacts")
    guest = b.person()
    if not b.insufficient:
        b.add_contact(guest)
    d = b.day(b.r.randint(1, 14))
    s = b.r.randrange(9 * 60, 16 * 60, 30)
    e = s + b.pick([30, 60])
    title = f"{b.project()} {b.pick(EVENT_KINDS)}"
    yield
    _me(b)
    b.code(f"guests = {b.t('contacts.search')}(query={guest['name']!r})")
    with b.code.block("if len(guests) == 0:"):
        b.code(b.cannot(f"{guest['name']} is not in my contacts"))
    with b.code.block("else:"):
        b.code(f"{b.t('cal.create')}(title={title!r}, date={b.cal_date(d)}, start={b.cal_time(from_minutes(s))}, "
               f"end={b.cal_time(from_minutes(e))}, attendees=[guests[0].email, me.email])")
    if not b.insufficient:
        b.expect("cal.create", _text={"title": [Text(title)]}, title=title, date=d, start=from_minutes(s),
                 end=from_minutes(e), attendees=[guest["email"], b.owner["email"]], location="")
    b.sentence(b.ask(b.say([
        "set up '{t}' on {d} from {s} to {e} with {g}, and invite me too (my own address)",
        "create the event '{t}' for {d}, {s}-{e}; attendees are {g} and me",
        "book '{t}' on {d} at {s} until {e}, inviting {g} and adding my own email as an attendee",
    ], t=title, d=b.date_words(d), s=b.time_words(from_minutes(s)), e=b.time_words(from_minutes(e)),
        g=guest["name"])))
    b.summary = f"schedule {title}"


@family(domains=("calendar", "files"), reads=("events",), writes=("files",), tags=("cross_domain", "conversion"),
        **TO)
def cal_event_to_file(b: Builder):
    """Copy an event's date, time and location into a new file (record fields across domains)."""
    b.use("calendar", "files")
    title = f"{b.project()} {b.pick(EVENT_KINDS)}"
    d = b.day(b.r.randint(1, 20))
    s = b.r.randrange(9 * 60, 16 * 60, 30)
    loc = b.pick(LOCATIONS)
    b.add_event(title, d, from_minutes(s), from_minutes(s + 60), loc)
    b.add_event(f"{b.project()} {b.pick(EVENT_KINDS)}", add_days(d, 1), "10:00", "11:00", b.pick(LOCATIONS))
    name = f"{title.lower().replace(' ', '_')}.txt"
    folder = b.pick(["Notes", "Documents"])
    yield
    b.code(f"event = {b.t('cal.search')}(query={title!r})[0]",
           f"{b.t('files.create')}(name={name!r}, folder={folder!r}, "
           'content=f"{event.title}: {event.date} at {event.start}, {event.location}")')
    b.expect("files.create", _text={"content": [Date(d), Time(from_minutes(s)), Text(loc)]}, name=name,
             folder=folder, content="")
    b.sentence(b.ask(b.say([
        "save the date, start time and location of the {t} into a new file {n} in {f}",
        "write down when and where the {t} is (date, time, place) in a new file called {n} in my {f} folder",
        "create {n} in {f} with the {t}'s date, start time and location",
        "turn the {t} into a note file {n} in {f} holding its date, start time and location",
        "save the {t} as a file called {n} in {f}: date, start time and place",
    ], t=title, n=name, f=folder)))
    b.summary = f"write the {title} details to a file"


@family(domains=("mail", "calendar"), reads=("emails",), writes=("events",), tags=("cross_domain", "conversion"),
        carrier=True, **TO)
def mail_subject_to_event(b: Builder):
    """Create an event titled with the subject of a person's latest email (field copied, no extractor)."""
    b.use("mail", "calendar")
    p = b.person()
    proj = b.project()
    subj = b.pick([f"{proj} contract questions", f"Next steps on {proj}", f"{proj}: budget sign-off",
                   f"Feedback on the {proj} draft"])
    em = b.add_email(p, subj, f"Hi, a few points about {proj} that need your attention this week.",
                     b.day(-b.r.randint(0, 3)))
    b.carriers.append({"table": "emails", "id": em["id"], "field": "body", "tool": "mail.search"})
    b.add_email(p, b.pick(T.FILLER_SUBJECTS), b.pick(T.FILLER_BODIES), b.day(-b.r.randint(5, 20)))
    d = b.day(b.r.randint(1, 7))
    s = b.r.randrange(9 * 60, 16 * 60, 30)
    yield
    b.code(f"emails = {b.t('mail.search')}(sender={p['name']!r})",
           f"{b.t('cal.create')}(title=emails[0].subject, date={b.cal_date(d)}, start={b.cal_time(from_minutes(s))}, "
           f"end={b.cal_time(from_minutes(s + 30))})")
    b.expect("cal.create", _text={"title": [Text(subj)]}, title=subj, date=d, start=from_minutes(s),
             end=from_minutes(s + 30), attendees=[], location="")
    b.sentence(b.ask(b.say([
        "block {d} from {s} for half an hour to deal with {p}'s latest email, and use that email's subject as the event title",
        "put 30 minutes in my calendar on {d} at {s}, titled with the subject line of the most recent email from {p}",
        "create a 30-minute event on {d} starting {s}; name it after the subject of {p}'s newest email",
        "turn {p}'s latest email into a 30-minute calendar event on {d} at {s}, titled with its subject",
        "make a half-hour event out of {p}'s newest email: {d}, {s}, the email's subject as the title",
    ], d=b.date_words(d), s=b.time_words(from_minutes(s)), p=p["name"])))
    b.summary = "block time for the latest email"


@family(domains=("payments", "files"), reads=("bills",), writes=("files",), tags=("cross_domain", "loop"), **TO)
def pay_bills_to_file(b: Builder):
    """List every unpaid bill's payee and amount in a new file."""
    b.use("payments", "files")
    for _ in range(b.r.randint(2, 3)):
        c = b.company()["name"]
        b.add_payee(c)
        b.add("bills", payee=c, amount=round(b.r.uniform(20, 400), 2), due=b.day(b.r.randint(2, 25)),
              status="unpaid", reference=T.invoice_number(b.r))
    name = b.pick(["unpaid_bills.txt", "bills_to_pay.txt", "open_bills.txt"])
    yield
    unpaid = [x for x in b.state["bills"] if x["status"] == "unpaid"]
    reqs = [r for x in unpaid for r in (Text(x["payee"]), Num(x["amount"]))]
    b.code(f"bills = {b.t('pay.bills')}(status=\"unpaid\")",
           'lines = [f"{x.payee}: ${x.amount:.2f} due {x.due}" for x in bills]',
           f"{b.t('files.create')}(name={name!r}, folder=\"Finance\", content=\"\\n\".join(lines))")
    b.expect("files.create", _text={"content": reqs}, name=name, folder="Finance", content="")
    b.sentence(b.ask(b.say([
        "make a file {n} in Finance that lists every unpaid bill with its payee and amount",
        "write my open bills (payee and amount for each unpaid one) into a new file {n} in the Finance folder",
        "create {n} in Finance: one line per unpaid bill, showing who it's from and how much",
    ], n=name)))
    b.summary = "list my unpaid bills in a file"


@family(domains=("calendar", "mail"), reads=("events",), writes=("emails",), tags=("cross_domain",), **TO)
def mail_event_attendees(b: Builder):
    """Email everyone invited to an event (attendee list copied into the recipients)."""
    b.use("calendar", "mail")
    title = f"{b.project()} {b.pick(EVENT_KINDS)}"
    d = b.day(b.r.randint(1, 14))
    people = [b.person()["email"] for _ in range(b.r.randint(2, 4))]
    b.add_event(title, d, "14:00", "15:00", b.pick(LOCATIONS), attendees=people)
    b.add_event(title, add_days(d, 7), "14:00", "15:00", b.pick(LOCATIONS), attendees=[b.person()["email"]])
    room = b.pick([x for x in LOCATIONS if x != "Video call"])
    yield
    b.code(f"event = [e for e in {b.t('cal.search')}(query={title!r}) if e.date == {b.cal_date(d)}][0]",
           f"{b.t('mail.send')}(recipients=event.attendees, subject={title + ' room change'!r}, "
           f"body={'The ' + title + ' has moved to ' + room + '.'!r})")
    b.expect("mail.send", _text={"body": [Text(room)]}, recipients=people, subject="", body="")
    b.sentence(b.ask(b.say([
        "email everyone invited to the {t} on {d} that it has moved to {r}",
        "let all the attendees of the {d} {t} know by email that the room is now {r}",
        "send the people on the {t} invite for {d} an email saying it's in {r} now",
    ], t=title, d=b.date_words(d), r=room)))
    b.summary = f"email the {title} attendees"


@family(domains=("calendar", "payments"), reads=("events", "transactions"), tags=("cross_domain", "aggregate"),
        answer=True, weight=1.6, **TO)
def pay_spend_on_event_day(b: Builder):
    """Total spent on the day of a calendar event (event date used to query transactions)."""
    b.use("calendar", "payments")
    title = f"{b.project()} {b.pick(['offsite', 'workshop', 'conference', 'team day'])}"
    d = b.day(-b.r.randint(3, 40))
    b.add_event(title, d, "09:00", "17:00", b.pick(LOCATIONS))
    for _ in range(b.r.randint(2, 3)):
        b.add_tx(d, b.pick(["Cafe Lune", "City Transit", "Print Shop", "Noodle Bar"]), -b.r.uniform(4, 60), "dining")
    for off in (-1, 1):
        b.add_tx(add_days(d, off), "Corner Market", -b.r.uniform(4, 60), "groceries")
    yield
    total = round(sum(-t["amount"] for t in b.state["transactions"] if t["date"] == d and t["amount"] < 0), 2)
    b.code(f"event = {b.t('cal.search')}(query={title!r})[0]",
           f"txs = {b.t('pay.transactions')}(start_date=event.date, end_date=event.date)",
           "total = sum([-t.amount for t in txs if t.amount < 0])")
    b.deliver(question=[f"How much did I spend on the day of the {title}?",
                        f"What did I spend in total on the day I had the {title}?"],
              noun=[f"how much I spent on the day of the {title}"],
              value='f"You spent ${total:.2f} that day."', reqs=[Num(total)], subject="Spending that day")


@family(domains=("calendar", "files"), reads=("events", "files"), writes=("files",),
        tags=("cross_domain", "loop"), weight=1.6, **TO)
def files_on_event_day(b: Builder):
    """Move the files modified on the day of an event (event date used to filter files)."""
    b.use("calendar", "files")
    proj = b.project()
    title = f"{proj} {b.pick(EVENT_KINDS)}"
    d = b.day(-b.r.randint(2, 30))
    b.add_event(title, d, "11:00", "12:00", b.pick(LOCATIONS))
    for _ in range(2):
        b.add_file(f"{b.pick(FILE_KINDS)} draft.docx", b.pick(FILE_FOLDERS), b.pick(T.FILE_FILLER), d)
    b.add_file(f"{b.pick(FILE_KINDS)} old.docx", b.pick(FILE_FOLDERS), b.pick(T.FILE_FILLER), add_days(d, -1))
    dest = f"{proj} notes"
    yield
    for f in b.state["files"]:
        if f["modified"] == d:
            b.expect("files.move", file_id=f["id"], folder=dest)
    b.code(f"event = {b.t('cal.search')}(query={title!r})[0]", f"files = {b.t('files.list')}()")
    with b.code.block("for f in files:"), b.code.block("if f.modified == event.date:"):
        b.code(f"{b.t('files.move')}(file_id=f.id, folder={dest!r})")
    b.sentence(b.ask(b.say([
        "move every file I changed on the day of the {t} into a folder called '{d}'",
        "collect the files modified on the same day as the {t} into '{d}'",
        "find the files last edited on the day of my {t} and put them in '{d}'",
    ], t=title, d=dest)))
    b.summary = f"move the files from the day of the {title}"


@family(domains=("shop",), reads=("orders",), writes=("orders", "products"), tags=("loop", "filter", "skip_done"),
        **TO)
def shop_cancel_unshipped(b: Builder):
    """Cancel a brand's orders that are still processing; leave shipped, delivered and cancelled ones."""
    b.use("shop")
    brand = b.brand()
    cat = b.pick(list(PRODUCT_CATEGORIES))
    for status in ["processing", "processing", "shipped", "delivered", "cancelled"]:
        p = b.add_product(f"{brand} {b.pick(PRODUCT_CATEGORIES[cat])}", brand, cat, b.r.uniform(10, 200), 4.2, 9)
        b.add("orders", product_id=p["id"], product_name=p["name"], quantity=1, total=p["price"],
              date=b.day(-b.r.randint(0, 20)), status=status)
    other = b.brand()
    if other != brand:
        p = b.add_product(f"{other} {b.pick(PRODUCT_CATEGORIES[cat])}", other, cat, b.r.uniform(10, 200), 4.2, 9)
        b.add("orders", product_id=p["id"], product_name=p["name"], quantity=1, total=p["price"],
              date=b.day(-1), status="processing")
    yield
    for o in b.state["orders"]:
        if o["product_name"].startswith(brand + " ") and o["status"] == "processing":
            b.expect("shop.cancel", order_id=o["id"])
    b.code(f"orders = {b.t('shop.orders')}()")
    with b.code.block("for o in orders:"):
        with b.code.block(f"if o.product_name.startswith({brand + ' '!r}) and o.status == \"processing\":"):
            b.code(f"{b.t('shop.cancel')}(order_id=o.id)")
    b.sentence(b.ask(b.say([
        "cancel all my {b} orders that haven't shipped yet; leave the rest alone",
        "stop every {b} order that is still processing (the shipped or delivered ones can stay)",
        "I changed my mind about {b}: cancel whichever of those orders are still being processed",
    ], b=brand)))
    b.summary = f"cancel the unshipped {brand} orders"


@family(domains=("shop",), reads=("products",), writes=("orders", "products"),
        tags=("argmax", "filter", "optional_constraints"), **TO)
def shop_best_rated(b: Builder):
    """Order the best-rated product of a category meeting only the stated constraints (each optional)."""
    b.use("shop")
    cat = b.pick(list(PRODUCT_CATEGORIES))
    cap = b.pick([60, 80, 100, 150])
    avoid = b.brand()
    use = {"cap": b.chance(0.5), "brand": b.chance(0.5)}
    # the true answer meets every stated constraint and breaks every unstated one ...
    tb = avoid if not use["brand"] else b.brand()
    tp = cap - b.r.randint(5, 20) if use["cap"] else cap + b.r.randint(5, 40)
    trap = b.add_product(f"{tb} {b.pick(PRODUCT_CATEGORIES[cat])}", tb, cat, tp, 4.9, 5)
    # ... and a decoy rated higher breaks exactly one stated constraint
    stated = [k for k, v in use.items() if v]
    if stated:
        k = b.pick(stated)
        db = avoid if k == "brand" else b.brand()
        dp = cap + b.r.randint(5, 40) if k == "cap" else cap - b.r.randint(5, 20)
        b.add_product(f"{db} {b.pick(PRODUCT_CATEGORIES[cat])}", db, cat, dp, 5.0, 5)
    for _ in range(2):
        b.add_product(f"{b.brand()} {b.pick(PRODUCT_CATEGORIES[cat])}", b.brand(), cat, b.r.uniform(20, cap),
                      b.r.uniform(3.0, 4.5), 5)
    yield
    def ok(p: dict) -> bool:
        return (p["category"] == cat and p["stock"] >= 1 and (not use["cap"] or p["price"] <= cap)
                and (not use["brand"] or p["brand"] != avoid))
    cands = [p for p in b.state["products"] if ok(p)]
    top = max(p["rating"] for p in cands)
    if [p["rating"] for p in cands].count(top) > 1 or max(cands, key=lambda p: p["rating"]) is not trap:
        b.kind_override = "skip"
        return
    conds, words = [], []
    if use["cap"]:
        conds.append(f"p.price <= {cap}")
        words.append(f"costs at most ${cap}")
    if use["brand"]:
        conds.append(f"not (p.brand == {avoid!r})")
        words.append(f"isn't made by {avoid}")
    b.code(f"products = [p for p in {b.t('shop.search')}(category={cat!r}) if p.stock >= 1]")
    if conds:
        b.code(f"products = [p for p in products if {' and '.join(conds)}]")
    b.code("best = products[0]")
    with b.code.block("for p in products:"), b.code.block("if p.rating > best.rating:"):
        b.code("best = p")
    b.code(b.order_call("products", "best"))
    b.expect("shop.order", product_id=trap["id"], quantity=1)
    cond = (" that " + " and ".join(words)) if words else ""
    b.sentence(b.ask(b.say([
        "order one of the best-rated {c}{x} (it has to be in stock)",
        "buy the highest-rated {c} you can get right now{x}",
        "get me the top-rated in-stock {c}{x}",
    ], c=cat, x=cond)))
    b.tags.add(f"constraints:{sum(use.values())}of2")
    b.summary = f"order the best-rated {cat}"


def _td(minutes: int) -> str:
    """A timedelta literal for a whole number of minutes (datetime worlds)."""
    if minutes % 60 == 0:
        return f"timedelta(hours={minutes // 60})"
    return f"timedelta(minutes={minutes})"


def _mins(b: Builder, expr: str) -> str:
    return b.cal_minutes(expr)


@family(domains=("calendar",), reads=("events",), writes=("events",), tags=("time_math",), weight=1.3, **TO)
def cal_prep_slot(b: Builder):
    """Block preparation time that ends a given number of minutes before an event starts."""
    b.use("calendar")
    title = f"{b.project()} {b.pick(EVENT_KINDS)}"
    d = b.day(b.r.randint(1, 20))
    s = b.r.randrange(11 * 60, 17 * 60, 30)
    b.add_event(title, d, from_minutes(s), from_minutes(s + 60), b.pick(LOCATIONS))
    b.add_event(title, add_days(d, 7), from_minutes(s - 60), from_minutes(s), b.pick(LOCATIONS))
    gap, dur = b.pick([0, 15, 30, 60]), b.pick([30, 45, 60, 90])
    prep = f"Prep: {title}"
    yield
    start = s - gap - dur
    first = f"meeting = [e for e in {b.t('cal.search')}(query={title!r}) if e.date == {b.cal_date(d)}][0]"
    lines = (f"prep_end = {_mins(b, 'meeting.start')} - {gap}",
             f"prep_start = prep_end - {dur}",
             f"{b.t('cal.create')}(title={prep!r}, date=meeting.date, start={b.cal_time_from_minutes('prep_start')}, "
             f"end={b.cal_time_from_minutes('prep_end')})")
    b.code(first, *lines)
    at = "datetime.combine(meeting.date, meeting.start)"
    b.dt_subs.append((lines, (f"prep_end = {at} - {_td(gap)}" if gap else f"prep_end = {at}",
                              f"prep_start = prep_end - {_td(dur)}",
                              f"{b.t('cal.create')}(title={prep!r}, date=meeting.date, start=prep_start.time(), "
                              f"end=prep_end.time())")))
    b.expect("cal.create", _text={"title": [Text(title)]}, title=prep, date=d, start=from_minutes(start),
             end=from_minutes(start + dur), attendees=[], location="")
    before = "right before it starts" if gap == 0 else f"ending {gap} minutes before it starts"
    b.sentence(b.ask(b.say([
        "block {n} minutes called '{p}' before my {t} on {d}, {w}",
        "put a {n}-minute '{p}' slot in my calendar on {d}, {w} (the {t})",
        "add {n} minutes of preparation titled '{p}' ahead of the {t} on {d}, {w}",
    ], n=dur, p=prep, t=title, d=b.date_words(d), w=before)))
    b.summary = f"block prep time before the {title}"


@family(domains=("calendar",), reads=("events",), writes=("events",), tags=("time_math",), weight=1.3, **TO)
def cal_followup_block(b: Builder):
    """Block time starting when an event ends, titled after it."""
    b.use("calendar")
    title = f"{b.project()} {b.pick(EVENT_KINDS)}"
    d = b.day(b.r.randint(1, 20))
    s = b.r.randrange(9 * 60, 15 * 60, 30)
    e = s + b.pick([30, 60, 90])
    b.add_event(title, d, from_minutes(s), from_minutes(e), b.pick(LOCATIONS))
    dur = b.pick([15, 30, 45])
    note = f"Notes: {title}"
    yield
    first = f"meeting = [x for x in {b.t('cal.search')}(query={title!r}) if x.date == {b.cal_date(d)}][0]"
    lines = (f"start = {_mins(b, 'meeting.end')}",
             f"{b.t('cal.create')}(title={note!r}, date=meeting.date, start={b.cal_time_from_minutes('start')}, "
             f"end={b.cal_time_from_minutes('start + ' + str(dur))})")
    b.code(first, *lines)
    b.dt_subs.append((lines, ("start = datetime.combine(meeting.date, meeting.end)",
                              f"{b.t('cal.create')}(title={note!r}, date=meeting.date, start=start.time(), "
                              f"end=(start + {_td(dur)}).time())")))
    b.expect("cal.create", _text={"title": [Text(title)]}, title=note, date=d, start=from_minutes(e),
             end=from_minutes(e + dur), attendees=[], location="")
    b.sentence(b.ask(b.say([
        "block {n} minutes right after the {t} on {d} ends, titled '{x}'",
        "As soon as my {t} on {d} finishes, put a {n}-minute '{x}' event in the calendar",
        "add '{x}' for {n} minutes starting when the {t} on {d} ends",
    ], n=dur, t=title, d=b.date_words(d), x=note)))
    b.summary = f"block time after the {title}"


@family(domains=("payments", "calendar"), reads=("bills",), writes=("events",), tags=("cross_domain", "conversion"),
        weight=1.3, **TO)
def pay_due_reminder(b: Builder):
    """Put a reminder in the calendar on the due date of a payee's unpaid bill."""
    b.use("payments", "calendar")
    comp = b.company()["name"]
    b.add_payee(comp)
    due = b.day(b.r.randint(3, 25))
    b.add("bills", payee=comp, amount=round(b.r.uniform(20, 400), 2), due=due, status="unpaid",
          reference=T.invoice_number(b.r))
    b.add("bills", payee=comp, amount=round(b.r.uniform(20, 400), 2), due=b.day(-b.r.randint(20, 40)),
          status="paid", reference=T.invoice_number(b.r))
    t0 = b.pick(["08:30", "09:00", "12:00"])
    title = f"Pay {comp}"
    yield
    b.code(f"bill = [x for x in {b.t('pay.bills')}(status=\"unpaid\") if x.payee == {comp!r}][0]",
           f"{b.t('cal.create')}(title={title!r}, date=bill.due, "
           f"start={b.cal_time(t0)}, end={b.cal_time(from_minutes(int(t0[:2]) * 60 + int(t0[3:]) + 15))})")
    b.expect("cal.create", _text={"title": [Text(comp)]}, title=title, date=due, start=t0,
             end=from_minutes(int(t0[:2]) * 60 + int(t0[3:]) + 15), attendees=[], location="")
    b.sentence(b.ask(b.say([
        "put a 15-minute reminder '{x}' in my calendar at {s} on the day the unpaid {c} bill is due",
        "add '{x}' to my calendar on the due date of my open {c} bill, {s} for 15 minutes",
        "remind me to pay {c}: a 15-minute event at {s} on that bill's due date",
        "turn my unpaid {c} bill into a calendar reminder '{x}' at {s} on its due date, 15 minutes long",
        "convert the open {c} bill into a 15-minute event '{x}' at {s} on the day it is due",
    ], x=title, s=b.time_words(t0), c=comp)))
    b.summary = f"add a reminder for the {comp} bill"


@family(domains=("calendar", "contacts"), reads=("events", "contacts"), writes=("events",),
        tags=("contact_lookup", "loop", "handover"), weight=5.6, **TO)
def cal_handover(b: Builder):
    """Invite a colleague to every event in a range that another colleague attends (both emails looked up)."""
    b.use("calendar", "contacts")
    a, z = b.person(), b.person()
    if a["email"] == z["email"]:
        b.kind_override = "skip"
    b.add_contact(a)
    b.add_contact(z)
    d1 = b.day(b.r.randint(1, 5))
    d2 = add_days(d1, b.r.randint(6, 12))
    for _ in range(b.r.randint(2, 3)):
        s = b.r.randrange(9 * 60, 16 * 60, 30)
        b.add_event(f"{b.project()} {b.pick(EVENT_KINDS)}", add_days(d1, b.r.randint(0, 5)), from_minutes(s),
                    from_minutes(s + 60), b.pick(LOCATIONS), attendees=[a["email"]])
    b.add_event(f"{b.project()} {b.pick(EVENT_KINDS)}", add_days(d2, 3), "10:00", "11:00", attendees=[a["email"]])
    b.add_event(f"{b.project()} {b.pick(EVENT_KINDS)}", add_days(d1, 1), "15:00", "16:00",
                attendees=[b.person()["email"]])
    yield
    for ev in b.state["events"]:
        if d1 <= ev["date"] <= d2 and a["email"] in ev["attendees"]:
            b.expect("cal.invite", event_id=ev["id"], emails=[z["email"]])
    b.lookup_contact("away", a)
    b.lookup_contact("cover", z)
    b.code(f"events = {b.t('cal.list')}(start_date={b.cal_date(d1)}, end_date={b.cal_date(d2)})")
    with b.code.block("for e in events:"), b.code.block("if away in e.attendees:"):
        b.code(f"{b.t('cal.invite')}(event_id=e.id, emails=[cover])")
    b.sentence(b.ask(b.say([
        "{a} is out between {d1} and {d2}; invite {z} to every meeting {a} is attending in that period",
        "add {z} to all events from {d1} to {d2} that {a} is invited to, so they can cover",
        "{a} can't make anything from {d1} to {d2}. Put {z} on each of those invites instead (keep {a} on them too)",
    ], a=a["name"], z=z["name"], d1=b.date_words(d1), d2=b.date_words(d2))))
    b.summary = f"cover {a['name']}'s meetings"
