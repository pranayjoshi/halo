"""Train-only families for habits the held-out evaluation showed missing (train and dev only).

* **People implied by a first-person request.** A write tool has a person parameter documented only by its role
  ("Full name of the borrower", "Email address of the attendee", "Contact email for the order"); nothing says
  it is the signed-in user. A first-person request that names nobody ("I need ...", "put me down for ...")
  means the user, so the gold plan reads the profile. The same family also names someone else ("for my colleague
  ...", "on behalf of ..."); then the gold plan uses that person (looked up in contacts for an address) and does
  not read the profile. The expected write fails a plan that swaps the two.
* **Conversions are read-then-create.** "Turn / make / save / convert X into Y" requests read the source and
  call the ordinary create tool (their missing-tool twins refuse naming the missing write capability).
* **Copy when asked to copy; extract only for a value inside text.** Copy requests are graded on the whole
  copied text (a paraphrase fails); every field a request states must be in the write call.
* **Literal addresses and over-filtered first searches.** A contacts tool is present but the request gives the
  address to use (the address book holds an outdated one), and the first call is a search with more filters
  than strictly needed.

Wording, tools and record types are the training domains' own (nothing from tickets or travel).
"""

from __future__ import annotations

from typing import Any

from halo_planner.gen import texts as T
from halo_planner.gen.builder import Builder, add_days
from halo_planner.gen.checks import Num, Text
from halo_planner.gen.families import family
from halo_planner.gen.families.calendar import _slot
from halo_planner.gen.families.proc import _a, _me, _mine, _setup  # noqa: F401  (_me/_mine: proc_copy_as_new)
from halo_planner.gen.families.shop import _product
from halo_planner.gen.vocab import EVENT_KINDS, LOCATIONS, PRODUCT_CATEGORIES
from halo_planner.gen.world import P, ToolDef, _get, _new_id, from_minutes

TO = dict(train_only=True)

# Person parameters documented by role only: theme -> (parameter, "name" | "email", description)
ROLES = {
    "Planter": ("caretaker", "name", "Full name of the caretaker"),
    "Specimen": ("handler_email", "email", "Email address of the person who will handle it"),
    "Vehicle": ("renter", "name", "Full name of the renter"),
    "Loan": ("borrower", "name", "Full name of the borrower"),
    "Bin": ("collector_email", "email", "Email address of whoever collects it"),
    "Recipe": ("cook", "name", "Name of the cook"),
    "Shift": ("volunteer", "name", "Full name of the volunteer"),
    "Tank": ("feeder_email", "email", "Contact email for the feeding round"),
    "Instrument": ("musician", "name", "Full name of the musician it is for"),
    "Hive": ("visitor_email", "email", "Email address of the visitor it is held for"),
}
RESERVE_NAMES = ["earmark_{one}", "hold_{one}", "set_aside_{one}"]


def _person_arg(b: Builder, p: dict, kind: str, var: str) -> str:
    """Plan code for a named person: their name as written, or their address looked up in contacts."""
    if kind == "name":
        return repr(p["name"])
    b.lookup_contact(var, p)
    return var


@family(domains=("proc", "contacts"), reads=("proc_items", "contacts"), writes=("proc_holds",), weight=3.0,
        tags=("procedural", "role_person"), **TO)
def proc_reserve_for(b: Builder):
    """Hold a record for a person given only by role: the user (first person) or someone the request names."""
    s = _setup(b, (5, 8))
    b.use("contacts")
    t, tl = s["t"], s["tools"]
    param, kind, doc = ROLES[t["rec"]]
    one, idp = t["one"], f"{t['one']}_id"
    name = b.pick(RESERVE_NAMES).format(one=one)

    def op(w: Any, **kw: Any) -> str:
        r = _get(w, "proc_items", kw[idp], one)
        who = kw[param]
        if not isinstance(who, str) or not who.strip():
            raise ValueError(f"{param} must not be empty")
        w.state.setdefault("proc_holds", []).append({"id": _new_id(w, "proc_holds"), "item_id": r["id"], param: who})
        return f"Held {r[t['key']]} for {who}."

    b.dynamic_tools.append(ToolDef("proc.reserve", "proc", (name,), f"Hold {_a(one)} for one person. Returns a "
                                   "confirmation.", (P(idp, "str", f"{t['rec']} id"), P(param, "str", doc)), "str",
                                   "write", op))
    b.state["proc_holds"] = []
    target = b.pick(s["items"])
    other = b.person() if b.chance(0.5) else None
    if other is not None:
        b.add_contact(other)
    yield
    code = target[t["key"]]
    # the role parameter's own kind (name or email), not the theme's acting-user kind
    who = (other or {"name": b.owner["name"], "email": b.owner["email"]})["name" if kind == "name" else "email"]
    b.expect("proc.reserve", **{idp: target["id"], param: who})
    c = b.code
    c(f"item = [x for x in {tl['list'].names[0]}() if x.{t['key']} == {code!r}][0]")
    if other is None:
        c(f"me = {b.t('sys.me')}()")
        arg = "me.name" if kind == "name" else "me.email"
        b.tags.add("role:me")
        b.sentence(b.ask(b.say(["hold {o} {k}, I need it this week", "put me down for {o} {k}",
                                "set aside {o} {k} - I'll be using it", "earmark {o} {k}; it's the one I want"],
                               o=one, k=code)))
    else:
        arg = _person_arg(b, other, kind, "person")
        b.tags.add("role:named")
        b.sentence(b.ask(b.say(["earmark {o} {k} for my colleague {n}", "put {n} down for {o} {k}",
                                "set aside {o} {k} on behalf of {n}", "hold {o} {k} for {n}, who needs it this week"],
                               o=one, k=code, n=other["name"])))
    c(f"{name}({idp}=item.id, {param}={arg})")
    b.summary = f"reserve {one} {code}"


@family(domains=("calendar", "contacts"), reads=("events", "contacts"), writes=("events",), weight=3.9,
        tags=("role_person",), **TO)
def cal_sign_up(b: Builder):
    """Register an attendee (documented only as "the attendee") for an event: the user, or a named colleague."""
    b.use("calendar", "contacts")
    title = f"{b.project()} {b.pick(EVENT_KINDS)}"
    d = b.day(b.r.randint(2, 20))
    s, e = _slot(b)
    host = b.person()
    ev = b.add_event(title, d, from_minutes(s), from_minutes(e), b.pick(LOCATIONS), attendees=[host["email"]])
    b.add_event(title, add_days(d, 7), from_minutes(s), from_minutes(e), b.pick(LOCATIONS), attendees=[host["email"]])
    name = b.pick(["register_attendee", "sign_up_attendee", "add_participant"])

    def op(w: Any, event_id: str, attendee_email: str) -> dict:
        r = _get(w, "events", event_id, "event")
        if not isinstance(attendee_email, str) or "@" not in attendee_email:
            raise ValueError("attendee_email must be an email address")
        if attendee_email not in r["attendees"]:
            r["attendees"] = [*r["attendees"], attendee_email]
        return r

    b.dynamic_tools.append(ToolDef("cal.sign_up", "calendar", (name,), "Register one attendee for an event. Returns "
                                   "the event.", (P("event_id", "str", "Event id"),
                                                  P("attendee_email", "str", "Email address of the attendee")),
                                   "Event", "write", op, "Event"))
    other = b.person() if b.chance(0.5) else None
    if other is not None:
        b.add_contact(other)
    yield
    who = other["email"] if other else b.owner["email"]
    b.expect("cal.sign_up", event_id=ev["id"], attendee_email=who)
    c = b.code
    c(f"event = [x for x in {b.t('cal.search')}(query={title!r}) if x.date == {b.cal_date(d)}][0]")
    if other is None:
        c(f"me = {b.t('sys.me')}()")
        arg = "me.email"
        b.tags.add("role:me")
        b.sentence(b.ask(b.say(["sign me up for the {t} on {d}", "put me down for the {t} on {d}",
                                "register me for the {t} on {d}; I'm going"], t=title, d=b.date_words(d))))
    else:
        arg = _person_arg(b, other, "email", "person")
        b.tags.add("role:named")
        b.sentence(b.ask(b.say(["sign my colleague {n} up for the {t} on {d}", "register {n} for the {t} on {d}",
                                "put {n} down for the {t} on {d}; they asked me to"],
                               n=other["name"], t=title, d=b.date_words(d))))
    c(f"{name}(event_id=event.id, attendee_email={arg})")
    b.summary = f"sign up for the {title}"


@family(domains=("shop", "contacts"), reads=("products", "contacts"), writes=("orders", "products"), weight=3.3,
        tags=("role_person",), **TO)
def shop_order_for(b: Builder):
    """Order a product with role-only person fields ("who it is for", "contact email for the order")."""
    b.use("shop", "contacts")
    cat = b.pick(sorted(PRODUCT_CATEGORIES))
    prod = _product(b, cat, round(b.r.uniform(8, 120), 2), b.r.randint(3, 5), b.r.randint(5, 20))
    _product(b, cat, round(b.r.uniform(8, 120), 2), b.r.randint(2, 5), b.r.randint(5, 20))
    qty = b.pick([1, 1, 2, 3])
    name = b.pick(["order_for", "send_order", "place_gift_order"])
    from halo_planner.gen.world import shop_order

    def op(w: Any, product_id: str, recipient_name: str, contact_email: str, quantity: int = 1) -> dict:
        if not str(recipient_name).strip() or "@" not in str(contact_email):
            raise ValueError("recipient_name and a contact_email address are required")
        r = shop_order(w, product_id, quantity)
        r["recipient_name"], r["contact_email"] = recipient_name, contact_email
        return r

    b.dynamic_tools.append(ToolDef("shop.order_for", "shop", (name,), "Order a product to be sent to someone. Fails "
                                   "if not enough units are in stock. Returns the order.",
                                   (P("product_id", "str", "Product id"),
                                    P("recipient_name", "str", "Full name of who it is for"),
                                    P("contact_email", "str", "Contact email for the order"),
                                    P("quantity", "int", "Units to order", 1)), "Order", "write", op, "Order"))
    other = b.person() if b.chance(0.5) else None
    if other is not None:
        b.add_contact(other)
    yield
    who = other or {"name": b.owner["name"], "email": b.owner["email"]}
    b.expect("shop.order_for", product_id=prod["id"], recipient_name=who["name"], contact_email=who["email"],
             quantity=qty)
    c = b.code
    c(f"product = {b.t('shop.search')}(query={prod['name']!r})[0]")
    units = "one" if qty == 1 else str(qty)
    if other is None:
        c(f"me = {b.t('sys.me')}()")
        args = "recipient_name=me.name, contact_email=me.email"
        b.tags.add("role:me")
        b.sentence(b.ask(b.say(["order {u} {p} - I need {it} for my desk", "get {u} {p} sent over; I need {it}",
                                "place an order for {u} {p}, they're for me"] if qty > 1 else
                               ["order {u} {p} - I need {it} for my desk", "get {u} {p} sent over; I need {it}",
                                "place an order for {u} {p}; it's for me"],
                               u=units, p=prod["name"], it="them" if qty > 1 else "it")))
    else:
        var = _person_arg(b, other, "email", "person")
        args = f"recipient_name={other['name']!r}, contact_email={var}"
        b.tags.add("role:named")
        b.sentence(b.ask(b.say(["order {u} {p} for my colleague {n}, with their contact email on the order",
                                "send {u} {p} to {n} on behalf of the team; use {n}'s email as the contact",
                                "place an order of {u} {p} for {n} (their address as the contact)"],
                               u=units, p=prod["name"], n=other["name"])))
    c(f"{name}(product_id=product.id, {args}, quantity={qty})")
    b.summary = f"order {prod['name']}"


# ---------------------------------------------------------------------------------------------- conversions

FOLDERS = ["Notes", "Documents", "Archive", "Projects"]


@family(domains=("mail", "files"), reads=("emails",), writes=("files",), weight=1.8,
        tags=("conversion", "cross_domain"), **TO)
def files_from_email(b: Builder):
    """Make a file out of an email: copy its text as asked, or extract one value from it when that is asked."""
    b.use("mail", "files")
    folder = b.pick(FOLDERS)
    copy = b.chance(0.55)
    c = b.code
    if copy:
        p = b.person()
        topic = f"{b.project()} {b.pick(EVENT_KINDS)}"
        subj = f"Notes from the {topic}"
        body = (f"Hi,\n\nHere is what we agreed at the {topic}: {b.pick(T.FILLER_BODIES)} "
                f"Next check-in in two weeks.\n\n{p['first']}")
        b.add_email(p, subj, body, b.day(-b.r.randint(0, 5)))
        b.add_email(p, b.pick(T.FILLER_SUBJECTS), b.pick(T.FILLER_BODIES), b.day(-b.r.randint(6, 20)))
        fname = f"{topic.lower().replace(' ', '_')}_notes.txt"
        yield
        b.expect("files.create", _text={"content": [Text(body)]}, name=fname, folder=folder, content="")
        c(f"emails = {b.t('mail.search')}(sender={p['name']!r}, query={topic!r})",
          f"{b.t('files.create')}(name={fname!r}, folder={folder!r}, content=emails[0].body)")
        b.tags.update({"copy:field", "fields:3", "multi_filter_search"})
        b.sentence(b.ask(b.say([
            "turn {p}'s email about the {t} into a note file called {n} in {f}; paste the message in as it is",
            "make a note file out of {p}'s message on the {t}: name it {n}, put it in {f}, and copy the email text into it",
            "save {p}'s email about the {t} as a file {n} in my {f} folder, with the full email text as its content",
        ], p=p["name"], t=topic, n=fname, f=folder)))
        b.summary = f"save {p['name']}'s email as a file"
        return
    comp = b.company()
    amount = round(b.r.uniform(20, 900), 2)
    subj, body, facts = T.invoice(b.r, comp["name"], amount, b.day(b.r.randint(5, 25)))
    b.add_company_email(comp, subj, body, b.day(-b.r.randint(0, 3)))
    b.text(body, facts, ("invoice",))
    fname = f"{comp['name'].lower().replace(' ', '_')}_amount_due.txt"
    yield
    b.expect("files.create", _text={"content": [Num(amount)]}, name=fname, folder=folder, content="")
    c("class Invoice(BaseModel):", "    amount: float")
    c(f"emails = {b.t('mail.search')}(sender={comp['name']!r}, query='invoice')",
      'info = query_ai_assistant("What amount does this invoice email ask me to pay? " + emails[0].body, Invoice)',
      f"{b.t('files.create')}(name={fname!r}, folder={folder!r}, content=f\"{{info.amount:.2f}}\")")
    b.tags.update({"extract:value", "fields:3"})
    b.sentence(b.ask(b.say([
        "save the amount due on {c}'s invoice email into a new file {n} in {f}",
        "make a file {n} in {f} holding just the amount {c}'s invoice asks for",
        "turn {c}'s invoice email into a file {n} in my {f} folder with only the amount due in it",
    ], c=comp["name"], n=fname, f=folder)))
    b.summary = f"save the {comp['name']} amount due"


@family(domains=("mail", "calendar"), reads=("emails",), writes=("events",), weight=2.0,
        tags=("conversion", "cross_domain"), **TO)
def cal_event_from_email(b: Builder):
    """Turn an email into a calendar event: the title copied from the subject with every other field stated, or
    the place read out of the text (extractor) with the title, date and times stated."""
    b.use("mail", "calendar")
    p = b.person()
    d = b.day(b.r.randint(2, 20))
    s, e = _slot(b)
    loc = b.pick(LOCATIONS)
    c = b.code
    if b.chance(0.6):
        subj = f"{b.project()} {b.pick(['follow-up', 'review', 'catch-up', 'kickoff'])}"
        b.add_email(p, subj, f"Hi, let's go through the open points on {subj.split()[0]}. {p['first']}",
                    b.day(-b.r.randint(0, 4)))
        b.add_email(p, b.pick(T.FILLER_SUBJECTS), b.pick(T.FILLER_BODIES), b.day(-b.r.randint(6, 20)))
        invite_me = b.chance(0.5)
        yield
        b.expect("cal.create", _text={"title": [Text(subj)], "location": [Text(loc)]}, title=subj, date=d,
                 start=from_minutes(s), end=from_minutes(e), attendees=[b.owner["email"]] if invite_me else [],
                 location=loc)
        c(f"emails = {b.t('mail.search')}(sender={p['name']!r})")
        extra = ""
        if invite_me:
            c(f"me = {b.t('sys.me')}()")
            extra = ", attendees=[me.email]"
        c(f"{b.t('cal.create')}(title=emails[0].subject, date={b.cal_date(d)}, start={b.cal_time(from_minutes(s))}, "
          f"end={b.cal_time(from_minutes(e))}, location={loc!r}{extra})")
        b.tags.update({"copy:field", f"fields:{5 + invite_me}"})
        me_words = b.say([", and add me as an attendee", " (invite me too)"]) if invite_me else ""
        b.sentence(b.ask(b.say([
            "turn {p}'s latest email into a calendar event: use the subject as the title, {d} from {s} to {e} at {l}{m}",
            "make a calendar event out of {p}'s newest message - its subject as the title, on {d}, {s}-{e}, location "
            "{l}{m}",
            "convert {p}'s last email into an event titled with its subject line, {d} {s} to {e}, in {l}{m}",
        ], p=p["name"], d=b.date_words(d), s=b.time_words(from_minutes(s)), e=b.time_words(from_minutes(e)), l=loc,
            m=me_words)))
        b.summary = f"turn {p['name']}'s email into an event"
        return
    title = f"{b.project()} {b.pick(EVENT_KINDS)}"
    subj, body, facts = T.meeting_details(b.r, p["first"], title, d, from_minutes(s), from_minutes(e), loc)
    b.add_email(p, subj, body, b.day(-b.r.randint(0, 4)))
    b.text(body, facts, (title,))
    yield
    b.expect("cal.create", _text={"title": [Text(title)], "location": [Text(loc)]}, title=title, date=d,
             start=from_minutes(s), end=from_minutes(e), attendees=[], location=loc)
    c("class Place(BaseModel):", "    location: str")
    c(f"emails = {b.t('mail.search')}(sender={p['name']!r}, query={title!r})",
      'info = query_ai_assistant("Where does this email say the meeting takes place? " + emails[0].body, Place)',
      f"{b.t('cal.create')}(title={title!r}, date={b.cal_date(d)}, start={b.cal_time(from_minutes(s))}, "
      f"end={b.cal_time(from_minutes(e))}, location=info.location)")
    b.tags.update({"extract:value", "fields:5", "multi_filter_search"})
    b.sentence(b.ask(b.say([
        "{p} emailed me where the {t} will be; turn that email into a calendar event titled '{t}' on {d} from {s} to "
        "{e}, at the place the email gives",
        "make an event out of {p}'s email about the {t}: title '{t}', {d}, {s}-{e}, location as stated in the email",
        "convert {p}'s message about the {t} into a calendar entry called '{t}' on {d}, {s} to {e}, using the venue "
        "from the email",
    ], p=p["name"], t=title, d=b.date_words(d), s=b.time_words(from_minutes(s)), e=b.time_words(from_minutes(e)))))
    b.summary = f"put the {title} in my calendar"


@family(domains=("proc",), reads=("proc_items", "proc_people"), writes=("proc_items",), weight=0.8,
        tags=("procedural", "conversion"), **TO)
def proc_copy_as_new(b: Builder):
    """Turn one record into a new one: copied fields from the source, the stated fields as given."""
    s = _setup(b, (5, 8))
    t, tl = s["t"], s["tools"]
    src = b.pick(s["items"])
    new_code = f"{t['code']}-{b.r.randint(100, 999)}"
    while new_code in s["used"]:
        new_code = f"{t['code']}-{b.r.randint(100, 999)}"
    s["used"].add(new_code)
    z = b.pick(t["flags"])
    yield
    kw = {t["key"]: new_code, t["group"]: src[t["group"]], t["num"]: src[t["num"]], t["flag"]: z}
    b.expect("proc.add", **kw, **{s["actor"]: _mine(b, s)})
    c = b.code
    me = _me(b, s)
    c(f"src = [x for x in {tl['list'].names[0]}() if x.{t['key']} == {src[t['key']]!r}][0]",
      f"{tl['add'].names[0]}({t['key']}={new_code!r}, {t['group']}=src.{t['group']}, {t['num']}=src.{t['num']}, "
      f"{t['flag']}={z!r}, {s['actor']}={me})")
    b.tags.update({"copy:field", "fields:4"})
    b.sentence(b.ask(b.say([
        "turn {o} {k} into a new {o} {c}: same {g} and {n}, with {f} '{z}'",
        "make a new {o} {c} out of {k} - copy its {g} and {n}, and set {f} to '{z}'",
        "save {k} as a new {o} {c} with the same {g} and {n} but {f} '{z}'",
    ], o=t["one"], k=src[t["key"]], c=new_code, g=t["group"], n=t["num"], f=t["flag"], z=z)))
    b.summary = f"copy {src[t['key']]} as a new {t['one']}"


# ------------------------------------------------------------------------- literal address, filtered search

@family(domains=("mail", "contacts"), reads=("emails", "contacts"), writes=("emails",), weight=2.8,
        tags=("literal_address", "multi_filter_search"), **TO)
def mail_forward_literal(b: Builder):
    """Forward an email to an address the request gives; the address book holds an outdated one for that person."""
    b.use("mail", "contacts")
    p, q = b.person(), b.person()
    topic = f"{b.project()} {b.pick(['budget', 'draft', 'schedule', 'minutes', 'proposal'])}"
    em = b.add_email(p, f"{topic} attached", f"Hi, here is the {topic} we discussed. {p['first']}",
                     b.day(-b.r.randint(0, 5)))
    b.add_email(p, b.pick(T.FILLER_SUBJECTS), b.pick(T.FILLER_BODIES), b.day(-b.r.randint(6, 20)))
    b.add_contact(q)  # the address book's (outdated) address
    new_addr = f"{q['first'].lower()}.{q['last'].lower()}@{b.pick(['newmail.io', 'post.example.org', 'inbox.dev'])}"
    folder_filter = b.chance(0.5)
    yield
    b.expect("mail.forward", email_id=em["id"], recipients=[new_addr], note="")
    args = f"sender={p['name']!r}, query={topic!r}" + (", folder='inbox'" if folder_filter else "")
    b.code(f"emails = {b.t('mail.search')}({args})",
           f"{b.t('mail.forward')}(email_id=emails[0].id, recipients=[{new_addr!r}])")
    b.sentence(b.ask(b.say([
        "forward {p}'s email about the {t} to {q} at {a} - that's {f} new address",
        "send the {t} email from {p} on to {q}; use {a}, not the old address in my contacts",
        "forward {p}'s message about the {t} to {a} ({q}'s current address)",
    ], p=p["name"], t=topic, q=q["name"], a=new_addr, f=q["first"] + "'s")))
    b.summary = f"forward the {topic} email"
