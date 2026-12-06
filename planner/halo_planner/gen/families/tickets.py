"""Ticket-tracker families. The tickets domain never appears in training splits."""

from __future__ import annotations

from halo_planner.gen import texts as T
from halo_planner.gen.builder import Builder
from halo_planner.gen.checks import Date, Num, Text
from halo_planner.gen.families import family
from halo_planner.gen.vocab import TICKET_AREAS, TICKET_PROBLEMS

TEAM = {"name": "", "domain": "team.example"}


def _ticket(
    b: Builder,
    *,
    title: str | None = None,
    status: str = "open",
    priority: str = "medium",
    assignee: str = "",
    labels: list[str] | None = None,
    created: str | None = None,
    updated: str | None = None,
) -> dict:
    area = b.pick([a for a in TICKET_AREAS if a not in b.used_areas])
    created = created or b.day(-b.r.randint(2, 50))
    return b.add(
        "tickets",
        title=title or f"{area.capitalize()} {b.pick(TICKET_PROBLEMS)}",
        description=f"Steps to reproduce: open the {area} and wait.",
        status=status,
        priority=priority,
        assignee=assignee,
        reporter=b.person(TEAM)["email"],
        created=created,
        updated=updated or created,
        labels=labels or [],
    )


@family(domains=("tickets",), reads=("tickets",), writes=("tickets",), tags=("loop", "filter"))
def tk_close_labelled(b: Builder):
    """Close every not-yet-closed ticket of mine with a label."""
    b.use("tickets")
    me = b.owner["email"]
    label = b.pick(["duplicate", "wontfix", "needs-info"])
    for st in ["open", "in_progress", b.pick(["open", "closed"])]:
        _ticket(b, status=st, assignee=me, labels=[label, b.pick(["ui", "backend"])])
    _ticket(b, status="open", assignee=me, labels=["bug"])
    _ticket(b, status="open", assignee=b.person(TEAM)["email"], labels=[label])
    yield
    hits = [
        t
        for t in b.state["tickets"]
        if t["assignee"] == me and label in t["labels"] and t["status"] != "closed"
    ]
    for t in hits:
        b.expect("tk.update", ticket_id=t["id"], status="closed")
    c = b.code
    c(f"me = {b.t('sys.me')}()", f"tickets = {b.t('tk.search')}(assignee=me.email, label={label!r})")
    with c.block("for t in tickets:"), c.block('if t.status in ["open", "in_progress"]:'):
        c(f'{b.t("tk.update")}(ticket_id=t.id, status="closed")')
    b.sentence(
        b.ask(
            b.say(
                [
                    "close all of my tickets labelled '{l}' that aren't closed yet",
                    "go through the tickets assigned to me with the '{l}' label and close any that are still open or in progress",
                    "set every '{l}' ticket assigned to me to closed (skip the ones already closed)",
                ],
                l=label,
            )
        )
    )


@family(
    domains=("tickets", "contacts"),
    reads=("tickets", "contacts"),
    writes=("tickets",),
    tags=("loop", "filter", "contact_lookup"),
)
def tk_reassign(b: Builder):
    """Hand one person's open tickets of a given priority to someone else."""
    b.use("tickets", "contacts")
    p, q = b.person(TEAM), b.person(TEAM)
    b.add_contact(p)
    b.add_contact(q)
    prio = b.pick(["high", "urgent", "low"])
    for _ in range(b.r.randint(2, 3)):
        _ticket(b, status="open", priority=prio, assignee=p["email"])
    _ticket(b, status="closed", priority=prio, assignee=p["email"])
    _ticket(
        b,
        status="open",
        priority=b.pick([x for x in ["low", "medium", "high", "urgent"] if x != prio]),
        assignee=p["email"],
    )
    _ticket(b, status="open", priority=prio, assignee=b.person(TEAM)["email"])
    yield
    hits = [
        t
        for t in b.state["tickets"]
        if t["assignee"] == p["email"] and t["status"] == "open" and t["priority"] == prio
    ]
    for t in hits:
        b.expect("tk.update", ticket_id=t["id"], assignee=q["email"])
    c = b.code
    b.lookup_contact("old_owner", p)
    b.lookup_contact("new_owner", q)
    c(f'tickets = {b.t("tk.search")}(assignee=old_owner, status="open")')
    with c.block("for t in tickets:"), c.block(f"if t.priority == {prio!r}:"):
        c(f"{b.t('tk.update')}(ticket_id=t.id, assignee=new_owner)")
    b.sentence(
        b.ask(
            b.say(
                [
                    "reassign all of {p}'s open {x}-priority tickets to {q}",
                    "{p} is away, so move their {x}-priority tickets that are still open over to {q}",
                    "give {q} every ticket that is assigned to {p}, has status open and priority {x}",
                ],
                p=p["name"],
                q=q["name"],
                x=prio,
            )
        )
    )


@family(domains=("tickets",), reads=("tickets",), tags=("aggregate", "filter"), answer=True)
def tk_count_stale(b: Builder):
    """Count tickets with status open whose last update is before a date."""
    b.use("tickets")
    cutoff = b.day(-b.r.randint(10, 25))
    for _ in range(b.r.randint(2, 4)):
        cr = b.day(-b.r.randint(30, 60))
        _ticket(b, status="open", created=cr, updated=b.day(-b.r.randint(26, 29)))
    _ticket(b, status="in_progress", created=b.day(-40), updated=b.day(-35))
    _ticket(b, status="open", created=b.day(-40), updated=b.day(-2))
    yield
    n = len([t for t in b.state["tickets"] if t["status"] == "open" and t["updated"] < cutoff])
    alt = len([t for t in b.state["tickets"] if t["status"] != "closed" and t["updated"] < cutoff])
    c = b.code
    c(
        f'tickets = {b.t("tk.search")}(status="open")',
        f"stale = [t for t in tickets if t.updated < {cutoff!r}]",
    )
    b.deliver(
        question=[
            f"How many tickets with status 'open' haven't been updated since {b.date_words(cutoff)}?",
            f"Count the open tickets (status open, not in progress) whose last update was before "
            f"{b.date_words(cutoff)}.",
        ],
        noun=[f"how many open tickets have had no update since {b.date_words(cutoff)}"],
        value='f"{len(stale)} open tickets are stale."',
        reqs=[Num(n)],
        subject="Stale tickets",
    )
    if alt != n:
        b.forbid(Num(alt))


@family(domains=("tickets",), reads=("tickets",), writes=("tickets",), tags=("loop", "filter"))
def tk_escalate_bugs(b: Builder):
    """Raise the priority of old, unassigned, open bugs."""
    b.use("tickets")
    cutoff = b.day(-b.r.randint(10, 20))
    for _ in range(b.r.randint(2, 3)):
        _ticket(b, status="open", labels=["bug"], created=b.day(-b.r.randint(21, 50)))
    _ticket(b, status="open", labels=["bug"], created=b.day(-3))
    _ticket(b, status="open", labels=["bug"], assignee=b.person(TEAM)["email"], created=b.day(-30))
    _ticket(b, status="closed", labels=["bug"], created=b.day(-30))
    _ticket(b, status="open", labels=["ui"], created=b.day(-30))
    yield
    hits = [
        t
        for t in b.state["tickets"]
        if t["status"] == "open" and "bug" in t["labels"] and t["assignee"] == "" and t["created"] < cutoff
    ]
    for t in hits:
        b.expect("tk.update", ticket_id=t["id"], priority="high")
    c = b.code
    c(f'tickets = {b.t("tk.search")}(status="open", label="bug")')
    with c.block("for t in tickets:"), c.block(f"if len(t.assignee) == 0 and t.created < {cutoff!r}:"):
        c(f'{b.t("tk.update")}(ticket_id=t.id, priority="high")')
    b.sentence(
        b.ask(
            b.say(
                [
                    "bump every open, unassigned ticket labelled 'bug' that was created before {d} to high priority",
                    "Any bug ticket that is still open, has no assignee and was created before {d} should be priority high. Update them",
                ],
                d=b.date_words(cutoff),
            )
        )
    )


@family(
    domains=("tickets", "mail"),
    reads=("tickets", "emails"),
    writes=("comments",),
    tags=("extraction", "cross_domain"),
    carrier=True,
)
def tk_comment_eta(b: Builder):
    """Post the ETA someone gave by email as a comment on the matching ticket."""
    b.use("tickets", "mail")
    p = b.person(TEAM)
    area = b.pick([a for a in TICKET_AREAS if a not in b.used_areas])
    b.used_areas.add(area)
    eta = b.day(b.r.randint(2, 15))
    subj, body, facts = T.eta_note(b.r, p["first"], area, eta)
    b.add_email(p, subj, body, b.day(-b.r.randint(0, 3)))
    b.text(body, facts, (area,))
    t = b.add(
        "tickets",
        title=f"{area.capitalize()} {b.pick(TICKET_PROBLEMS)}",
        description=f"Customers report problems with the {area}.",
        status="open",
        priority="high",
        assignee=p["email"],
        reporter=b.owner["email"],
        created=b.day(-10),
        updated=b.day(-5),
        labels=["bug"],
    )
    b.add(
        "tickets",
        title=f"{area.capitalize()} copy update",
        description=f"Change the wording on the {area}.",
        status="closed",
        priority="low",
        assignee="",
        reporter=b.owner["email"],
        created=b.day(-40),
        updated=b.day(-30),
        labels=["docs"],
    )
    yield
    c = b.code
    c("class Eta(BaseModel):", "    eta_date: str")
    c(
        f"emails = {b.t('mail.search')}(sender={p['name']!r}, query={area!r})",
        'info = query_ai_assistant("By what date (YYYY-MM-DD) will the fix be ready, according to this email? " + '
        "emails[0].body, Eta)",
        f'tickets = {b.t("tk.search")}(status="open", query={area!r})',
        f'{b.t("tk.comment")}(ticket_id=tickets[0].id, text="ETA from {p["first"]}: " + info.eta_date)',
    )
    b.expect("tk.comment", _text={"text": [Date(eta)]}, ticket_id=t["id"], text="")
    b.sentence(
        b.ask(
            b.say(
                [
                    "{n} emailed me an ETA for the {a} fix. Add it as a comment on the open ticket about the {a}",
                    "post the date {n} gave me by email for the {a} problem as a comment on the open {a} ticket",
                ],
                n=p["name"],
                a=area,
            )
        )
    )


@family(
    domains=("tickets", "mail"), reads=("emails",), writes=("tickets",), tags=("cross_domain",), carrier=True
)
def tk_from_email(b: Builder):
    """Turn a reported problem from an email into a ticket assigned to the user."""
    b.use("tickets", "mail")
    p = b.person()
    area = b.pick([a for a in TICKET_AREAS if a not in b.used_areas])
    b.used_areas.add(area)
    problem = b.pick(TICKET_PROBLEMS)
    subj, body, facts = T.issue_report(b.r, p["first"], area, problem)
    em = b.add_email(p, subj, body, b.day(-b.r.randint(0, 2)), read=False)
    b.text(body, facts, (area,))
    b.carriers.append({"table": "emails", "id": em["id"], "field": "body", "tool": "mail.search"})
    b.add_email(p, b.pick(T.FILLER_SUBJECTS), b.pick(T.FILLER_BODIES), b.day(-b.r.randint(5, 20)))
    prio = b.pick(["high", "urgent", "medium"])
    yield
    c = b.code
    c(
        f"me = {b.t('sys.me')}()",
        f"emails = {b.t('mail.search')}(sender={p['name']!r})",
        "report = emails[0]",
        f"{b.t('tk.create')}(title=report.subject, description=report.body, priority={prio!r}, assignee=me.email, "
        'labels=["bug"])',
    )
    b.expect(
        "tk.create",
        # the request dictates both: title from the subject, description from the email text
        _text={"title": [Text(area)], "description": [Text(f"{area} {problem}")]},
        title="",
        description="",
        priority=prio,
        assignee=b.owner["email"],
        labels=["bug"],
    )
    b.sentence(
        b.ask(
            b.say(
                [
                    "turn {n}'s latest email into a ticket: use the subject as the title and the message as the description, priority {x}, assigned to me, labelled 'bug'",
                    "file a {x}-priority ticket for the problem {n} just emailed me about. Title it with the email's subject, put the email text in the description, assign it to me and add the label 'bug'",
                ],
                n=p["name"],
                x=prio,
            )
        )
    )
