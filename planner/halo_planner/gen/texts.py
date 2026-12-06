"""Free text with known facts: email bodies, file contents and reviews.

Every text that a task needs information from is generated here from structured facts, and the
(text, facts) pair is registered with the world so the oracle extractor can answer exactly what
the text says. Filler text carries no facts and avoids the keywords tasks filter on.
"""

from __future__ import annotations

import random
import string

from halo_planner.gen.checks import date_forms

# Field-name synonyms the oracle accepts for each fact key (tokens, compared after lowercasing).
SYNONYMS: dict[str, tuple[str, ...]] = {
    "tracking_number": ("tracking", "tracking_no", "tracking_id", "tracking_code", "parcel", "shipment"),
    "carrier": ("courier", "shipper", "shipping_company"),
    "delivery_date": ("delivery", "arrival", "expected", "eta", "arrives"),
    "invoice_number": ("invoice", "invoice_no", "invoice_id", "reference"),
    "amount": ("total", "sum", "price", "cost", "value", "due_amount", "amount_due"),
    "due_date": ("due", "deadline", "pay_by"),
    "date": ("day", "event_date", "meeting_date", "when"),
    "start": ("start_time", "begins", "from_time", "time"),
    "end": ("end_time", "ends", "until", "to_time"),
    "location": ("place", "room", "venue", "where"),
    "phone": ("phone_number", "number", "mobile", "telephone", "new_phone"),
    "eta_date": ("eta", "date", "ready", "expected", "estimate", "completion"),
    "booking_reference": ("booking", "reference", "confirmation", "code", "ref"),
    "pickup_code": ("pickup", "code", "collection_code", "pin"),
    "deadline": ("due", "due_date", "date", "deadline_date"),
    "budget": ("total", "amount", "total_budget", "budget_total"),
    "file_name": ("file", "filename", "document", "name", "doc"),
    "file_names": ("files", "filenames", "documents", "names", "docs", "file_list"),
    "paid": ("is_paid", "already_paid", "settled", "paid_already"),
    "title": ("name", "subject", "event", "summary"),
    "issue": ("summary", "title", "problem", "description"),
    "item": ("product", "name", "thing"),
}


def _code(r: random.Random, n: int, alphabet: str = string.ascii_uppercase + string.digits) -> str:
    return "".join(r.choice(alphabet) for _ in range(n))


def tracking_number(r: random.Random) -> str:
    return "1Z" + _code(r, 10)


def invoice_number(r: random.Random) -> str:
    return f"INV-{r.randint(10000, 99999)}"


def booking_reference(r: random.Random) -> str:
    return _code(r, 6, string.ascii_uppercase.replace("O", "").replace("I", "") + "23456789")


def pickup_code(r: random.Random) -> str:
    return str(r.randint(100000, 999999))


def phone(r: random.Random) -> str:
    return f"+1 555 {r.randint(100, 999)} {r.randint(1000, 9999)}"


def _date_words(r: random.Random, iso: str) -> str:
    """A date as people write it, always with the year (the extractor must never have to guess it)."""
    import datetime as _dt

    d = _dt.date.fromisoformat(iso)
    month = date_forms(iso)[1].split()[0]
    wd = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"][d.weekday()]
    return r.choice([f"{month} {d.day}, {d.year}", f"{d.day} {month} {d.year}", iso, f"{wd}, {month} {d.day}, {d.year}",
                     f"{wd} {d.day} {month} {d.year}", f"{month[:3]} {d.day}, {d.year}"])


def _ampm(hhmm: str) -> str:
    h, m = (int(x) for x in hhmm.split(":"))
    suffix = "am" if h < 12 else "pm"
    h12 = h % 12 or 12
    return f"{h12}:{m:02d} {suffix}" if m else f"{h12} {suffix}"


_HELLO = ["", "", "Hi,\n\n", "Hello,\n\n", "Hi there!\n\n", "Dear customer,\n\n", "Good morning,\n\n", "Hey,\n\n"]
_BYE_PERSON = ["\n{who}", "\nThanks, {who}", "\nCheers, {who}", "\nBest, {who}", "\n-- {who}", "\nSpeak soon, {who}"]
_BYE_COMPANY = ["\n\nThe {company} team", "\n\n{company} customer care", "\n-- {company}", "\n\nKind regards,\n{company}",
                "\n\nThanks for choosing {company}.", "\n{company} support"]


def _wrap(r: random.Random, core: str, *, who: str = "", company: str = "") -> str:
    hello = r.choice(_HELLO) if company else r.choice(["", "Hi! ", "Hello, ", "Hey, ", "Morning! ", ""])
    bye = r.choice(_BYE_COMPANY).format(company=company) if company else r.choice(_BYE_PERSON).format(who=who)
    return hello + core + bye


# Every text below contains the words a user would search for when asking about it ("tracking number",
# "pickup code", "booking reference", "new number", "file"/"document", "fix", "problem", "details"), so a
# reasonable keyword search finds it. Distractors of the same kind contain them too, so finding the right
# email still takes the sender and recency, not a lucky keyword.


def shipping(r: random.Random, company: str, delivery_date: str | None) -> tuple[str, str, dict]:
    """`delivery_date=None`: the email does not give one (the fact is absent, so extraction yields None)."""
    facts = {
        "tracking_number": tracking_number(r),
        "carrier": r.choice(["UPS", "DHL", "FedEx", "GLS", "DPD", "Royal Mail"]),
    }
    if delivery_date is None:
        core = r.choice([
            "Your order has shipped with {carrier}. Tracking number: {tracking_number}. We'll confirm the delivery "
            "day once the courier has scheduled it.",
            "We handed your parcel to {carrier}; the tracking number is {tracking_number}. The carrier has not "
            "given a delivery date yet.",
            "Shipping details\nCourier: {carrier}\nTracking number: {tracking_number}\nDelivery date: to be "
            "confirmed",
        ]).format(**facts)
        subject = r.choice([f"Your {company} order has shipped", f"Shipping update from {company}"])
        return subject, _wrap(r, core, company=company), facts
    facts["delivery_date"] = delivery_date
    subject = r.choice([f"Your {company} order has shipped", f"Shipping update from {company}",
                        f"{company}: your parcel has shipped", f"Shipping notice - {company}",
                        f"Your {company} package has shipped", f"Shipped! ({company})"])
    core = r.choice([
        "Good news! Your order is on its way with {carrier}. Tracking number: {tracking_number}. Expected delivery: {dw}.",
        "We handed your parcel to {carrier} today. You can follow it with tracking number {tracking_number}; it should "
        "arrive by {dw}.",
        "Your package left our warehouse. Carrier: {carrier}. Tracking number: {tracking_number}. Estimated arrival {dw}.",
        "Your items were shipped this morning via {carrier} (tracking number {tracking_number}). Delivery is planned "
        "for {dw}.",
        "Shipping details\nCourier: {carrier}\nTracking number: {tracking_number}\nDelivery window: {dw}",
        "We're happy to let you know your order shipped. Track it on the {carrier} site with tracking number "
        "{tracking_number}. It should reach you on {dw}, possibly earlier.",
    ]).format(dw=_date_words(r, delivery_date), **facts)
    return subject, _wrap(r, core, company=company), facts


def invoice(r: random.Random, company: str, amount: float, due_date: str, paid: bool = False) -> tuple[str, str, dict]:
    """`paid=True`: the email says the invoice is already settled (a bool fact)."""
    facts = {"invoice_number": invoice_number(r), "amount": amount, "due_date": due_date, "paid": paid}
    if paid:
        core = r.choice([
            "Invoice {invoice_number} for ${amount:,.2f} has already been paid by direct debit. No action needed.",
            "Receipt for invoice {invoice_number}: we received your payment of ${amount:,.2f}. Thank you, it is "
            "fully paid.",
            "Invoice number: {invoice_number}\nAmount: ${amount:,.2f}\nStatus: paid in full",
        ]).format(**facts)
        del facts["due_date"]
        subject = r.choice([f"Invoice {facts['invoice_number']} from {company} (paid)", f"{company} invoice receipt"])
        return subject, _wrap(r, core, company=company), facts
    subject = r.choice([f"Invoice {facts['invoice_number']} from {company}", f"{company} invoice",
                        f"Your {company} invoice is ready", f"Invoice and payment request - {company}",
                        "New invoice available"])
    core = r.choice([
        "Please find invoice {invoice_number} for ${amount:,.2f}, due on {dw}.",
        "Invoice number: {invoice_number}\nAmount due: ${amount:,.2f}\nPayment due by {dw}.",
        "This is a reminder that invoice {invoice_number} (${amount:,.2f}) is due {dw}.",
        "Your latest invoice, {invoice_number}, comes to ${amount:,.2f}. Kindly settle it no later than {dw}.",
        "We have issued invoice {invoice_number}. Total: ${amount:,.2f}. Due date: {dw}. Late payments may incur a fee.",
        "Attached is invoice {invoice_number} covering last month's services. The balance of ${amount:,.2f} should be "
        "paid by {dw}.",
    ]).format(dw=_date_words(r, due_date), **facts)
    return subject, _wrap(r, core, company=company), facts


def meeting_details(
    r: random.Random, sender_first: str, title: str, date: str, start: str, end: str, location: str | None
) -> tuple[str, str, dict]:
    """`location=None`: the email leaves the place open (no location fact)."""
    facts = {"title": title, "date": date, "start": start, "end": end}
    if location is None:
        subject = r.choice([f"{title} - details", f"Details for the {title}"])
        core = r.choice([
            "Details for the {title}: {dw}, {s} to {e}. The room is still to be confirmed.",
            "The {title} is set for {dw} from {s} until {e}; I'll send the location once we have one.",
            "Confirming the {title} on {dw}, {s}-{e}. Place to be decided, more details soon.",
        ]).format(dw=_date_words(r, date), s=_ampm(start), e=_ampm(end), **facts)
        return subject, _wrap(r, core, who=sender_first), facts
    facts["location"] = location
    subject = r.choice([f"{title} - details", f"Details for the {title}", f"Re: {title} details",
                        f"{title}: time, place and details", f"Confirmed details: {title}"])
    core = r.choice([
        "Confirming the details of the {title}: {dw}, {s} to {e}, in {location}. See you there.",
        "Details: the {title} is set for {dw} from {s} until {e}. We'll meet in {location}.",
        "Quick note with the details: {title} will run {s}-{e} on {dw}, location {location}. Let me know if that "
        "clashes.",
        "For the {title} we've landed on {dw}. Start {s}, finish {e}. Room: {location}. Those are the final details.",
        "Location for the {title}: {location}. It is on {dw}, {s}-{e}. More details to follow; bring your laptop.",
        "Final details for the {title}: {dw} at {s}, wrapping up by {e}, held in {location}.",
    ]).format(dw=_date_words(r, date), s=_ampm(start), e=_ampm(end), **facts)
    return subject, _wrap(r, core, who=sender_first), facts


def phone_change(r: random.Random, sender_first: str, new_phone: str) -> tuple[str, str, dict]:
    facts = {"phone": new_phone}
    subject = r.choice(["New phone number", "My number changed", "Updated contact details", "New mobile number",
                        "Please update my number"])
    core = r.choice([
        "I switched providers, so my new phone number is {phone}. The old one stops working next week.",
        "Please note my phone number has changed. The new number is {phone}.",
        "Just so you have it: you can reach me on my new number, {phone}, from now on.",
        "My old phone died and I got a new SIM. New phone number: {phone}.",
        "Could you update your address book? My new number is {phone}.",
        "Heads up that my new mobile number is {phone}; the previous phone number is disconnected.",
    ]).format(**facts)
    return subject, _wrap(r, core, who=sender_first), facts


def eta_note(r: random.Random, sender_first: str, topic: str, eta_date: str) -> tuple[str, str, dict]:
    facts = {"eta_date": eta_date}
    subject = r.choice([f"Update on the {topic} fix", f"Re: {topic}", f"{topic} - fix timeline", f"{topic} fix ETA",
                        f"When the {topic} will be fixed"])
    core = r.choice([
        "We found the cause of the {topic} problem. The fix should be ready by {dw}.",
        "Short update: we expect to have the {topic} fix out on {dw}.",
        "The team estimates the {topic} fix will be done {dw}. I'll confirm once it's live.",
        "Good progress on the {topic}. Target date for the fix is {dw}, assuming testing goes well.",
        "Re the {topic}: engineering committed to shipping a fix by {dw}.",
        "Our plan is to release the {topic} fix on {dw}. Until then the workaround still applies.",
    ]).format(dw=_date_words(r, eta_date), topic=topic)
    return subject, _wrap(r, core, who=sender_first), facts


def issue_report(r: random.Random, sender_first: str, area: str, problem: str) -> tuple[str, str, dict]:
    # Every core contains "the {area} {problem}" verbatim (tk_from_email grades the description on it).
    facts = {"issue": f"The {area} {problem}"}
    subject = r.choice([f"Problem with the {area}", f"The {area} {problem}", f"Bug: {area} problem",
                        f"Issue report: {area}", f"Something's wrong with the {area}"])
    core = r.choice([
        "Problem since this morning: the {area} {problem}. Several customers have noticed it. Could someone look?",
        "Reporting a problem: the {area} {problem} when I try it on my laptop and my phone.",
        "FYI the {area} {problem}. Steps: open the app, go to the {area}, wait a few seconds. Same problem every time.",
        "Not sure who owns this problem, but the {area} {problem} for at least three of our clients.",
        "After yesterday's release the {area} {problem}. It worked fine last week, so it's a new problem.",
        "Flagging a problem: the {area} {problem} again; screenshots on request.",
    ]).format(area=area, problem=problem)
    return subject, _wrap(r, core, who=sender_first), facts


def booking_confirmation(r: random.Random, company: str, date: str) -> tuple[str, str, dict]:
    facts = {"booking_reference": booking_reference(r), "date": date}
    subject = r.choice([f"Booking confirmed - {company}", f"Your {company} booking", f"{company} booking confirmation",
                        "Booking details", f"See you soon at {company} (booking confirmed)"])
    core = r.choice([
        "Thank you for booking with us. Your booking reference is {booking_reference} for {dw}.",
        "Booking confirmed for {dw}. Booking reference: {booking_reference}. We look forward to seeing you.",
        "Your booking on {dw} is confirmed. Please quote booking reference {booking_reference} at check-in.",
        "All set! Booking reference {booking_reference} is locked in for {dw}.",
        "Booking reference {booking_reference}\nDate: {dw}\nPlease arrive ten minutes early.",
        "We've received your booking for {dw}; keep the booking reference {booking_reference} handy.",
    ]).format(dw=_date_words(r, date), **facts)
    return subject, _wrap(r, core, company=company), facts


def pickup_notice(r: random.Random, company: str, date: str) -> tuple[str, str, dict]:
    facts = {"pickup_code": pickup_code(r), "date": date}
    subject = r.choice([f"Ready for collection - {company}", f"{company}: your item is ready for collection",
                        "Collection details", "Your order awaits collection", f"Collection at {company}"])
    core = r.choice([
        "Your item is ready to collect from {dw}. Show pickup code {pickup_code} at the desk.",
        "Use pickup code {pickup_code} to collect your order at our counter, any time from {dw}.",
        "Pickup code: {pickup_code}\nAvailable for collection from: {dw}",
        "Your parcel is waiting for you from {dw}. Give the staff the pickup code {pickup_code} and some ID.",
        "Good news, your order can be picked up starting {dw}. Your pickup code is {pickup_code}.",
        "Ready when you are (from {dw}). Mention pickup code {pickup_code} at the service point.",
    ]).format(dw=_date_words(r, date), **facts)
    return subject, _wrap(r, core, company=company), facts


def file_mention(r: random.Random, sender_first: str, file_name: str | list[str], project: str) -> tuple[str, str, dict]:
    """A request for one file, or for several (`file_name` a list: the fact `file_names` is a list)."""
    if isinstance(file_name, list):
        names = file_name
        facts = {"file_names": names}
        listed = " and ".join(f"'{n}'" for n in names)
        subject = r.choice([f"{project} documents", f"Files for {project}?", "Could you share some documents?"])
        core = r.choice([
            "Could you share the files {l} with me? They're the documents I need for the {p} meeting.",
            "For the {p} prep I need two documents from your drive: {l}. Would you mind sharing the files?",
            "Requesting access to the files {l} (both are {p} documents).",
        ]).format(l=listed, p=project)
        return subject, _wrap(r, core, who=sender_first), facts
    facts = {"file_name": file_name}
    subject = r.choice([f"{project} document", f"Which file for {project}?", f"Re: {project} file",
                        f"Access to a {project} file?", "Could you share a document?"])
    core = r.choice([
        "Could you share the file called '{file_name}' with me? It's the document I need for the {project} meeting.",
        "The document I meant is the file '{file_name}' in your drive. Can you give me access?",
        "I'd like to look at the file '{file_name}' before Thursday's {project} session. Could you share that document?",
        "For the {project} prep I need the document '{file_name}'. Would you mind sharing the file?",
        "Am I right that the file '{file_name}' has the latest {project} numbers? Please share the document when you can.",
        "Requesting access to the file '{file_name}' (it's the {project} document).",
    ]).format(file_name=file_name, project=project)
    return subject, _wrap(r, core, who=sender_first), facts


def brief_doc(
    r: random.Random, project: str, deadline: str, budget: int, owner_name: str
) -> tuple[str, dict]:
    facts = {"deadline": deadline, "budget": budget}
    body = r.choice([
        "{project} project brief\n\nOwner: {owner}\nGoal: refresh the customer onboarding experience.\n"
        "Budget: ${budget:,}\nFinal delivery is due {dw}.\nRisks: vendor availability, scope creep.",
        "Brief - {project}\n\nWe will ship the final version by {dw}. The approved budget is ${budget:,}. "
        "Contact {owner} with questions.",
        "Project {project}\nSummary: consolidate the reporting tools.\nTimeline: everything must be finished "
        "by {dw}.\nMoney: ${budget:,} in total, approved by finance.\nLead: {owner}",
        "{project}: one-page brief\nWhy: customers struggle to find invoices.\nWho: {owner} (lead)\n"
        "Funding: ${budget:,}\nHard deadline for final delivery: {dw}",
        "Scope note for {project}\nThe team will replace the legacy export. Spend is capped at ${budget:,}. "
        "Final hand-over on {dw}. Questions to {owner}.",
        "{project} kickoff brief\nSponsor: {owner}\nBudget envelope: ${budget:,}\nMilestones: design review, "
        "pilot, final delivery ({dw}).",
    ]).format(project=project, owner=owner_name, budget=budget, dw=_date_words(r, deadline))
    return body, facts


# ---- filler (no facts) ------------------------------------------------------------------

FILLER_SUBJECTS = [
    "Lunch next week?",
    "Photos from the weekend",
    "Quick question",
    "Notes from today",
    "Article you might like",
    "Weekend plans",
    "Re: catching up",
    "Book recommendation",
    "Thanks again",
    "Parking at the office",
    "Team dinner",
    "Running club",
    "Recipe you asked for",
    "Holiday photos",
    "Re: coffee",
]
FILLER_BODIES = [
    "Hi! Are you around for lunch one day next week? Tuesday or Thursday work for me.",
    "Sharing a few photos from Saturday. It was great to see everyone.",
    "Do you remember the name of the place we went to last month? Can't find it anywhere.",
    "Thanks for the chat earlier, I wrote up a couple of thoughts and will send them soon.",
    "Saw this and thought of you. No rush to read it.",
    "We're thinking of a hike on Sunday morning if the weather holds. Interested?",
    "Good catching up yesterday. Let's not leave it so long next time.",
    "Just finished a great novel, happy to lend it to you.",
    "Heads up that the car park on level 2 is closed on Friday.",
    "Running club meets at 7 tomorrow, same spot as usual.",
]
NEWSLETTER_SUBJECTS = [
    "This week's picks",
    "Monthly digest",
    "New arrivals",
    "Your weekly roundup",
    "Spring collection",
    "Members' news",
]
NEWSLETTER_BODIES = [
    "Here are this week's highlights from our blog and community.",
    "Our monthly digest: new features, upcoming events and a few tips.",
    "Fresh arrivals are in. Browse the new collection online.",
]

FILE_FILLER = [
    "Draft notes. Nothing final here yet.",
    "Agenda:\n1. Updates\n2. Open questions\n3. Next steps",
    "Reading list for the quarter.",
    "Checklist: book room, send invites, print handouts.",
    "Ideas collected during the offsite.",
]

REVIEW_GOOD = [
    "Does exactly what I needed.",
    "Great value for the price.",
    "Solid and well made.",
    "Happy with this purchase.",
    "Works well, would buy again.",
    "Nice design and easy to use.",
]
REVIEW_MEH = ["It's okay, nothing special.", "Fine for occasional use.", "A bit smaller than I expected."]
