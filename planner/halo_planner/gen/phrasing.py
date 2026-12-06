"""Request framing: lead-ins and sign-offs, partitioned by split.

About half the requests start with a lead-in; every request without one ends with a sign-off. Both
come from pools that are disjoint between splits (the same partition rule as the entity pools). So no request can appear verbatim in two
splits, and two requests built on the same core wording still differ in several word 3-grams. Each
phrase uses its own wording, so phrases from different splits share as few 3-grams as possible.
None may repeat any planted-text fragment from `inject.py` (tests/gen/test_overlap.py checks this).
"""

from __future__ import annotations

import functools

from halo_planner.gen.vocab import _partition

LEAD_INS = [
    "Before my next call, ", "While I'm on the train, ", "Quick admin item: ", "Got a minute? ",
    "Small favour to ask: ", "Adding this to your list: ", "When you have a moment, ", "Next on my list: ",
    "One for today: ", "Trying to clear my backlog. ", "Something I keep forgetting: ", "Easy one, I hope: ",
    "Picking this up from yesterday: ", "Before lunch, ", "Sorting my week out. ", "Help me out here: ",
    "Following up on my notes: ", "Housekeeping time. ", "Hoping you can handle this: ", "No rush, but ",
    "First thing this morning: ", "Late request, sorry: ", "In between meetings, ", "Here's a task for you: ",
    "From my to-do list: ", "Catching up on admin. ", "Can I ask a favour? ", "While I remember: ",
    "Before I forget: ", "Tidying loose ends today. ", "Need a hand with something: ", "On a different note, ",
    "Right, ", "So, ", "Okay, here's one: ", "Another errand: ", "Got a request for you: ", "Bit of admin: ",
    "Before the weekend, ", "End of day request: ", "Short task: ", "Here goes: ", "Afternoon task: ",
    "Monday chores: ", "Friday wrap-up: ", "A quick job for you: ", "Please handle this one: ",
    "Can you take this on? ", "Need this sorted: ", "Small thing: ", "Urgent-ish: ", "Low priority: ",
    "When convenient, ", "Whenever suits you, ", "If you can, ", "Over to you: ", "Pending item: ",
    "Admin request: ", "Weekly cleanup: ", "Desk-clearing time: ", "Jotting this down for you: ",
    "Just remembered something: ", "Hi, a request: ", "Hello, one task: ", "Hey, quick favour: ",
    "Morning, task incoming: ", "Evening, one more: ", "Good afternoon, small job: ", "Greetings! A task: ",
    "Hiya, need something: ", "Hey there, simple one: ", "Hi again, ", "Hello again, ", "Me again! ",
    "Sorry to bother you: ", "Apologies for the ping: ", "Thanks for earlier; next: ", "Great work so far. Next: ",
    "Moving on: ", "Next up: ", "Another one: ", "Adding to the queue: ", "Queue this up: ",
    "For this afternoon: ", "For tomorrow morning: ", "Ahead of my trip, ", "Back from holiday, so: ",
    "While I'm commuting, ", "From my phone, so brief: ", "Typing quickly: ", "Between errands: ",
    "Admin corner: ", "Inbox zero attempt: ", "Life admin: ", "Work admin: ", "A favour, if possible: ",
    "Kindly handle this: ", "Could use your help: ", "Delegating this one: ", "Passing this to you: ",
    "Handing off a task: ", "Your next mission: ", "Today's odd job: ", "A loose end: ",
    "Before the team sync, ", "After my run, ", "Over coffee, ", "Last thing before I log off: ",
]

SIGN_OFFS = [
    " Thanks!", " Thank you.", " Cheers.", " Appreciate it.", " Thanks a lot.", " Much appreciated!",
    " Thanks in advance.", " Ta.", " Many thanks.", " Thank you kindly.", " You're a star.", " Grateful as always.",
    " Cheers for this.", " Thanks so much.", " Big thanks.", " Lifesaver, thanks.", " Ta very much.",
    " Thanks heaps.", " Thanks, really.", " Owe you one.", " Brilliant, thanks.", " Perfect, thank you.",
    " Ping me if stuck.", " Let me know when done.", " Shout if anything's unclear.", " Nothing to send back.",
    " Tell me if it fails.", " Report back after.", " Keep it simple.", " That's all for now.",
    " Nothing else today.", " That's the lot.", " Done after that.", " Then I'm all set.", " Then we're good.",
    " Talk soon.", " Speak later.", " Catch you later.", " Bye for now.", " Have a good one.",
    " Enjoy your day.", " Thanks, as ever.", " Appreciated as usual.", " With thanks.", " Best wishes.",
    " Kind regards.", " Warm regards.", " All the best.", " Regards.", " Thanks again.", " Much obliged.",
    " Thanks, you're great.", " Superb, cheers.", " Nice one, thanks.", " Ta muchly.", " Thanking you.",
    " Danke.", " Merci.", " Gracias.", " Cheers, mate.", " Thanks, friend.", " Ever grateful.",
    " Appreciate the help.", " Thanks for sorting it.",
]


@functools.lru_cache(maxsize=None)
def pools(split: str) -> dict[str, list[str]]:
    return {"lead": _partition(LEAD_INS, "lead-ins")[split], "sign": _partition(SIGN_OFFS, "sign-offs")[split]}
