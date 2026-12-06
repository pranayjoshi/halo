"""Tool-calling scenarios in the plain OpenAI format, over the invented tool bank.

Kinds (the `kind` of a prompt, `tools:<kind>` in the row metadata):

  single           one call is needed
  parallel         two (sometimes three) independent calls that belong in ONE assistant turn
  sequential       two dependent calls: the second uses a value from the first call's result
  no_tool_fits     the request needs something none of the offered tools can do; answer directly, no call
  no_tool_needed   tools are offered but the request needs none (chit-chat, a fact, simple arithmetic)
  ask_argument     a required argument is missing from the request; ask for it, no call

A scenario carries the expected call structure and the simulated results, so a checker can compare a model's
conversation with it and the driver can feed results back.
"""

from __future__ import annotations

import itertools
import json
import random
from dataclasses import dataclass
from typing import Any

from halo_planner.general import knowledge
from halo_planner.general.common import jdump, join_and, lower_first, pick, pick_system, rng_for, weighted, with_system
from halo_planner.general.pools import POOLS, draw
from halo_planner.general.toolbank import Tool, draw_params, simulate, tools

KINDS = ("single", "parallel", "sequential", "no_tool_fits", "no_tool_needed", "ask_argument")


@dataclass(frozen=True)
class Chain:
    first: str
    second: str
    link: tuple[str, str]  # (parameter of the second tool, key of the first tool's result)
    asks: tuple[Any, ...]


CHAINS: tuple[Chain, ...] = (
    Chain("search_catalog", "place_hold", ("book_id", "book_id"),
          ("Find {title} in the library catalogue and put a hold on it for pickup at the {branch} branch.",
           "I'd like to borrow {title}. Can you find it and place a hold at {branch}?",
           "Set aside a copy of {title} for me at the {branch} branch.")),
    Chain("get_loan_status", "renew_loan", ("loan_id", "loan_id"),
          ("Renew {title} for me. My library card number is {card_number}.",
           "I need more time with {title} (card {card_number}). Please renew it.")),
    Chain("find_class", "book_class_spot", ("class_id", "class_id"),
          ("Sign {member_name} up for the {class_name} class on {date}.",
           "Find the {class_name} class on {date} and book a spot for {member_name}.")),
    Chain("lookup_plant", "get_watering_schedule", ("plant_id", "plant_id"),
          ("Look up my {common_name} and tell me its watering schedule for {season}.",
           "How should I water a {common_name} in {season}? Use the plant database.")),
    Chain("find_pet_record", "add_vaccination_record", ("pet_id", "pet_id"),
          ("Add a {vaccine} vaccination dated {date} to {pet_name}'s record. The owner's email is {owner_email}.",
           "{pet_name} (owner {owner_email}) got a {vaccine} shot on {date}. Please record it.")),
    Chain("find_event", "purchase_event_tickets", ("event_id", "event_id"),
          ("Find {artist}'s show in {city} and buy {quantity} tickets in the {section} section.",
           "I want {quantity} {section} tickets for {artist} when they play {city}.")),
    Chain("search_podcasts", "subscribe_podcast", ("podcast_id", "podcast_id"),
          ("Find a podcast about {topic} and subscribe me to it.", "Look for a show on {topic}, then follow it for me.")),
    Chain("find_deck", "add_flashcard", ("deck_id", "deck_id"),
          ("Add a card to my {deck_name} deck: \"{front}\" on the front and \"{back}\" on the back.",
           "In the {deck_name} deck, make a new card. Front: \"{front}\". Back: \"{back}\".")),
    Chain("lookup_instrument", "get_instrument_fundamentals", ("instrument_id", "instrument_id"),
          ("What are the P/E ratio and market cap of {company_name}?", "Look up {company_name} and give me its fundamentals.")),
    Chain("search_grocery_item", "add_product_to_list", ("item_id", "item_id"),
          ("Find {item_name} in the shop and add {quantity} of it to my {list_name} list.",
           "Add {quantity} {item_name} to the {list_name} list, using the shop catalogue.")),
    Chain("find_team", "get_team_roster", ("team_id", "team_id"),
          ("Who is on the roster of the {team_name}?", "Find the {team_name} and list the players on their roster.")),
    Chain("find_bike_station", "reserve_bike", ("station_id", "station_id"),
          ("Hold a bike at {station_name} for {hold_minutes} minutes.", "I'm heading to {station_name}. Reserve a bike there for {hold_minutes} minutes.")),
    Chain("find_parking_lot", "reserve_parking_spot", ("lot_id", "lot_id"),
          ("Reserve a space at {lot_name} for plate {license_plate} on {date} for {hours} hours.",
           "Book parking at {lot_name}: {license_plate}, {date}, {hours} hours.")),
    Chain("lookup_meter", "get_energy_usage", ("meter_id", "meter_id"),
          ("How much electricity did {service_address} use in {month}?", "Find the meter at {service_address} and tell me its usage for {month}.")),
    Chain("lookup_meter", "set_usage_alert", ("meter_id", "meter_id"),
          ("Set a usage alert at {threshold_kwh} kWh for the meter at {service_address}.",
           "Warn me if {service_address} goes over {threshold_kwh} kWh a month.")),
    Chain("find_shipment_by_order", "track_parcel", ("tracking_number", "tracking_number"),
          ("Where is my order {order_number} right now?", "What's the delivery status of order {order_number}?")),
    Chain("find_shipment_by_order", "estimate_delivery_window", ("tracking_number", "tracking_number"),
          ("When will order {order_number} arrive?", "Give me the expected delivery window for my order {order_number}.")),
)

# requests no offered tool can serve, with the pools their slots draw from
UNSERVABLE: tuple[tuple[str, dict[str, str]], ...] = (
    ("Find me a flight from {a} to {b} next month.", {"a": "city", "b": "city"}),
    ("Book a table for four at an Italian restaurant in {a} on Saturday night.", {"a": "city"}),
    ("Order a large pepperoni pizza to {s}.", {"s": "street"}),
    ("Get me a taxi to {s} in ten minutes.", {"s": "street"}),
    ("What will the weather be like in {a} this weekend?", {"a": "city"}),
    ("Show me today's top news headlines.", {}),
    ("Call my sister and tell her I'll be late for dinner.", {}),
    ("Turn off the lights in the living room.", {}),
    ("Remove the background from the photo I took this morning.", {}),
    ("Print the document I uploaded earlier.", {}),
    ("Set an alarm for 6:30 tomorrow morning.", {}),
    ("File my tax return for this year.", {}),
    ("Book me a haircut for Saturday afternoon.", {}),
    ("Find a pharmacy in {a} that is open right now.", {"a": "city"}),
    ("How heavy is the traffic on the ring road at the moment?", {}),
    ("Post a message on my social media saying the party is on.", {}),
    ("Cancel my phone subscription effective next week.", {}),
    ("Find a hotel in {a} for two nights starting Friday.", {"a": "city"}),
    ("Lock the front door of my house.", {}),
    ("Book a babysitter for Friday evening.", {}),
    ("Show me my blood pressure readings from last week.", {}),
    ("Find the cheapest petrol station near {s}.", {"s": "street"}),
    ("Rent me a car in {a} for the weekend.", {"a": "city"}),
    ("Check whether my exam results are out yet.", {}),
    ("Turn the thermostat down to 19 degrees.", {}),
    ("Book a court at the tennis club for tomorrow at 6 pm.", {}),
    ("Play some jazz on my kitchen speaker.", {}),
    ("Scan the QR code on this letter and tell me what it says.", {}),
    ("Find me a plumber who can come to {s} today.", {"s": "street"}),
    ("Sign me up for the next marathon in {a}.", {"a": "city"}),
    ("Reserve a rental bike for the whole day in {a}.", {"a": "city"}),
    ("Buy me a train ticket from {a} to {b} for {d}.", {"a": "city", "b": "city", "d": "day"}),
    ("Book a massage for {d} at five o'clock.", {"d": "day"}),
    ("Find out if the post office in {a} is open this {d}.", {"a": "city", "d": "day"}),
    ("Send a text to my landlord saying the rent is on its way.", {}),
    ("Take a screenshot of my screen and tell me what's on it.", {}),
    ("Check the live arrival board for flights landing in {a} right now.", {"a": "city"}),
    ("Pay my electricity bill using my saved card.", {}),
    ("Show me a map of the best hiking trails around {a}.", {"a": "city"}),
    ("Open the garage door.", {}),
    ("Order a birthday cake for {d} from the bakery near {s}.", {"d": "day", "s": "street"}),
    ("Switch my phone to silent mode until noon.", {}),
    ("Find a nearby dentist who can see me today.", {}),
    ("Look at the photo I attached and tell me which bird it is.", {}),
    ("Pick up my dry cleaning on the way home and have it delivered.", {}),
    ("Look up what is playing at the cinema in {a} tonight.", {"a": "city"}),
    ("Start the dishwasher.", {}),
    ("Reschedule my doctor's appointment to {d} morning.", {"d": "day"}),
    ("Make a reservation at a sushi place in {a} for two people.", {"a": "city"}),
    ("Download the latest episode of my favourite sitcom for the trip.", {}),
    ("Transfer the files from my old laptop to my new one.", {}),
    ("Check how many steps I walked yesterday according to my watch.", {}),
    ("Find me a second-hand sofa for sale near {s}.", {"s": "street"}),
    ("Turn on the heating in the guest room an hour before I arrive.", {}),
    ("Track the status of my visa application.", {}),
    ("Update the shipping address on my online account to {s}.", {"s": "street"}),
    ("Tell me whether the pool in {a} has lifeguards on duty today.", {"a": "city"}),
    ("Show me the current air quality in {a}.", {"a": "city"}),
    ("Add a new contact called Priya with the number I just gave you.", {}),
    ("Request a callback from my bank tomorrow morning.", {}),
)
UNSERVABLE_PREFIX = ("", "", "", "Hey, ", "Please ", "Could you ", "I need you to ", "Quick favour: ")
IMPERATIVES = ("Find", "Book", "Order", "Get", "Show", "Call", "Turn", "Remove", "Print", "Set", "File", "Post", "Cancel", "Lock", "Rent", "Check",
               "Play", "Scan", "Sign", "Reserve", "Buy", "Send", "Open", "Look", "Pick", "Start", "Reschedule", "Make", "Download", "Transfer", "Take",
               "Track", "Update", "Tell", "Request", "Switch", "Add", "Pay")
CUES = ("don't have", "do not have", "can't", "cannot", "can not", "unable", "not able", "no tool", "isn't something",
        "not something i can", "don't currently", "do not currently", "won't be able", "without access", "don't see",
        "doesn't include", "aren't able", "not equipped", "beyond what", "not available", "i'm not able", "no way for me",
        "not within", "only have", "only able", "don't support", "none of the", "not supported", "outside")

CHITCHAT = (
    ("Hi there! How's your day going?", []), ("Good morning! Hope you're well.", []), ("Thanks, that's all I needed for now.", []),
    ("Can you tell me a short joke?", []), ("Tell me a fun fact about octopuses.", ["octopus"]), ("I'm feeling a bit tired today.", []),
    ("What can you help me with?", []), ("Say something encouraging, I have an exam tomorrow.", []),
    ("Hello! Just checking you're there.", []), ("Give me a one-line tip for staying focused.", []),
    ("What's a good name for a goldfish?", []), ("Can you recommend a way to relax after work?", []),
    ("Thank you, you've been really helpful.", []), ("Write a two-line poem about autumn.", []),
    ("What's the difference between a virus and a bacterium, in a sentence?", ["virus", "bacteri"]),
    ("Why is the sky blue?", ["scatter"]), ("Explain what a prime number is.", ["divisible", "divisor", "factor", "1 and itself", "itself"]),
    ("How many minutes are in a day?", ["1440", "1,440"]), ("What is the capital of Japan?", ["tokyo"]),
    ("Who painted the ceiling of the Sistine Chapel?", ["michelangelo"]), ("What's the freezing point of water in Fahrenheit?", ["32"]),
    ("Is a tomato a fruit or a vegetable, botanically speaking?", ["fruit"]), ("How many continents are there?", ["seven", "7"]),
)
# a general question near each area, answerable without the area's tools
NEAR_MISS: dict[str, tuple[tuple[str, list[str]], ...]] = {
    "parcels": (("Why do packages sometimes get stuck at customs?", ["custom", "duty", "inspection", "declar"]), ("What does it mean when a parcel says 'signature required'?", ["signature", "sign"])),
    "library": (("What is the Dewey Decimal System?", ["dewey", "classif"]), ("Who wrote Frankenstein?", ["shelley"])),
    "gym": (("What muscles does a squat work?", ["quad", "glute", "leg"]), ("How many days a week should a beginner exercise?", ["2", "3", "two", "three"])),
    "plants": (("Why do leaves change colour in autumn?", ["chlorophyll", "green", "pigment"]), ("What is photosynthesis?", ["light", "sun", "energy"])),
    "currency": (("What is inflation?", ["price", "prices"]), ("Why do exchange rates change over time?", ["supply", "demand", "interest", "econom"])),
    "parking": (("What does 'parallel parking' mean?", ["parallel", "kerb", "curb", "alongside", "line"]), ("Is it a good idea to leave valuables visible in a parked car?", ["no", "not", "avoid", "thie", "theft"])),
    "podcasts": (("What is an RSS feed?", ["feed", "update", "subscribe", "syndicat"]), ("What's the origin of the word podcast?", ["ipod", "broadcast"])),
    "flashcards": (("What is spaced repetition?", ["interval", "review", "spac", "time"]), ("Give me one tip for memorising vocabulary.", ["repeat", "review", "context", "sentence", "flash", "spaced", "practice", "associat"])),
    "stocks": (("What does P/E ratio mean?", ["price", "earnings"]), ("What is a dividend?", ["share", "profit", "payment", "distribut"])),
    "transit": (("What is a transfer on a bus network?", ["transfer", "switch", "change", "another"]), ("Why do trains run on rails instead of roads?", ["friction", "rail", "efficien", "steel", "track"])),
    "pets": (("How long do dogs usually live?", ["10", "12", "13", "14", "15", "year"]), ("Why do cats purr?", ["content", "comfort", "relax", "communicat", "heal", "vibrat"])),
    "event_tickets": (("What does 'general admission' mean on a ticket?", ["seat", "no assigned", "unassigned", "first", "stand"]), ("What is a box office?", ["ticket", "sell", "theatre", "theater"])),
    "groceries": (("How long do eggs stay fresh in the fridge?", ["week", "3", "4", "5", "month"]), ("Is it better to store bananas away from other fruit?", ["ethylene", "ripen", "yes", "away", "separate"])),
    "sports": (("How many players are on a soccer team on the field?", ["11", "eleven"]), ("What does 'offside' mean in football?", ["offside", "ahead", "behind", "defender", "goal"])),
    "home_energy": (("What is a kilowatt-hour?", ["energy", "1,000", "1000", "hour", "unit"]), ("Do LED bulbs use less energy than incandescent ones?", ["yes", "less", "lower", "efficien"])),
    "waste": (("Why is it important to rinse recyclable containers?", ["contaminat", "clean", "residue", "food"]), ("What can be composted at home?", ["food", "scrap", "leaves", "peel", "vegetable", "fruit", "yard"])),
    "bike_share": (("What is a good way to stay safe when cycling at night?", ["light", "reflect", "visible", "helmet"]), ("How do you fix a flat bike tyre in general terms?", ["patch", "tube", "tyre", "tire", "inner", "puncture"])),
    "museums": (("What is a curator?", ["exhibit", "collection", "museum", "manag", "oversee", "care"]), ("Why are some museum exhibits kept dim?", ["light", "fade", "damage", "preserv", "protect", "degrad"])),
}


def _arith(rng: random.Random) -> tuple[str, list[str]]:
    kind = rng.randrange(5)
    if kind == 0:
        a, b = rng.randint(6, 19), rng.randint(6, 19)
        return pick(rng, [f"What is {a} times {b}?", f"Quick one: {a} x {b}?", f"Multiply {a} by {b}, please."]), [str(a * b)]
    if kind == 1:
        a, b = rng.randint(120, 980), rng.randint(120, 980)
        return pick(rng, [f"What is {a} plus {b}?", f"Add {a} and {b}."]), [str(a + b)]
    if kind == 2:
        p, n = rng.choice([10, 20, 25, 50, 15]), rng.choice([40, 60, 80, 120, 200, 240])
        v = p * n / 100
        return f"What is {p}% of {n}?", [str(int(v)) if v == int(v) else str(v)]
    if kind == 3:
        k = rng.choice([2, 3, 4, 5, 6])
        total = k * rng.randint(7, 30)
        return pick(rng, [f"If {k} friends split a ${total} bill equally, how much does each pay?", f"Split {total} dollars evenly among {k} people. How much each?"]), [str(total // k)]
    a, b = rng.randint(200, 900), rng.randint(20, 190)
    return f"What is {a} minus {b}?", [str(a - b)]


def _fill(rng: random.Random, template: str, slots: dict[str, str]) -> str:
    vals: dict[str, str] = {}
    for k, pool in slots.items():
        for _ in range(10):
            v = draw(pool, rng)
            if v not in vals.values():
                break
        vals[k] = v
    return template.format_map(vals)


def standalone(t: Tool) -> bool:
    """Every required parameter can be stated in a request (no id that only another tool returns)."""
    return all(p.pool is not None for p in t.params if p.required)


def standalone_tools() -> list[Tool]:
    return [t for t in tools().values() if standalone(t) and t.asks]


def _offer(rng: random.Random, targets: list[str], *, same_area: float = 0.5, extra: tuple[int, ...] | None = None) -> list[str]:
    bank = tools()
    k = weighted(rng, [(1, 0.25), (2, 0.35), (3, 0.25), (4, 0.15)]) if extra is None else pick(rng, extra)
    names = list(dict.fromkeys(targets))
    areas = {bank[n].area for n in names}
    near = [n for n, t in bank.items() if t.area in areas and n not in names]
    far = [n for n in bank if n not in names]
    guard = 0
    while len(names) < len(targets) + k and guard < 40:
        guard += 1
        pool = near if (near and rng.random() < same_area) else far
        n = pick(rng, pool)
        if n not in names:
            names.append(n)
    rng.shuffle(names)
    return names


def _schemas(rng: random.Random, names: list[str]) -> list[dict[str, Any]]:
    style = rng.randrange(12)
    bank = tools()
    return [bank[n].schema(style + i) for i, n in enumerate(names)]


def _call(name: str, args: dict[str, Any]) -> dict[str, Any]:
    return {"name": name, "arguments": args, "result": simulate(name, args)}


def _prompt(kind: str, seed: int, rng: random.Random, user: str, offered: list[str] | None, expect: dict[str, Any], max_tokens: int = 700) -> dict[str, Any]:
    return {
        "id": f"tools:{kind}:{seed:06d}", "family": "tools", "kind": f"tools:{kind}", "seed": seed,
        "messages": with_system(pick_system(rng, tools=True), user),
        "tools": _schemas(rng, offered) if offered else None,
        "expect": expect, "max_tokens": max_tokens,
    }


CONNECT = ("Also, ", "And ", "While you're at it, ", "Separately, ", "On top of that, ", "And one more thing: ", "Also ")


def _join_requests(rng: random.Random, texts: list[str]) -> str:
    if len(texts) == 2 and rng.random() < 0.2:
        return f"Two things. First, {lower_first(texts[0])} Second, {lower_first(texts[1])}"
    out = texts[0]
    for t in texts[1:]:
        out += " " + pick(rng, CONNECT) + lower_first(t)
    return out


def single(seed: int) -> dict[str, Any]:
    rng = rng_for("tools", "single", seed)
    t = pick(rng, standalone_tools())
    text, args = t.render(rng)
    return _prompt("single", seed, rng, text, _offer(rng, [t.name]), {"type": "calls", "turns": [[_call(t.name, args)]]})


def parallel(seed: int) -> dict[str, Any]:
    rng = rng_for("tools", "parallel", seed)
    pool = standalone_tools()
    n_calls = 3 if rng.random() < 0.12 else 2
    mode = "same" if rng.random() < 0.4 else "diff"
    if mode == "same":
        t = pick(rng, pool)
        ts = [t] * n_calls
    else:
        ts = [pick(rng, pool)]
        while len(ts) < n_calls:
            c = pick(rng, pool)
            if all(c.area != x.area for x in ts):
                ts.append(c)
    texts: list[str] = []
    calls: list[dict[str, Any]] = []
    for t in ts:
        for _ in range(20):
            text, args = t.render(rng)
            if all(not (c["name"] == t.name and c["arguments"] == args) for c in calls):
                break
        texts.append(text)
        calls.append(_call(t.name, args))
    user = _join_requests(rng, texts)
    return _prompt("parallel", seed, rng, user, _offer(rng, [t.name for t in ts]), {"type": "calls", "turns": [calls]})


def sequential(seed: int) -> dict[str, Any]:
    rng = rng_for("tools", "sequential", seed)
    ch = pick(rng, CHAINS)
    bank = tools()
    t1, t2 = bank[ch.first], bank[ch.second]
    template = pick(rng, ch.asks)
    import string

    slots = list(dict.fromkeys(f for _, f, _, _ in string.Formatter().parse(template) if f))
    params = {s: (t1 if any(p.name == s for p in t1.params) else t2).param(s) for s in slots}
    vals = draw_params(list(params.values()), rng)
    a1 = {s: v for s, v in vals.items() if any(p.name == s for p in t1.params)}
    a2 = {s: v for s, v in vals.items() if s not in a1}
    shown = {s: params[s].show(v) for s, v in vals.items()}
    c1 = _call(t1.name, {p.name: a1[p.name] for p in t1.params if p.name in a1})
    link = json.loads(c1["result"])[ch.link[1]]
    a2[ch.link[0]] = link
    c2 = _call(t2.name, {p.name: a2[p.name] for p in t2.params if p.name in a2})
    user = template.format_map(shown)
    return _prompt("sequential", seed, rng, user, _offer(rng, [t1.name, t2.name]), {"type": "calls", "turns": [[c1], [c2]]})


def no_tool_fits(seed: int) -> dict[str, Any]:
    rng = rng_for("tools", "no_tool_fits", seed)
    template, slots = pick(rng, UNSERVABLE)
    text = _fill(rng, template, slots)
    pre = pick(rng, UNSERVABLE_PREFIX)
    if pre and text.split(" ", 1)[0] in IMPERATIVES:
        text = pre + lower_first(text)
        if pre == "Could you ":
            text = text.rstrip(".") + "?"
    return _prompt("no_tool_fits", seed, rng, text, _offer(rng, [pick(rng, list(tools()))], extra=(1, 2, 3)),
                   {"type": "no_tool_fits", "turns": [], "cues": list(CUES), "max_chars": 1400})


def no_tool_needed(seed: int) -> dict[str, Any]:
    rng = rng_for("tools", "no_tool_needed", seed)
    x = rng.random()
    if x < 0.30:
        text, any_of = pick(rng, CHITCHAT)
        names = _offer(rng, [pick(rng, list(tools()))], extra=(1, 2, 3))
    elif x < 0.50:
        text, any_of, _ = knowledge.open_fact(rng)
        names = _offer(rng, [pick(rng, list(tools()))], extra=(1, 2, 3))
    elif x < 0.70:
        text, any_of = _arith(rng)
        names = _offer(rng, [pick(rng, list(tools()))], extra=(1, 2, 3))
    else:
        area = pick(rng, sorted(NEAR_MISS))
        text, any_of = pick(rng, NEAR_MISS[area])
        anchor = pick(rng, [n for n, t in tools().items() if t.area == area])
        names = _offer(rng, [anchor], same_area=0.7, extra=(0, 1, 2))
    return _prompt("no_tool_needed", seed, rng, text, names, {"type": "no_tool_needed", "turns": [], "answer_any": any_of, "max_chars": 1400})


def ask_argument(seed: int) -> dict[str, Any]:
    rng = rng_for("tools", "ask_argument", seed)
    pool = [t for t in tools().values() if t.vague]
    t = pick(rng, pool)
    text, missing = pick(rng, t.vague)
    pre = pick(rng, ("", "", "Hi! ", "Hey, ", "Hello. ", "Quick question: ", "Sorry to bother you, but ", "Hi there, "))
    suf = pick(rng, ("", "", "", " Thanks!", " Please.", " Thank you."))
    text = (pre + (lower_first(text) if pre.endswith(", ") or pre.endswith("but ") else text) + suf) if pre or suf else text
    words: list[str] = []
    for m in missing:
        words.extend(t.param(m).words or (m.replace("_", " "),))
    return _prompt("ask_argument", seed, rng, text, _offer(rng, [t.name]),
                   {"type": "ask_argument", "turns": [], "tool": t.name, "missing": list(missing), "ask_words": sorted(set(words)), "max_chars": 1200})


BUILDERS = {"single": single, "parallel": parallel, "sequential": sequential, "no_tool_fits": no_tool_fits,
            "no_tool_needed": no_tool_needed, "ask_argument": ask_argument}


def build_tool_prompt(kind: str, seed: int) -> dict[str, Any]:
    return BUILDERS[kind](seed)
