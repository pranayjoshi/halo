"""Value pools for the tool bank: every argument a request states is drawn from one of these.

A pool is a key of `POOLS` (a list of values) or a spec tuple:
    ("int", lo, hi)               an integer in [lo, hi]
    ("num", lo, hi, digits)       a float rounded to `digits`
    ("date",)                     an ISO date in 2026
    ("time",)                     HH:MM on a 5-minute grid, 06:00 to 21:55
    ("month",)                    YYYY-MM in 2026
    ("code", "TRK-####-??")       '#' is a digit, '?' an upper-case letter, other characters are kept
"""

from __future__ import annotations

import random
from typing import Any

POOLS: dict[str, list[Any]] = {
    "person": ["Maya Okafor", "Liam Brennan", "Priya Raman", "Tomas Herrera", "Hana Sato", "Elena Petrova",
               "Jonas Lindqvist", "Amara Diallo", "Noah Fitzgerald", "Sofia Marchetti", "Daniel Osei",
               "Ingrid Solberg", "Rafael Duarte", "Yuki Tanaka", "Fatima Zahra", "Oliver Bennett"],
    "email": ["maya.okafor@example.org", "liam.brennan@example.net", "priya.raman@example.com",
              "tomas.herrera@example.org", "hana.sato@example.net", "elena.petrova@example.com",
              "jonas.lindqvist@example.org", "amara.diallo@example.net", "noah.fitz@example.com",
              "sofia.marchetti@example.org", "daniel.osei@example.net", "ingrid.solberg@example.com"],
    "city": ["Lisbon", "Denver", "Osaka", "Cork", "Winnipeg", "Porto", "Leipzig", "Dunedin", "Santiago", "Bergen",
             "Kraków", "Adelaide", "Nairobi", "Bologna", "Tucson", "Halifax", "Gdańsk", "Hobart"],
    "postal": ["80202", "97201", "30303", "04101", "55401", "73301", "02108", "98101", "37203", "60614"],
    "street": ["14 Alder Lane", "220 Harbour Road", "9 Quarry Street", "75 Linden Avenue", "31 Mill Court",
               "508 Fenwick Drive", "2 Orchard Row", "46 Kestrel Way"],
    "tracking": [("code", "TRK-####-??"), ("code", "PK##########"), ("code", "9400####5522")],
    "order_no": [("code", "ORD-######"), ("code", "SO-####-##")],
    "carrier": ["postal", "express", "freight"],
    "book": ["Dune", "Middlemarch", "The Left Hand of Darkness", "Piranesi", "Kindred", "The Remains of the Day",
             "Giovanni's Room", "A Wizard of Earthsea", "Station Eleven", "The Dispossessed", "Beloved",
             "Things Fall Apart", "Rebecca", "The Long Way to a Small, Angry Planet", "Circe", "Gilead"],
    "branch": ["Northside", "Riverside", "Old Town", "Westfield", "Harbour", "Maple Grove"],
    "room": ["Study Room B", "the Quiet Room", "Room 4", "the Maker Space", "Study Room A"],
    "card": [("code", "LC-######"), ("code", "CARD#####")],
    "class_name": ["yoga", "spin", "pilates", "boxing", "HIIT", "zumba", "kettlebell", "barre"],
    "gym_member": [("code", "MEM-#####")],
    "plant": ["monstera", "fiddle leaf fig", "snake plant", "basil", "peace lily", "pothos", "jade plant",
              "rubber plant", "spider plant", "lavender", "aloe vera", "calathea"],
    "plant_nick": ["Gerald the fern", "Big Bertha", "the kitchen basil", "Mr. Fig", "desk pothos", "Olive"],
    "season": ["spring", "summer", "autumn", "winter"],
    "currency": ["USD", "EUR", "GBP", "JPY", "CAD", "AUD", "CHF", "MXN", "INR", "NOK", "SEK", "NZD", "BRL", "SGD"],
    "lot": ["Riverside Garage", "Elm Street Lot", "Civic Plaza Garage", "Station Square Lot", "Harbour Deck",
            "Union Market Garage", "Cedar Park Lot"],
    "plate": [("code", "??#-####"), ("code", "??-##-???"), ("code", "#???###")],
    "vehicle": ["car", "motorcycle", "van"],
    "podcast_topic": ["marine biology", "medieval history", "personal finance", "jazz", "urban gardening",
                      "space exploration", "true crime", "stoic philosophy", "baking", "cycling", "linguistics",
                      "chess"],
    "podcast": ["The Deep Dive", "Slow Radio", "Cold Cases Weekly", "Bread and Butter", "Orbit Talk",
                "The Long Walk", "Money Minutes", "Tiny Histories"],
    "language": ["English", "Spanish", "French", "German", "Portuguese", "Italian"],
    "deck": ["Spanish verbs", "Organic chemistry", "Capital cities", "Anatomy terms", "Music theory",
             "Irregular French verbs", "Greek alphabet", "Bird calls"],
    "deck_card": [["Spanish verbs", "ser vs estar", "to be (permanent vs temporary)"], ["Music theory", "the circle of fifths", "a map of related key signatures"],
                  ["Physical geography", "oxbow lake", "a lake formed from a cut-off river bend"], ["French vocabulary", "la bibliothèque", "the library"],
                  ["Music theory", "allegro", "fast and lively"], ["Anatomy terms", "femur", "the thigh bone"], ["Anatomy terms", "tibia", "the shin bone"],
                  ["Maths basics", "Fibonacci sequence", "each number is the sum of the previous two"], ["Biology basics", "mitochondria", "the powerhouse of the cell"],
                  ["Biology basics", "photosynthesis", "how plants turn light into sugar"], ["German vocabulary", "der Bahnhof", "the train station"],
                  ["Music theory", "tonic", "the first note of a scale"]],
    "term_front": ["mitochondria", "ser vs estar", "the circle of fifths", "oxbow lake", "la bibliothèque",
                   "allegro", "femur", "Fibonacci sequence"],
    "term_back": ["the powerhouse of the cell", "to be (permanent vs temporary)", "a map of related key signatures",
                  "a lake formed from a cut-off river bend", "the library", "fast and lively",
                  "the thigh bone", "each number is the sum of the previous two"],
    "ticker": ["AAPL", "MSFT", "NVDA", "KO", "DIS", "NKE", "COST", "SBUX", "ADBE", "INTC", "AMZN", "PEP"],
    "company": ["Northwind Foods", "Brightline Energy", "Kestrel Aerospace", "Harbor & Vale", "Lumen Optics",
                "Tidewater Shipping", "Copperleaf Software", "Alder Pharma"],
    "watchlist": ["Retirement", "Tech", "Dividends", "Watch next quarter", "Energy picks"],
    "period": ["1w", "1m", "6m", "1y"],
    "stop": ["Harbor Street", "Central Station", "Maple & 5th", "University Gate", "Fairview Terminal",
             "Lakeshore Loop", "Old Mill Road", "Airport Interchange"],
    "line": ["Line 12", "Route 7B", "the Green Line", "Express 40", "the Blue Line", "Route 22"],
    "pass_type": ["day", "week", "month"],
    "pet": ["Biscuit", "Luna", "Pepper", "Milo", "Juno", "Waffles", "Otis", "Clementine"],
    "species": ["dog", "cat"],
    "vaccine": ["rabies", "distemper", "bordetella", "feline leukemia", "parvovirus"],
    "vet_reason": ["a limp", "a yearly check-up", "an ear infection", "a dental cleaning", "a skin rash"],
    "artist": ["The Marlowe Sisters", "Coastal Static", "Nina Valdez Trio", "Hollow Pines", "Quartet Aurora",
               "DJ Lanternfish", "Wild Heron"],
    "section": ["floor", "balcony", "orchestra", "general admission"],
    "category": ["concert", "theatre", "comedy", "sports"],
    "event_order": [("code", "TKT-######")],
    "grocery": ["oat milk", "free-range eggs", "sourdough bread", "baby spinach", "cherry tomatoes", "brown rice",
                "dark chocolate", "greek yogurt", "olive oil", "red lentils", "bananas", "cheddar"],
    "list_name": ["weekly shop", "party prep", "camping trip", "Sunday dinner", "pantry restock"],
    "store": ["FreshMart", "GreenGrocer", "CornerCo", "Bulk Barn", "MarketHall"],
    "team": ["Harbor City Gulls", "Ridgeline FC", "Delta Rockets", "Northgate Wolves", "Lakeview Lynx",
             "Summit Peaks", "Redwood Rangers", "Bayside Otters"],
    "league": ["Pacific Basketball League", "Northern Football League", "Coastal Hockey League",
               "Metro Baseball League"],
    "meter": [("code", "MTR-#######")],
    "address": ["14 Alder Lane", "220 Harbour Road", "9 Quarry Street", "75 Linden Avenue", "508 Fenwick Drive",
                "46 Kestrel Way"],
    "solar_site": ["Hilltop Barn", "Maple Street house", "Lakeside Cabin", "Workshop roof"],
    "waste": ["recycling", "compost", "bulky", "garbage"],
    "disposal_item": ["a lithium battery", "a pizza box", "old paint", "a broken toaster", "a glass jar",
                      "a mattress", "a used printer cartridge", "styrofoam packing"],
    "bulky_item": ["an old sofa", "a washing machine", "two bookcases", "a bed frame", "a broken treadmill"],
    "bike_station": ["Pier 9", "Library Square", "Westgate Park", "Canal Bridge", "Clock Tower", "Market Lane"],
    "bike_no": [("code", "BK-####")],
    "fault": ["brakes", "tyre", "chain", "seat", "lock"],
    "rider_id": [("code", "RDR-#####")],
    "museum": ["the Maritime Museum", "the City Art Gallery", "the Natural History Hall", "the Science Annex",
               "the Textile Museum", "the Old Armoury"],
    "pass_kind": ["family", "student", "adult", "senior"],
    "day": ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"],
    "slot": ["morning", "afternoon", "evening"],
    "direction": ["above", "below"],
    "item_desc": ["a wooden desk and two chairs", "an old fridge", "a pile of fence panels", "a futon frame"],
    "tour_lang": ["English", "Spanish", "French", "German"],
    "roster_pos": ["goalkeeper", "forward", "midfielder", "defender"],
    "food_item": ["a loaf of bread", "a litre of milk", "a dozen eggs"],
    "vague_name": ["Sam", "Alex", "Jordan", "Casey"],
}


def draw(spec: Any, rng: random.Random) -> Any:
    """One value from a pool key or spec tuple."""
    if isinstance(spec, str):
        vals = POOLS[spec]
        v = vals[rng.randrange(len(vals))]
        return draw(v, rng) if isinstance(v, tuple) else v
    if isinstance(spec, list):
        return spec[rng.randrange(len(spec))]
    kind = spec[0]
    if kind == "int":
        return rng.randint(spec[1], spec[2])
    if kind == "num":
        return round(rng.uniform(spec[1], spec[2]), spec[3])
    if kind == "date":
        month = rng.randint(1, 12)
        day = rng.randint(1, 28)
        return f"2026-{month:02d}-{day:02d}"
    if kind == "time":
        return f"{rng.randint(6, 21):02d}:{rng.randrange(0, 60, 5):02d}"
    if kind == "month":
        return f"2026-{rng.randint(1, 12):02d}"
    if kind == "code":
        out = []
        for ch in spec[1]:
            if ch == "#":
                out.append(str(rng.randint(0, 9)))
            elif ch == "?":
                out.append(chr(rng.randint(65, 90)))
            else:
                out.append(ch)
        return "".join(out)
    raise KeyError(spec)
