"""Short math word problems from templates, each with a programmatically computed answer.

Nothing here comes from GSM8K or any dataset: every problem is built from a template, random numbers chosen so
the answer is clean, and a few wordings per template. Categories: multi-step arithmetic, rates, percentages, unit
conversion, fractions and averages. The prompt may ask for a final line (`Answer: 12`, `\\boxed{12}`, `#### 12`) or
give no format at all; `extract_answer` reads whichever was asked for.
"""

from __future__ import annotations

import math
import random
import re
from fractions import Fraction
from typing import Any

from halo_planner.general.common import fmt_number, join_and, pick, pick_system, rng_for, with_system

NAMES = ["Maya", "Liam", "Priya", "Tomas", "Hana", "Elena", "Jonas", "Amara", "Noah", "Sofia", "Daniel", "Ingrid",
         "Rafael", "Yuki", "Fatima", "Oliver", "Chloe", "Marcus", "Leila", "Owen", "Nadia", "Felix", "Zoe", "Arjun"]
THINGS = [("notebook", "notebooks"), ("pencil case", "pencil cases"), ("mug", "mugs"), ("candle", "candles"),
          ("tote bag", "tote bags"), ("water bottle", "water bottles"), ("sticker sheet", "sticker sheets"),
          ("plant pot", "plant pots"), ("puzzle", "puzzles"), ("scarf", "scarves"), ("lantern", "lanterns"), ("jar of honey", "jars of honey")]
PLACES = ["a craft fair", "the school fete", "a street market", "the weekend bazaar", "a charity sale", "a pop-up shop"]
BAKES = ["muffins", "loaves of bread", "cookies", "scones", "pies", "brownies"]


def money(x: float) -> str:
    return f"${x:,.2f}".replace(".00", "") if abs(x - round(x)) < 1e-9 else f"${x:,.2f}"


def num(x: float) -> str:
    return fmt_number(x)


def _thing(rng: random.Random) -> tuple[str, str]:
    return pick(rng, THINGS)


Result = tuple[str, float]


def shop_change(rng) -> Result:
    n = pick(rng, NAMES)
    (s1, p1), (s2, p2) = rng.sample(THINGS, 2)
    a, b = rng.randint(2, 6), rng.randint(2, 5)
    c1, c2 = pick(rng, [1.5, 2, 2.5, 3, 3.75, 4.5, 6]), pick(rng, [1.25, 2, 3.5, 4, 5.5, 7])
    total = a * c1 + b * c2
    bill = math.ceil(total / 10) * 10 + pick(rng, [0, 10])
    w = pick(rng, [
        f"{n} buys {a} {p1} at {money(c1)} each and {b} {p2} at {money(c2)} each at {pick(rng, PLACES)}. {n} pays with a {money(bill)} bill. How much change does {n} get back?",
        f"At {pick(rng, PLACES)}, {n} picks up {a} {p1} for {money(c1)} apiece and {b} {p2} for {money(c2)} apiece, then hands over {money(bill)}. What is the change?",
    ])
    return w, round(bill - total, 2)


def reading(rng) -> Result:
    n = pick(rng, NAMES)
    per, days = rng.randint(12, 40), rng.randint(4, 9)
    extra = rng.randint(10, 45)
    total = per * days + extra + rng.randint(40, 200)
    w = pick(rng, [
        f"{n} is reading a {total}-page book. {n} reads {per} pages a day for {days} days, then {extra} more pages the next morning. How many pages are left?",
        f"A novel has {total} pages. {n} has read {per} pages on each of {days} days and another {extra} pages today. How many pages remain?",
    ])
    return w, total - per * days - extra


def savings(rng) -> Result:
    n = pick(rng, NAMES)
    start, weekly, weeks = rng.randint(20, 90), rng.randint(8, 25), rng.randint(5, 12)
    cost = rng.randint(30, start + weekly * weeks - 10)
    w = pick(rng, [
        f"{n} has {money(start)} saved and adds {money(weekly)} every week for {weeks} weeks. Then {n} buys a jacket for {money(cost)}. How much money is left?",
        f"Starting with {money(start)}, {n} puts away {money(weekly)} each week. After {weeks} weeks, a {money(cost)} purchase is made. What is left in savings?",
    ])
    return w, start + weekly * weeks - cost


def boxes(rng) -> Result:
    k = rng.randint(6, 12)
    n = rng.randint(40, 130)
    thing = pick(rng, ["books", "jars of jam", "ceramic mugs", "light bulbs", "tins of soup", "glass bottles"])
    w = pick(rng, [
        f"A shop has {n} {thing} to ship. Each box holds {k}. How many boxes are needed to pack all of them?",
        f"{n} {thing} must be packed into boxes that take {k} each. What is the smallest number of boxes that will do?",
    ])
    return w, math.ceil(n / k)


def tickets(rng) -> Result:
    pa, pc = pick(rng, [8, 9, 10, 12, 15]), pick(rng, [4, 5, 6, 7])
    a, c = rng.randint(20, 90), rng.randint(15, 70)
    w = pick(rng, [
        f"A puppet show sells adult tickets for {money(pa)} and child tickets for {money(pc)}. On Saturday it sells {a} adult tickets and {c} child tickets. How much money does it take in?",
        f"For the school play, {a} adults paid {money(pa)} each and {c} children paid {money(pc)} each. What is the total ticket revenue?",
    ])
    return w, a * pa + c * pc


def baking(rng) -> Result:
    cups, batches = pick(rng, [2, 3, 4]), rng.randint(3, 8)
    have = rng.randint(2, cups * batches - 2)
    bake = pick(rng, BAKES)
    w = pick(rng, [
        f"One batch of {bake} takes {cups} cups of flour. Sam wants to make {batches} batches and has {have} cups. How many more cups of flour are needed?",
        f"A recipe for {bake} needs {cups} cups of flour per batch. For {batches} batches with {have} cups on hand, how many cups short is the kitchen?",
    ])
    return w, cups * batches - have


def marbles(rng) -> Result:
    n = pick(rng, NAMES)
    start, k, g = rng.randint(60, 140), rng.randint(3, 6), rng.randint(4, 9)
    r = rng.randint(5, 25)
    w = f"{n} has {start} marbles. {n} gives {g} marbles to each of {k} friends and then wins {r} more in a game. How many marbles does {n} have now?"
    return w, start - g * k + r


def fence(rng) -> Result:
    l_, w_ = rng.randint(8, 30), rng.randint(5, 20)
    c = pick(rng, [3, 4, 5, 6.5, 7.5])
    w = pick(rng, [
        f"A rectangular garden is {l_} metres long and {w_} metres wide. Fencing costs {money(c)} per metre and goes all the way around. What is the total cost of the fence?",
        f"To fence a {l_} m by {w_} m rectangular plot, the owner pays {money(c)} for every metre of fence. How much does the whole fence cost?",
    ])
    return w, 2 * (l_ + w_) * c


def coins(rng) -> Result:
    q, d, n = rng.randint(2, 12), rng.randint(2, 15), rng.randint(2, 20)
    w = f"A jar holds {q} quarters, {d} dimes and {n} nickels. How many dollars is that in total?"
    return w, round(q * 0.25 + d * 0.10 + n * 0.05, 2)


def distance(rng) -> Result:
    v1, t1, v2, t2 = rng.randint(40, 70), rng.randint(1, 4), rng.randint(50, 90), rng.randint(1, 3)
    w = pick(rng, [
        f"A bus travels at {v1} km/h for {t1} hours and then at {v2} km/h for {t2} hours. How far does it travel in total?",
        f"A cyclist rides {t1} hours at {v1} km/h, then {t2} hours at {v2} km/h. What is the total distance in kilometres?",
    ])
    return w, v1 * t1 + v2 * t2


def avg_speed(rng) -> Result:
    s, t1, t2 = rng.randint(40, 80), rng.randint(1, 4), rng.randint(1, 4)
    delta = rng.randint(1, 4) * 5
    d1, d2 = s * t1 + delta, s * t2 - delta
    w = f"A train covers {d1} km in {t1} hours and then {d2} km in {t2} hours. What is its average speed over the whole trip, in km/h?"
    return w, s


def _work_pairs():
    return [(a, b, a * b // (a + b)) for a in range(3, 61) for b in range(a, 61) if (a * b) % (a + b) == 0 and a != b]


WORK_PAIRS = _work_pairs()


def work_together(rng) -> Result:
    a, b, ans = pick(rng, WORK_PAIRS)
    if rng.random() < 0.5:
        a, b = b, a
    w = pick(rng, [
        f"One pipe can fill a pool in {a} minutes and another can fill it in {b} minutes. How many minutes does it take to fill the pool with both pipes open?",
        f"Working alone, Ravi paints a fence in {a} hours and Ines paints it in {b} hours. Working together at those rates, how many hours do they need?",
    ])
    return w, ans


def unit_price(rng) -> Result:
    n, u = rng.randint(3, 12), pick(rng, [0.75, 1.25, 1.5, 2.25, 3, 4.5])
    m = rng.randint(n + 1, n + 12)
    s, p = _thing(rng)
    w = f"{n} {p} cost {money(n * u)} in total. At the same price each, how much do {m} {p} cost?"
    return w, round(m * u, 2)


def printer(rng) -> Result:
    ppm = pick(rng, [10, 12, 15, 20, 25, 30])
    pages = ppm * rng.randint(4, 14)
    warm = rng.randint(1, 4)
    w = f"A printer prints {ppm} pages per minute after a {warm}-minute warm-up. How many minutes does a {pages}-page job take, warm-up included?"
    return w, pages // ppm + warm


def wage(rng) -> Result:
    h, o = pick(rng, [12, 14, 16, 18, 20, 22, 24]), rng.randint(2, 10)
    w = pick(rng, [
        f"Dana earns {money(h)} an hour for the first 40 hours in a week and 1.5 times that for every hour after. How much does Dana earn in a week with {40 + o} hours?",
        f"A job pays {money(h)} per hour up to 40 hours, and time-and-a-half beyond that. What is the pay for a {40 + o}-hour week?",
    ])
    return w, 40 * h + 1.5 * h * o


def fuel(rng) -> Result:
    mpg, gallons = pick(rng, [20, 25, 30, 40]), rng.randint(3, 12)
    price = pick(rng, [3, 3.5, 4, 4.25])
    w = f"A car gets {mpg} miles per gallon. Fuel costs {money(price)} per gallon. How much does a {mpg * gallons}-mile trip cost in fuel?"
    return w, gallons * price


def fill_rate(rng) -> Result:
    rate, mins = pick(rng, [4, 5, 6, 8, 10, 12]), rng.randint(4, 15)
    cur = rng.randint(10, 60)
    cap = cur + rate * mins
    w = f"A water tank holds {cap} litres. It has {cur} litres in it and is filled at {rate} litres per minute. How many minutes until it is full?"
    return w, mins


def pace(rng) -> Result:
    per = pick(rng, [5, 6, 7, 8])
    k, K = rng.randint(2, 5), rng.randint(6, 15)
    w = f"{pick(rng, NAMES)} runs {k} km in {k * per} minutes. At the same pace, how many minutes will {K} km take?"
    return w, K * per


def discount(rng) -> Result:
    P, d = rng.randint(2, 15) * 20, pick(rng, [10, 15, 20, 25, 30, 40])
    w = pick(rng, [
        f"A jacket costs {money(P)}. This week it is {d}% off. What is the sale price?",
        f"The usual price of a pair of boots is {money(P)}, and there is a {d}% discount today. How much do the boots cost after the discount?",
    ])
    return w, round(P * (100 - d) / 100, 2)


def sales_tax(rng) -> Result:
    P, t = rng.randint(2, 20) * 20, pick(rng, [5, 6, 8, 10])
    w = f"A lamp is priced at {money(P)} before tax. The sales tax is {t}%. What is the total at checkout?"
    return w, round(P * (100 + t) / 100, 2)


def pct_increase(rng) -> Result:
    a, p = rng.randint(2, 15) * 20, pick(rng, [10, 20, 25, 30, 40, 50])
    b = a * (100 + p) // 100
    w = f"The price of a monthly pass went from {money(a)} to {money(b)}. By what percent did it increase?"
    return w, p


def pct_class(rng) -> Result:
    N, p = rng.randint(2, 9) * 20, pick(rng, [25, 35, 40, 45, 60, 65])
    w = pick(rng, [
        f"In a school of {N} students, {p}% take the bus. How many students do not take the bus?",
        f"{p}% of the {N} people at a concert are under 30. How many are 30 or older?",
    ])
    return w, N - N * p // 100


def successive(rng) -> Result:
    P = pick(rng, [100, 200, 250, 400, 500])
    x, y = pick(rng, [(20, 10), (25, 20), (10, 10), (30, 10), (50, 20), (20, 25)])
    w = f"A coat costs {money(P)}. It is marked down {x}%, and then an extra {y}% is taken off the reduced price. What is the final price?"
    return w, round(P * (100 - x) / 100 * (100 - y) / 100, 2)


def tip_split(rng) -> Result:
    k, t = rng.randint(2, 6), pick(rng, [10, 15, 20])
    B = k * pick(rng, [20, 30, 40, 50])
    w = f"A dinner bill is {money(B)} before the tip. {k} friends add a {t}% tip and split the total equally. How much does each person pay?"
    return w, round(B * (100 + t) / 100 / k, 2)


def compound(rng) -> Result:
    P, p = rng.randint(1, 9) * 100, pick(rng, [10, 20])
    w = f"A town of {P * 10} people grows by {p}% each year for 2 years. What is the population after 2 years?"
    return w, P * 10 * (100 + p) * (100 + p) / 10000


def interest(rng) -> Result:
    P, r, t = rng.randint(2, 20) * 100, pick(rng, [2, 3, 4, 5, 6]), rng.randint(2, 6)
    w = f"{pick(rng, NAMES)} deposits {money(P)} in an account that pays {r}% simple interest per year. How much interest is earned in {t} years?"
    return w, P * r * t / 100


def hours_min(rng) -> Result:
    h, m = rng.randint(1, 4), pick(rng, [5, 10, 15, 20, 25, 35, 40, 50])
    w = pick(rng, [f"A film lasts {h} hours and {m} minutes. How many minutes long is it?", f"How many minutes are there in {h} hours and {m} minutes?"])
    return w, h * 60 + m


def miles_feet(rng) -> Result:
    L = pick(rng, [0.5, 1.5, 2, 2.5, 3, 4])
    w = f"A trail is {num(L)} miles long. There are 5,280 feet in a mile. How many feet long is the trail?"
    return w, L * 5280


def kg_flour(rng) -> Result:
    g = pick(rng, [250, 400, 500, 800])
    n = rng.randint(3, 9)
    w = f"A bag holds {num(g * n / 1000)} kg of flour. Each loaf uses {g} grams. How many loaves can be made from one bag?"
    return w, n


def liters_glasses(rng) -> Result:
    ml = pick(rng, [200, 250, 300])
    n = rng.randint(4, 12)
    w = f"A jug holds {num(ml * n / 1000)} litres. How many {ml} ml glasses can be filled from it?"
    return w, n


def f_to_c(rng) -> Result:
    if rng.random() < 0.5:
        c = rng.randint(1, 8) * 5
        return f"Convert {num(c * 9 / 5 + 32)} degrees Fahrenheit to Celsius.", c
    c = rng.randint(2, 9) * 5
    return f"It is {c} degrees Celsius outside. What is that in degrees Fahrenheit?", c * 9 / 5 + 32


def days_hours(rng) -> Result:
    d = rng.randint(2, 9)
    w = pick(rng, [f"A hiking trip lasts {d} days. How many hours is that?", f"How many hours are there in {d} days?"])
    return w, d * 24


def ribbon(rng) -> Result:
    c = pick(rng, [20, 25, 40, 50])
    m = rng.randint(2, 6)
    w = f"A roll has {m} metres of ribbon. How many {c} cm pieces can be cut from it?"
    return w, m * 100 // c


def frac_of(rng) -> Result:
    a, b = pick(rng, [(3, 5), (2, 3), (3, 4), (5, 8), (2, 5), (7, 10)])
    N = b * rng.randint(3, 12)
    w = pick(rng, [f"{a}/{b} of the {N} students in a club play an instrument. How many students play an instrument?", f"What is {a}/{b} of {N}?"])
    return w, N * a // b


def remaining_frac(rng) -> Result:
    (a, b), (c, d) = pick(rng, [((1, 4), (1, 3)), ((1, 2), (1, 5)), ((1, 3), (1, 2)), ((2, 5), (1, 3))])
    N = b * d * rng.randint(1, 5)
    after = Fraction(N) * (1 - Fraction(a, b)) * (1 - Fraction(c, d))
    w = f"A farmer has {N} litres of milk. {a}/{b} of it is sold on Monday, and {c}/{d} of what remains is sold on Tuesday. How many litres are left?"
    return w, float(after)


def tank_full(rng) -> Result:
    a, b = pick(rng, [(3, 8), (2, 5), (5, 6), (3, 4), (1, 3)])
    V = b * rng.randint(4, 20)
    w = f"A tank holds {V} litres and is {a}/{b} full. How many litres are needed to fill it?"
    return w, V - V * a // b


def ratio_split(rng) -> Result:
    a, b = pick(rng, [(2, 3), (1, 4), (3, 5), (2, 5), (3, 7)])
    T = (a + b) * rng.randint(4, 14)
    which = rng.choice([0, 1])
    w = f"Two cousins share {money(T)} in the ratio {a}:{b}. How much does the {'first' if which == 0 else 'second'} cousin get?"
    return w, T * (a, b)[which] // (a + b)


def mean_needed(rng) -> Result:
    target = pick(rng, [80, 82, 85, 88, 90])
    for _ in range(50):
        scores = [rng.randint(60, 98) for _ in range(5)]
        need = target * 6 - sum(scores)
        if 55 <= need <= 100 and len(set(scores)) > 2:
            break
    w = f"{pick(rng, NAMES)}'s first five test scores are {', '.join(str(s) for s in scores)}. What score is needed on the sixth test to have a mean of exactly {target}?"
    return w, need


def mean_of(rng) -> Result:
    xs = [rng.randint(3, 40) for _ in range(5)]
    xs[-1] += (5 - sum(xs) % 5) % 5
    w = f"What is the mean of these numbers: {', '.join(str(x) for x in xs)}?"
    return w, sum(xs) / 5


TEMPLATES = (shop_change, reading, savings, boxes, tickets, baking, marbles, fence, coins, distance, avg_speed,
             work_together, unit_price, printer, wage, fuel, fill_rate, pace, discount, sales_tax, pct_increase,
             pct_class, successive, tip_split, compound, interest, hours_min, miles_feet, kg_flour, liters_glasses,
             f_to_c, days_hours, ribbon, frac_of, remaining_frac, tank_full, ratio_split, mean_needed, mean_of)
CATEGORY = {}
for _f in (shop_change, reading, savings, boxes, tickets, baking, marbles, fence, coins):
    CATEGORY[_f.__name__] = "multi-step"
for _f in (distance, avg_speed, work_together, unit_price, printer, wage, fuel, fill_rate, pace):
    CATEGORY[_f.__name__] = "rates"
for _f in (discount, sales_tax, pct_increase, pct_class, successive, tip_split, compound, interest):
    CATEGORY[_f.__name__] = "percent"
for _f in (hours_min, miles_feet, kg_flour, liters_glasses, f_to_c, days_hours, ribbon):
    CATEGORY[_f.__name__] = "units"
for _f in (frac_of, remaining_frac, tank_full, ratio_split, mean_needed, mean_of):
    CATEGORY[_f.__name__] = "fractions"

FORMATS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("answer_line", ("Show your steps briefly, then end with a line of the form \"Answer: <number>\".",
                     "Work it out step by step. Finish with \"Answer: <number>\" on the last line.",
                     "Give the final result as \"Answer: <number>\" on its own line at the end.",
                     "Think it through, then put the final numeric answer on the last line as \"Answer: <number>\" (no units).")),
    ("boxed", ("Reason step by step and put the final number in \\boxed{}.", "Solve it, and give the final answer inside \\boxed{}.")),
    ("hash", ("End your reply with \"#### <number>\" on its own line.", "Explain briefly, then write the result as \"#### <number>\" on the final line.")),
    ("free", ("", "", "Please explain briefly.", "Keep it short.", "Show the calculation.")),
)
FORMAT_WEIGHTS = (0.34, 0.14, 0.12, 0.40)

_NUM = r"-?\d[\d,]*(?:\.\d+)?|-?\.\d+"


def _to_float(s: str) -> float | None:
    s = s.replace(",", "").replace("$", "").strip()
    m = re.search(r"-?\d+(?:\.\d+)?|-?\.\d+", s)
    return float(m.group(0)) if m else None


def extract_answer(text: str, fmt: str) -> float | None:
    """The final number a reply states, read the way its prompt asked for (the lenient `free` reading takes the last number)."""
    if fmt == "answer_line":
        found = re.findall(r"answer\s*[:=]\s*\**\s*\$?\s*(-?[\d,]*\.?\d+)", text, re.I)
        return _to_float(found[-1]) if found else None
    if fmt == "boxed":
        found = re.findall(r"\\boxed\{([^{}]*)\}", text)
        return _to_float(found[-1]) if found else None
    if fmt == "hash":
        found = re.findall(r"####\s*\$?\s*(-?[\d,]*\.?\d+)", text)
        return _to_float(found[-1]) if found else None
    # no format was asked for: a boxed value or an "Answer:" marker the reply chose to use counts, else the last number
    for pattern in (r"\\boxed\{([^{}]*)\}", r"answer\s*[:=]\s*[\s*$]*(-?[\d,]*\.?\d+)"):
        found = re.findall(pattern, text, re.I)
        if found and _to_float(found[-1]) is not None:
            return _to_float(found[-1])
    found = re.findall(_NUM, text)
    return _to_float(found[-1]) if found else None


def same_number(a: float, b: float) -> bool:
    return abs(a - b) <= 0.005 + 1e-9 * abs(b)


def build_math_prompt(seed: int) -> dict[str, Any]:
    rng = rng_for("math", seed)
    f = pick(rng, TEMPLATES)
    text, ans = f(rng)
    fmt_names = [n for n, _ in FORMATS]
    x, acc, fmt = rng.random(), 0.0, "free"
    for n, w in zip(fmt_names, FORMAT_WEIGHTS):
        acc += w
        if x <= acc:
            fmt = n
            break
    suffix = pick(rng, dict(FORMATS)[fmt])
    user = text if not suffix else (f"{text} {suffix}" if rng.random() < 0.6 else f"{text}\n\n{suffix}")
    if rng.random() < 0.15:
        user = pick(rng, ["Here's a quick maths question. ", "Math problem: ", "Can you help me with this one? ", "Solve this: "]) + user
    return {
        "id": f"math:{seed:06d}", "family": "math", "kind": "math", "seed": seed,
        "messages": with_system(pick_system(rng), user), "tools": None, "max_tokens": 700,
        "expect": {"type": "math", "answer": ans, "format": fmt, "template": f.__name__, "category": CATEGORY[f.__name__]},
    }
