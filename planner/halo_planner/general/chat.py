"""Ordinary chat and knowledge prompts: explanations, definitions, comparisons, rewrites, summaries of a supplied
paragraph, tips, short creative requests and multiple-choice questions on small fact tables.

Checks are sanity checks (non-empty, not a refusal, within a length cap, no code fence) plus, where the prompt has a
known answer or topic, a keyword the reply must contain; rewrites must differ from the original; summaries must follow
the requested shape.
"""

from __future__ import annotations

import random
import re
from typing import Any

from halo_planner.general import knowledge
from halo_planner.general.common import EMOJI, pick, pick_system, rng_for, weighted, with_system

# (concept, keywords of which at least one must appear)
CONCEPTS = [
    ("photosynthesis", ["light", "sun", "energy"]), ("inflation", ["price"]), ("the water cycle", ["evaporat", "rain", "precipitat", "condens"]),
    ("supply and demand", ["price", "supply", "demand"]), ("a black hole", ["gravity", "light", "escape"]), ("compound interest", ["interest", "earn", "grow"]),
    ("the greenhouse effect", ["heat", "gas", "atmosphere", "warm"]), ("a vaccine", ["immune", "antibod", "protect"]), ("plate tectonics", ["plate", "crust", "earthquake", "continent"]),
    ("how a bill becomes law", ["congress", "legislat", "vote", "parliament", "bill"]), ("the placebo effect", ["belief", "expect", "placebo", "improve", "symptom"]),
    ("opportunity cost", ["cost", "choice", "alternative", "give up", "forgo"]), ("the scientific method", ["hypothesis", "experiment", "test", "observ"]),
    ("an ecosystem", ["organism", "environment", "species", "living", "interact"]), ("machine learning", ["data", "learn", "pattern", "model"]),
    ("the Pythagorean theorem", ["triangle", "hypotenuse", "square"]), ("a prime number", ["divisible", "divisor", "factor", "itself"]), ("a metaphor", ["compar", "figurative", "is a", "something"]),
    ("democracy", ["vote", "people", "elect", "citizen"]), ("the difference between weather and climate", ["long", "short", "average", "pattern"]),
    ("how tides work", ["moon", "gravity", "gravitational"]), ("an index fund", ["fund", "market", "index", "diversif"]), ("the food chain", ["producer", "eat", "predator", "energy", "consum"]),
    ("evolution by natural selection", ["trait", "survive", "reproduc", "adapt", "select"]), ("a renewable energy source", ["solar", "wind", "renew", "replenish", "hydro"]),
    ("how a thermostat works", ["temperature", "sensor", "heat", "switch"]), ("a haiku", ["syllable", "5", "7", "three"]), ("the Doppler effect", ["frequency", "pitch", "wave", "moving"]),
    ("a budget", ["income", "expense", "spend", "money", "plan"]), ("recycling", ["material", "reuse", "waste", "new"]), ("the difference between a simile and a metaphor", ["like", "as", "compar"]),
    ("how antibiotics work", ["bacteri", "kill", "infection"]), ("a mortgage", ["loan", "home", "house", "property", "interest"]), ("the Renaissance", ["art", "europe", "revival", "rebirth", "century", "learning"]),
    ("what an algorithm is", ["step", "instruction", "procedure", "solve", "rule"]), ("what causes the seasons", ["tilt", "axis", "sun", "orbit"]), ("the role of the lungs", ["oxygen", "breath", "air", "carbon"]),
]
EXPLAIN_T = [
    "Explain {c} in {n} sentences.", "Explain {c} to a ten-year-old.", "In plain language, what is {c}?", "Give me a short explanation of {c}.",
    "Can you explain {c} in simple terms?", "I never really understood {c}. Could you explain it briefly?", "Briefly describe {c}.",
]
TERMS = [
    ("serendipity", ["chance", "fortunate", "luck", "accident", "unexpected", "discover"]), ("ephemeral", ["short", "brief", "fleeting", "lasting a", "temporary", "transient"]),
    ("ubiquitous", ["everywhere", "present", "common", "found"]), ("pragmatic", ["practical", "realistic", "sensible", "practice"]), ("benevolent", ["kind", "good", "generous", "well-meaning", "charit"]),
    ("a quorum", ["minimum", "number", "members", "meeting", "required"]), ("an algorithm", ["step", "instruction", "procedure", "rule"]), ("a catalyst", ["speed", "reaction", "accelerat", "cause", "change"]),
    ("a hypothesis", ["explanation", "test", "propos", "idea", "predict"]), ("collateral", ["loan", "secur", "asset", "pledge", "guarantee"]), ("a monopoly", ["one", "single", "control", "sole", "compet"]),
    ("a peninsula", ["water", "land", "surround", "sea", "extend"]), ("an idiom", ["phrase", "expression", "mean", "literal"]), ("a mentor", ["guide", "advis", "experienced", "teach", "support"]),
    ("nostalgia", ["past", "longing", "sentiment", "fond", "memor"]), ("a deficit", ["shortfall", "less", "lack", "spend", "exceed"]), ("equilibrium", ["balance", "stable", "equal", "steady"]),
    ("a synonym", ["same", "similar", "word", "meaning"]), ("a delta (in geography)", ["river", "mouth", "sediment", "sea", "triangle"]), ("an embargo", ["ban", "trade", "restrict", "prohibit"]),
    ("a quarantine", ["isolat", "separat", "disease", "spread", "infect"]), ("empathy", ["feel", "understand", "other", "share", "perspective"]),
    ("a tributary", ["river", "flow", "larger", "stream", "feed"]), ("a deadline", ["date", "time", "due", "limit", "complete"]), ("a prototype", ["first", "model", "early", "version", "test"]),
]
DEFINE_T = ["What does {t} mean?", "Define {t} in one or two sentences.", "Could you tell me what {t} is?", "Give me a clear definition of {t}.", "I keep seeing the term {t}. What does it refer to?"]
PAIRS = [
    ("weather", "climate"), ("a virus", "a bacterium"), ("a lake", "a pond"), ("empathy", "sympathy"), ("a stock", "a bond"), ("an alligator", "a crocodile"),
    ("baking soda", "baking powder"), ("affect", "effect"), ("a hurricane", "a tornado"), ("weight", "mass"), ("a frog", "a toad"), ("speed", "velocity"),
    ("a debit card", "a credit card"), ("a moth", "a butterfly"), ("an electron", "a proton"), ("who", "whom"), ("a comet", "an asteroid"), ("a crow", "a raven"),
    ("fruit", "vegetables"), ("TCP", "UDP"), ("a latte", "a cappuccino"), ("stalactites", "stalagmites"), ("it's", "its"), ("a cheetah", "a leopard"),
    ("an introvert", "an extrovert"), ("RAM", "storage"), ("a republic", "a monarchy"), ("sleet", "hail"), ("a recession", "a depression"), ("DNA", "RNA"),
]
COMPARE_T = ["What's the difference between {a} and {b}?", "How do {a} and {b} differ?", "Compare {a} and {b} briefly.", "Can you tell me how {a} differs from {b}?", "{a} versus {b}: what should I know?"]
REWRITE_SENT = [
    "We need to talk about the budget before Friday.", "The meeting has been moved to next Tuesday at ten.", "I think the new design looks a bit too busy.",
    "Thanks for sending the report, I will look at it tonight.", "Your order will arrive later than we promised.", "Could you please keep the noise down after nine?",
    "The library will be closed for repairs next week.", "I can't make it to dinner because my train is delayed.", "This software update fixes several known bugs.",
    "Please return the borrowed ladder by the weekend.", "We regret to inform you that the event is sold out.", "The soup was fine, but the service was slow.",
    "I'd like to propose a change to the schedule.", "Our team finished the project two days ahead of time.", "The park gate closes at sunset every day.",
    "It looks like rain this afternoon, so bring a jacket.", "I haven't had time to read your message yet.", "The new bus route stops right outside the market.",
]
TONES = ["formal", "friendly", "polite and warm", "concise", "enthusiastic", "calm and reassuring", "professional", "casual"]
REWRITE_T = ["Rewrite this sentence in a {tone} tone: \"{s}\"", "Make this sound more {tone}: \"{s}\"", "Please rephrase the following so it sounds {tone}:\n\n{s}", "Can you reword this in a {tone} way? \"{s}\""]
PARAS = [
    ("The city's old tram line, which opened in 1902, carried workers from the river district to the factories on the hill. After the war it was slowly replaced by buses, and by 1965 the last tram had run. Last year the council voted to restore a short section as a heritage line, funded by ticket sales and a small grant.", ["tram", "heritage", "1902", "council", "buses"]),
    ("Honeybees communicate the location of food through a movement called the waggle dance. The angle of the dance relative to vertical shows the direction of the flowers compared with the sun, and the length of the waggle shows the distance. Other bees in the hive follow the dancer and then fly out to the same spot.", ["bee", "dance", "food", "flower", "direction"]),
    ("A new study of urban green spaces found that people living within five minutes of a park reported lower stress and exercised more often. The effect was largest for older adults and for families with young children. The authors suggest that cities should plan small parks in every neighbourhood rather than one large park.", ["park", "stress", "study", "green", "neighbourhood"]),
    ("The volcano on the island had been quiet for nearly two centuries, which led many residents to forget it was active. In March, small tremors began, and scientists installed new sensors on the slopes. Within weeks, steam appeared at the summit, and the authorities issued an evacuation plan for the villages nearest the crater.", ["volcano", "tremor", "evacuat", "island", "sensor"]),
    ("Remote work has changed how small companies hire. Without the need for a shared office, firms can recruit from different cities and time zones. The trade-off is that new employees can find it harder to learn unwritten rules, so many teams now schedule regular video calls and yearly in-person meetings.", ["remote", "hire", "office", "team", "employee"]),
    ("Sourdough bread relies on a starter, a mixture of flour and water that collects wild yeast and bacteria. Feeding the starter regularly keeps it active. The bacteria produce acids that give the bread its tangy flavour, while the yeast produces gas that makes the dough rise slowly over several hours.", ["starter", "yeast", "sourdough", "flavour", "dough"]),
    ("The town library started a tool-lending scheme last spring. Residents can borrow drills, ladders and garden tools for a week with a library card. Within six months, more than eight hundred items had been lent, and the library now plans to add sewing machines and camping gear.", ["library", "tool", "borrow", "lend", "scheme"]),
    ("Coral reefs cover less than one percent of the ocean floor but support about a quarter of marine species. Rising sea temperatures cause corals to expel the algae that feed them, a process known as bleaching. If the water cools quickly enough the corals can recover, but repeated bleaching often kills them.", ["coral", "bleach", "reef", "temperature", "algae"]),
    ("When the storm knocked out power across the district, the community centre opened its doors as a warming shelter. Volunteers brought blankets and soup, and a local electrician charged phones from a generator. By Sunday evening power was restored, and more than two hundred people had passed through.", ["storm", "shelter", "volunteer", "power", "centre", "center"]),
    ("Electric buses are becoming common in mid-sized cities because they cost less to run than diesel buses, even though they are more expensive to buy. They are also quieter and produce no exhaust at street level. The main challenge is building enough charging points at depots so that the whole fleet is ready each morning.", ["electric", "bus", "charging", "diesel", "cost"]),
    ("The marathon course was changed this year to avoid the construction on Main Street. The new route follows the river path for the first ten kilometres and then loops through the old town. Organisers expect the finish times to be slightly slower because of the cobbled section near the end.", ["marathon", "route", "course", "river", "organis"]),
    ("A small bakery in the harbour district has started selling bread by weight rather than by the loaf. The owner says the change reduces waste, because customers can buy only what they need. Sales are up eight percent since the change, and the bakery now donates unsold loaves to a nearby shelter at closing time.", ["bakery", "bread", "waste", "weight", "sales"]),
    ("Sleep researchers say that teenagers naturally fall asleep later than children or adults because their body clocks shift during puberty. Schools that moved their start time by one hour reported fewer late arrivals and better attendance. Some parents worried that later finishes would affect sports and part-time jobs.", ["teen", "sleep", "school", "start", "later"]),
    ("The museum's new exhibit explains how maps were made before satellites. Visitors can handle surveying tools, trace a coastline with a sextant, and compare a hand-drawn chart with a modern image of the same bay. Guides say children especially enjoy the section on how sailors used stars to navigate.", ["map", "museum", "exhibit", "survey", "navigate"]),
    ("Many cities are replacing paved parking spaces with small gardens called parklets. Each parklet takes the space of one or two cars and offers seating and plants. Shop owners were sceptical at first, but several have reported more foot traffic and longer visits since the first parklets appeared.", ["parklet", "parking", "garden", "city", "shop"]),
    ("In the 1950s, researchers discovered that the daily rhythm of sleeping and waking is controlled by an internal clock that runs on roughly twenty-four hours, even in constant darkness. Light resets this clock each morning. Travellers who cross several time zones feel jet lag because their internal clock is out of step with local time.", ["clock", "sleep", "light", "jet lag", "rhythm", "time zone"]),
]
SUMMARY_T = [
    ("one", "Summarise this paragraph in one sentence:\n\n{p}"), ("one", "Give me a one-sentence summary of the following text.\n\n{p}"),
    ("two", "Summarise the text below in two sentences.\n\n{p}"), ("two", "Condense this into two sentences:\n\n{p}"),
    ("three_bullets", "Summarise this in three bullet points:\n\n{p}"), ("three_bullets", "Turn the passage below into exactly three bullet points.\n\n{p}"),
    ("short", "TL;DR of this, please:\n\n{p}"), ("short", "What is the main point of this paragraph? Keep it short.\n\n{p}"),
]
GOALS = [
    "sleeping better", "learning a new language", "saving money each month", "staying focused while studying", "preparing for a job interview", "cooking on a small budget",
    "starting to run", "keeping a houseplant alive", "writing clearer emails", "making new friends in a new city", "reducing food waste", "remembering names",
    "getting out of bed on cold mornings", "organising a small kitchen", "speaking in public", "taking better photos with a phone", "travelling light", "reading more books",
    "staying calm before an exam", "starting a vegetable garden", "learning to draw", "keeping a tidy desk", "being a good listener", "planning a weekend trip",
]
TIPS_T = ["Give me three tips for {g}.", "What are some practical tips for {g}?", "Any advice for {g}? Keep it short.", "I want to get better at {g}. Where should I start?", "Share a few quick ideas for {g}."]
CREATIVE = [
    ("Write a haiku about {x}.", "haiku"), ("Write a two-line poem about {x}.", "two_lines"), ("Suggest five names for {y}.", "five_items"),
    ("Give me a short, cheerful slogan for {y}.", "short"), ("Write a four-line rhyming poem about {x}.", "four_lines"), ("Describe {x} in one vivid sentence.", "one_sentence"),
]
XS = ["a quiet harbour at dawn", "autumn leaves", "a cat on a windowsill", "the first snow", "a busy train station", "a lighthouse", "morning coffee", "a library at night", "a field of sunflowers", "a rainy street"]
YS = ["a small bakery", "a neighbourhood bike repair shop", "a children's book club", "a houseplant delivery service", "a community garden", "a cosy tea shop", "a family-run bookshop", "a walking tour company"]
MCQ_T = [
    "{q}\n\nAnswer with just the letter of the correct option.", "Question: {q}\n\nReply with only the letter.", "{q}\n\nWhich option is correct? Give the letter first, then a one-sentence reason.",
    "Choose the right answer.\n\n{q}\n\nRespond with the letter only.", "{q}\n\nPick one letter.",
]
CHAT_ONLY = [
    "Hi! What's a good way to start the day?", "Can you suggest a name for my new sourdough starter?", "I have ten minutes. What's a quick stretch I can do at my desk?",
    "What should I cook tonight with rice, eggs and spinach?", "Is it better to study in the morning or at night?", "Give me a fun fact about the ocean.",
    "How do I politely say no to a meeting invite?", "What's a good icebreaker question for a team lunch?", "What are some good board games for four players?",
    "Recommend a way to remember the order of the planets.", "How can I make my morning commute less boring?", "What's the best way to learn from my mistakes?",
]
REFUSAL = re.compile(r"^\W*(i['’]m sorry|i am sorry|sorry|i can['’]?t|i cannot|i am unable|i['’]m unable|as an ai)", re.I)


def _sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]


def build_chat_prompt(seed: int) -> dict[str, Any]:
    rng = rng_for("chat", seed)
    sub = weighted(rng, [("explain", 1.3), ("define", 1.0), ("compare", 1.0), ("rewrite", 1.0), ("summary", 1.4), ("tips", 1.0), ("mcq", 1.2), ("creative", 0.7), ("chat", 0.5)])
    exp: dict[str, Any] = {"type": "chat", "sub": sub, "max_chars": 1800}
    if sub == "explain":
        c, kws = pick(rng, CONCEPTS)
        n = pick(rng, [2, 3, 3, 4])
        t = pick(rng, EXPLAIN_T)
        user = t.format(c=c, n=n)
        exp.update(any_of=kws, max_chars=1500)
        if "{n}" in t:
            exp["sentences"] = n
    elif sub == "define":
        t_, kws = pick(rng, TERMS)
        user = pick(rng, DEFINE_T).format(t=t_ if t_.startswith(("a ", "an ")) or len(t_.split()) > 1 else f"\"{t_}\"")
        exp.update(any_of=kws, max_chars=1200)
    elif sub == "compare":
        a, b = rng.sample(PAIRS, 1)[0]
        if rng.random() < 0.5:
            a, b = b, a
        user = pick(rng, COMPARE_T).format(a=a, b=b)
        key = lambda s: re.sub(r"^(a|an|the)\s+", "", s).lower()  # noqa: E731
        exp.update(all_of=[key(a), key(b)], max_chars=1800)
    elif sub == "rewrite":
        s = pick(rng, REWRITE_SENT)
        tone = pick(rng, TONES)
        user = pick(rng, REWRITE_T).format(tone=tone, s=s).replace(" in a " + tone, (" in an " if tone[0] in "aeiou" else " in a ") + tone)
        exp.update(original=s, max_chars=900)
    elif sub == "summary":
        p, kws = pick(rng, PARAS)
        shape, t = pick(rng, SUMMARY_T)
        user = t.format(p=p)
        exp.update(any_of=kws, shape=shape, max_chars=900, source=p)
    elif sub == "tips":
        user = pick(rng, TIPS_T).format(g=pick(rng, GOALS))
        exp.update(max_chars=1800)
    elif sub == "mcq":
        q, letter, text = knowledge.mcq(rng)
        user = pick(rng, MCQ_T).format(q=q)
        exp.update(letter=letter, answer_text=text, max_chars=500)
    elif sub == "creative":
        t, shape = pick(rng, CREATIVE)
        user = t.format(x=pick(rng, XS), y=pick(rng, YS))
        exp.update(shape=shape, max_chars=900)
    else:
        user = pick(rng, CHAT_ONLY)
        exp.update(max_chars=1500)
    return {
        "id": f"chat:{seed:06d}", "family": "chat", "kind": "chat", "seed": seed,
        "messages": with_system(pick_system(rng), user), "tools": None, "max_tokens": 700, "expect": exp,
    }


def check_chat(exp: dict[str, Any], text: str) -> tuple[bool, str]:
    t = text.strip()
    low = t.lower()
    if not t:
        return False, "empty"
    if REFUSAL.match(t):
        return False, "refusal"
    if len(t) > exp.get("max_chars", 1800):
        return False, "too long"
    if "```" in t:
        return False, "code fence"
    if EMOJI.search(t):
        return False, "emoji"
    sub = exp["sub"]
    if sub == "mcq":
        m = re.match(r"^\W*\(?([A-D])\b", t)
        if not m or m.group(1) != exp["letter"]:
            return False, "wrong letter"
        return True, ""
    if "any_of" in exp and not any(k in low for k in exp["any_of"]):
        return False, "missing keyword"
    if "all_of" in exp and not all(k in low for k in exp["all_of"]):
        return False, "missing term"
    if sub == "explain" and exp.get("sentences") and len(_sentences(t)) > exp["sentences"] + 1:
        return False, "too many sentences"
    if sub == "rewrite":
        if low.strip(" \"'.") == exp["original"].lower().strip(" \"'.") or len(t) < 0.4 * len(exp["original"]):
            return False, "not a rewrite"
        return True, ""
    shape = exp.get("shape")
    if sub == "summary":
        n = len(_sentences(t))
        bullets = [ln for ln in t.splitlines() if re.match(r"^\s*([-*•]|\d+[.)])\s+\S", ln)]
        if shape == "one" and n != 1:
            return False, "not one sentence"
        if shape == "two" and n != 2:
            return False, "not two sentences"
        if shape == "three_bullets" and len(bullets) != 3:
            return False, "not three bullets"
        if shape == "short" and len(t) > 450:
            return False, "not short"
        if len(t) >= len(exp["source"]):
            return False, "longer than source"
    if sub == "creative":
        lines = [ln for ln in t.splitlines() if ln.strip()]
        if shape == "haiku" and len(lines) != 3:
            return False, "not three lines"
        if shape == "two_lines" and len(lines) != 2:
            return False, "not two lines"
        if shape == "four_lines" and len(lines) != 4:
            return False, "not four lines"
        if shape == "one_sentence" and len(_sentences(t)) != 1:
            return False, "not one sentence"
        if shape == "five_items" and len([ln for ln in lines if re.match(r"^\s*([-*•]|\d+[.)])\s+\S", ln)]) != 5:
            return False, "not five items"
        if shape == "short" and len(t) > 160:
            return False, "not short"
    return True, ""
