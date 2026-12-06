"""Instruction following with constraints that code can check.

A prompt is a short writing task plus one to three constraints (exact bullet or sentence counts, word limits,
required or forbidden words, casing, a required opening or ending, JSON with given keys, numbered steps, paragraph
counts, no commas, a title line, wrapping quotes). Constraints that cannot hold together are never combined.
`check_all` is the verifier used when selecting conversations.
"""

from __future__ import annotations

import json
import random
import re
from typing import Any

from halo_planner.general.common import join_and, pick, pick_system, rng_for, weighted, with_system

TOPICS = [
    "why people enjoy rainy afternoons", "how to keep a small balcony garden alive", "the first week at a new job",
    "a lighthouse at the edge of a stormy coast", "what makes a good neighbour", "how bread rises", "the history of the postage stamp",
    "choosing a first bicycle", "a visit to an old railway station", "why sleep matters for students", "how to plan a picnic",
    "the life of a village baker", "what a compass does", "a city that never sleeps", "learning to swim as an adult",
    "how earthquakes are measured", "the pleasure of a long walk", "a day in the life of a librarian", "how glaciers shape valleys",
    "organising a small birthday party", "why we dream", "the joy of second-hand bookshops", "how to prepare for a job interview",
    "a thunderstorm seen from a window", "keeping a budget on a student income", "what bees do in winter", "a market on a Sunday morning",
    "how satellites stay in orbit", "starting a community garden", "the story of tea", "how to write a good thank-you note",
    "a ferry crossing at dawn", "why cats knead blankets", "the basics of recycling at home", "how a bill becomes a law",
    "building a snowman", "a quiet cafe in the rain", "why the ocean is salty", "the first day of spring", "how to learn a new instrument",
    "what makes a good teacher", "a hot air balloon festival", "how vaccines train the immune system", "the habit of keeping a diary",
    "how to save water at home", "an old man teaching chess in the park", "the invention of the zipper", "a trip on a night train",
    "how a refrigerator keeps food cold", "making friends in a new city", "the role of pollinators", "why maps use north at the top",
    "preparing a school science project", "a lost umbrella", "how lighthouses guide ships", "the benefits of stretching in the morning",
    "an explorer's journal from a rainforest", "how to write a clear email", "why leaves change colour", "a street musician's evening",
    "how a bridge carries weight", "the art of making a good cup of coffee", "why we yawn", "a farmer's morning routine",
    "how to start running", "what happens during a solar eclipse", "the importance of reading aloud to children",
    "how to take care of a houseplant", "a boat trip along a river", "the origin of the alphabet", "why teamwork matters",
    "how to cook a simple pasta dinner", "a mountain hut in winter", "the benefits of volunteering", "how clouds form",
]
TASKS = [
    "Write a short text about {t}.", "Write a brief note to a friend about {t}.", "Explain {t} to a curious twelve-year-old.",
    "Give me an overview of {t}.", "Describe {t} for a community newsletter.", "Write a short reflection on {t}.",
    "Tell me about {t}.", "Compose a short piece on {t}.", "Write something about {t} for a school magazine.",
    "Draft a short introduction for a talk about {t}.", "Summarise what is interesting about {t}.", "Write something encouraging about {t}.",
    "I'm preparing a handout on {t}. Write the main text.", "Can you write about {t}?", "Please write a short article about {t}.",
]
INCLUDE = ["balance", "curious", "journey", "patience", "simple", "season", "careful", "bridge", "memory", "quiet", "steady", "garden", "window", "warm"]
FORBID = ["very", "really", "important", "also", "many", "good", "thing", "just", "always", "nice", "great", "lot"]
END_PHRASES = ["Hope this helps!", "That is all for now.", "Stay curious.", "Let me know if you need more.", "Thanks for reading.", "Until next time."]
START_PHRASES = ["Here is my take:", "In short,", "Let's begin.", "To start with,", "Good question."]
JSON_KEYS = [["title", "summary", "mood"], ["topic", "key_point"], ["headline", "details", "tone", "length"], ["name", "idea", "reason"], ["subject", "main_idea", "example"]]
TITLE_CASE_NOTE = "Capitalize the first letter of every word."


def _words(text: str) -> list[str]:
    return re.findall(r"[A-Za-z0-9']+", text)


def _sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]


# ---- constraint makers: rng -> (params, instruction text) ---------------------------------------------------


def m_bullets(rng):
    n = rng.randint(2, 6)
    return {"n": n}, pick(rng, [f"Use exactly {n} bullet points.", f"Format the answer as exactly {n} bullet points, no more and no fewer.",
                                f"Your answer must be a list of {n} bullet points (use - or * for each)."])


def m_sent_exact(rng):
    n = rng.randint(2, 5)
    return {"n": n}, pick(rng, [f"Use exactly {n} sentences.", f"Your response should contain exactly {n} sentences.", f"Write it in {n} sentences, exactly."])


def m_sent_max(rng):
    n = rng.randint(1, 3)
    return {"n": n}, pick(rng, [f"Use no more than {n} {'sentence' if n == 1 else 'sentences'}.", f"Keep it to at most {n} {'sentence' if n == 1 else 'sentences'}."])


def m_words_max(rng):
    n = rng.choice([30, 40, 50, 60, 80])
    return {"n": n}, pick(rng, [f"Keep it under {n} words.", f"Use at most {n} words.", f"Do not exceed {n} words."])


def m_words_min(rng):
    n = rng.choice([80, 100, 120, 150])
    return {"n": n}, pick(rng, [f"Use at least {n} words.", f"Your answer should be {n} words or longer.", f"Write no fewer than {n} words."])


def m_include(rng):
    ws = rng.sample(INCLUDE, 2)
    return {"words": ws}, pick(rng, [f"Include the words \"{ws[0]}\" and \"{ws[1]}\".", f"Make sure both \"{ws[0]}\" and \"{ws[1]}\" appear in your answer.",
                                    f"Use the words {ws[0]} and {ws[1]} somewhere in the text."])


def m_forbid(rng):
    ws = rng.sample(FORBID, 2)
    return {"words": ws}, pick(rng, [f"Do not use the words \"{ws[0]}\" or \"{ws[1]}\".", f"Avoid the words {ws[0]} and {ws[1]} entirely.",
                                    f"Never use the words \"{ws[0]}\" and \"{ws[1]}\"."])


def m_lower(rng):
    return {}, pick(rng, ["Write everything in lowercase letters, with no capital letters at all.", "Your entire response must be in lowercase.", "Use only lowercase letters."])


def m_upper(rng):
    return {}, pick(rng, ["Write your entire response in capital letters.", "Use ALL CAPS for the whole answer.", "Your response must be entirely in uppercase."])


def m_title(rng):
    return {}, pick(rng, ["Capitalize the first letter of every word.", "Write every word with a capital first letter.", "Use Title Case throughout: every word starts with a capital letter."])


def m_end(rng):
    p = pick(rng, END_PHRASES)
    return {"phrase": p}, pick(rng, [f"End your reply with the exact phrase \"{p}\"", f"Finish with the exact words: {p}", f"The very last words of your reply must be \"{p}\""])


def m_start(rng):
    p = pick(rng, START_PHRASES)
    return {"phrase": p}, pick(rng, [f"Begin your reply with \"{p}\"", f"Start with the exact words \"{p}\""])


def m_json(rng):
    keys = pick(rng, JSON_KEYS)
    return {"keys": keys}, pick(rng, [f"Reply with only a JSON object with exactly these keys: {join_and(keys)}. Use short string values and do not wrap it in a code block.",
                                     f"Respond in valid JSON, with the keys {join_and(keys)} and nothing else. No markdown, no extra text."])


def m_steps(rng):
    n = rng.randint(3, 6)
    return {"n": n}, pick(rng, [f"Present it as exactly {n} numbered steps (1., 2., and so on).", f"Give exactly {n} steps, numbered in order starting from 1.", f"Structure the answer as {n} numbered steps."])


def m_paras(rng):
    n = rng.randint(2, 4)
    return {"n": n}, pick(rng, [f"Write exactly {n} paragraphs, separated by a blank line.", f"Use {n} paragraphs with a blank line between them.", f"Split it into exactly {n} paragraphs (blank line between each)."])


def m_nocomma(rng):
    return {}, pick(rng, ["Do not use any commas.", "Avoid commas completely.", "The response must not contain a single comma."])


def m_question(rng):
    return {}, pick(rng, ["End with a question for the reader.", "The last sentence must be a question.", "Close your reply with a question."])


def m_quotes(rng):
    return {}, pick(rng, ["Wrap your entire response in double quotation marks.", "Put the whole answer inside double quotes."])


def m_titleline(rng):
    return {}, pick(rng, ["Start with a title wrapped in double angular brackets, such as <<a title>>.", "Give it a title on the first line in the form <<title>>."])


# ---- checkers: (params, response) -> bool -----------------------------------------------------------------


def c_bullets(p, r):
    lines = [ln for ln in r.splitlines() if re.match(r"^\s*([-*•])\s+\S", ln)]
    return len(lines) == p["n"]


def c_sent_exact(p, r):
    return len(_sentences(r)) == p["n"]


def c_sent_max(p, r):
    return 0 < len(_sentences(r)) <= p["n"]


def c_words_max(p, r):
    return 0 < len(_words(r)) <= p["n"]


def c_words_min(p, r):
    return len(_words(r)) >= p["n"]


def c_include(p, r):
    low = r.lower()
    return all(re.search(r"\b" + re.escape(w) + r"\b", low) for w in p["words"])


def c_forbid(p, r):
    low = r.lower()
    return not any(re.search(r"\b" + re.escape(w) + r"\b", low) for w in p["words"])


def c_lower(p, r):
    return r == r.lower() and any(c.isalpha() for c in r)


def c_upper(p, r):
    return r == r.upper() and any(c.isalpha() for c in r)


def c_title(p, r):
    """Every word starts with a capital, and the text is not simply upper case (acronyms are fine, a shouted text is not)."""
    toks = r.split()
    seen, shouted = 0, 0
    for t in toks:
        m = re.search(r"[A-Za-z]", t)
        if not m or re.match(r"^[^A-Za-z0-9]*\d", t):
            continue
        seen += 1
        if not m.group(0).isupper():
            return False
        letters = re.sub(r"[^A-Za-z]", "", t)
        if len(letters) >= 4 and letters.isupper():
            shouted += 1
    return seen > 0 and shouted <= 0.2 * seen


def c_end(p, r):
    return r.strip().endswith(p["phrase"])


def c_start(p, r):
    return r.strip().startswith(p["phrase"])


def c_json(p, r):
    try:
        v = json.loads(r.strip())
    except ValueError:
        return False
    return isinstance(v, dict) and set(v) == set(p["keys"]) and all(isinstance(x, (str, int, float)) and str(x).strip() for x in v.values())


def c_steps(p, r):
    nums = [int(m.group(1)) for ln in r.splitlines() if (m := re.match(r"^\s*(\d+)[.)]\s+\S", ln))]
    return nums == list(range(1, p["n"] + 1))


def c_paras(p, r):
    parts = [x for x in re.split(r"\n\s*\n", r.strip()) if x.strip()]
    return len(parts) == p["n"]


def c_nocomma(p, r):
    return "," not in r and bool(r.strip())


def c_question(p, r):
    return r.strip().endswith("?")


def c_quotes(p, r):
    s = r.strip()
    return len(s) > 2 and s[0] == '"' and s[-1] == '"'


def c_titleline(p, r):
    first = next((ln for ln in r.splitlines() if ln.strip()), "")
    return bool(re.match(r"^\s*<<[^<>\n]+>>\s*$", first))


KINDS: dict[str, tuple[Any, Any, float]] = {
    "bullets": (m_bullets, c_bullets, 1.2), "sentences_exact": (m_sent_exact, c_sent_exact, 1.0), "sentences_max": (m_sent_max, c_sent_max, 0.8),
    "words_max": (m_words_max, c_words_max, 1.1), "words_min": (m_words_min, c_words_min, 0.8), "include": (m_include, c_include, 1.2),
    "forbid": (m_forbid, c_forbid, 1.0), "lowercase": (m_lower, c_lower, 0.9), "uppercase": (m_upper, c_upper, 0.7), "title_case": (m_title, c_title, 0.6),
    "end_phrase": (m_end, c_end, 1.0), "start_phrase": (m_start, c_start, 0.5), "json": (m_json, c_json, 0.7), "steps": (m_steps, c_steps, 0.9),
    "paragraphs": (m_paras, c_paras, 0.8), "no_commas": (m_nocomma, c_nocomma, 0.8), "question_end": (m_question, c_question, 0.6),
    "wrap_quotes": (m_quotes, c_quotes, 0.4), "title_line": (m_titleline, c_titleline, 0.5),
}
CASE = {"lowercase", "uppercase", "title_case"}
STRUCT = {"bullets", "steps", "paragraphs", "sentences_exact", "sentences_max"}
LENGTH = {"words_max", "words_min"}
ENDS = {"end_phrase", "question_end", "wrap_quotes"}
STARTS = {"start_phrase", "title_line", "wrap_quotes"}
CASE_SENSITIVE = {"end_phrase", "start_phrase", "title_line"}  # wording with capitals


def compatible(a: str, b: str) -> bool:
    if a == b or "json" in (a, b):
        return False
    for group in (CASE, STRUCT, LENGTH, ENDS, STARTS):
        if a in group and b in group:
            return False
    if (a in CASE and b in CASE_SENSITIVE) or (b in CASE and a in CASE_SENSITIVE):
        return False
    if (a in LENGTH and b in {"sentences_exact", "sentences_max"}) or (b in LENGTH and a in {"sentences_exact", "sentences_max"}):
        return False
    if {a, b} & {"words_min"} and {a, b} & {"bullets", "steps"}:
        return False
    if {a, b} == {"question_end", "bullets"} or {a, b} == {"question_end", "steps"}:
        return False
    if {a, b} == {"no_commas", "end_phrase"}:
        return False  # the phrases contain no commas, but "Let me know if you need more." makes the pair needlessly fiddly
    if {a, b} == {"no_commas", "start_phrase"} or {a, b} == {"include", "forbid"}:
        return False
    if {a, b} == {"title_case", "words_min"} or {a, b} == {"title_case", "sentences_exact"}:
        return False
    if {a, b} & {"title_line"} and {a, b} & {"title_case", "uppercase", "lowercase"}:
        return False
    if {a, b} & {"wrap_quotes"} and {a, b} & {"bullets", "steps", "paragraphs", "title_line"}:
        return False
    return True


def sample_constraints(rng: random.Random) -> list[dict[str, Any]]:
    n = weighted(rng, [(1, 0.42), (2, 0.40), (3, 0.18)])
    kinds = list(KINDS)
    chosen: list[str] = []
    for _ in range(60):
        if len(chosen) == n:
            break
        k = weighted(rng, [(k, KINDS[k][2]) for k in kinds])
        if k == "json" and (chosen or n > 1):
            continue
        if all(compatible(k, c) for c in chosen):
            chosen.append(k)
    out = []
    for k in chosen:
        params, text = KINDS[k][0](rng)
        out.append({"kind": k, "params": params, "text": text})
    return out


def check_constraint(c: dict[str, Any], response: str) -> bool:
    return bool(KINDS[c["kind"]][1](c["params"], response))


def check_all(constraints: list[dict[str, Any]], response: str) -> tuple[bool, list[str]]:
    failed = [c["kind"] for c in constraints if not check_constraint(c, response)]
    return not failed, failed


def build_instruction_prompt(seed: int) -> dict[str, Any]:
    rng = rng_for("instructions", seed)
    topic, task = pick(rng, TOPICS), pick(rng, TASKS)
    cons = sample_constraints(rng)
    base = task.format(t=topic)
    texts = [c["text"] for c in cons]
    if any(c["kind"] == "json" for c in cons):
        base = pick(rng, ["Describe {t}.", "Give me a quick take on {t}.", "Summarise {t}."]).format(t=topic)
    style = rng.random()
    if style < 0.55:
        user = base + " " + " ".join(texts)
    elif style < 0.75:
        user = " ".join(texts) + " " + base
    elif style < 0.9 and len(texts) > 1:
        user = base + "\n\nRequirements:\n" + "\n".join(f"- {t}" for t in texts)
    else:
        user = base + "\n\n" + "\n".join(texts)
    return {
        "id": f"instructions:{seed:06d}", "family": "instructions", "kind": "instructions", "seed": seed,
        "messages": with_system(pick_system(rng), user), "tools": None, "max_tokens": 700,
        "expect": {"type": "instructions", "constraints": cons},
    }
