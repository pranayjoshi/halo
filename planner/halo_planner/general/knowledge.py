"""Small fact tables written for this project (nothing from MMLU or any dataset): open questions with answer
keywords, and four-option multiple-choice questions with a known letter."""

from __future__ import annotations

import random

from halo_planner.general.common import pick

CAPITALS = {
    "Peru": "Lima", "Kenya": "Nairobi", "Norway": "Oslo", "Vietnam": "Hanoi", "Portugal": "Lisbon", "Chile": "Santiago",
    "Egypt": "Cairo", "Canada": "Ottawa", "Australia": "Canberra", "Turkey": "Ankara", "Poland": "Warsaw",
    "Argentina": "Buenos Aires", "Thailand": "Bangkok", "Morocco": "Rabat", "Ireland": "Dublin", "Cuba": "Havana",
    "Finland": "Helsinki", "Ghana": "Accra", "Hungary": "Budapest", "Greece": "Athens", "Colombia": "Bogotá",
    "Nepal": "Kathmandu", "Switzerland": "Bern", "New Zealand": "Wellington", "Mongolia": "Ulaanbaatar",
    "Ethiopia": "Addis Ababa", "Austria": "Vienna", "Denmark": "Copenhagen", "Indonesia": "Jakarta", "Iceland": "Reykjavik",
}
ELEMENTS = {
    "gold": "Au", "silver": "Ag", "iron": "Fe", "sodium": "Na", "potassium": "K", "lead": "Pb", "copper": "Cu",
    "tin": "Sn", "mercury": "Hg", "helium": "He", "oxygen": "O", "nitrogen": "N", "carbon": "C", "calcium": "Ca",
    "zinc": "Zn", "neon": "Ne", "chlorine": "Cl", "magnesium": "Mg",
}
AUTHORS = {
    "Pride and Prejudice": "Jane Austen", "Things Fall Apart": "Chinua Achebe", "One Hundred Years of Solitude": "Gabriel García Márquez",
    "Frankenstein": "Mary Shelley", "The Bell Jar": "Sylvia Plath", "Beloved": "Toni Morrison", "Don Quixote": "Miguel de Cervantes",
    "Crime and Punishment": "Fyodor Dostoevsky", "Brave New World": "Aldous Huxley", "The Stranger": "Albert Camus",
    "Middlemarch": "George Eliot", "Wide Sargasso Sea": "Jean Rhys", "The Hobbit": "J. R. R. Tolkien", "Persuasion": "Jane Austen",
    "Mrs Dalloway": "Virginia Woolf", "Kokoro": "Natsume Soseki", "The Master and Margarita": "Mikhail Bulgakov",
}
# (question, answer, keywords that count as correct, plausible wrong answers)
SCIENCE = [
    ("What gas do plants absorb from the air for photosynthesis?", "carbon dioxide", ["carbon dioxide", "co2", "co₂"], ["oxygen", "nitrogen", "hydrogen"]),
    ("What is the closest star to Earth?", "the Sun", ["sun"], ["Proxima Centauri", "Sirius", "Polaris"]),
    ("Which planet has the most prominent ring system?", "Saturn", ["saturn"], ["Jupiter", "Neptune", "Mars"]),
    ("What is the boiling point of water at sea level in degrees Celsius?", "100", ["100"], ["90", "110", "212"]),
    ("What organ pumps blood around the human body?", "the heart", ["heart"], ["the liver", "the lungs", "the kidneys"]),
    ("What is the hardest natural substance?", "diamond", ["diamond"], ["quartz", "steel", "granite"]),
    ("How many sides does a hexagon have?", "six", ["six", "6"], ["five", "seven", "eight"]),
    ("Which blood cells carry oxygen?", "red blood cells", ["red blood", "erythrocyte"], ["white blood cells", "platelets", "plasma"]),
    ("What force pulls objects toward the centre of the Earth?", "gravity", ["gravity", "gravitational"], ["magnetism", "friction", "inertia"]),
    ("What is the largest ocean on Earth?", "the Pacific Ocean", ["pacific"], ["the Atlantic Ocean", "the Indian Ocean", "the Arctic Ocean"]),
    ("Which part of a plant absorbs water from the soil?", "the roots", ["root"], ["the leaves", "the stem", "the petals"]),
    ("What is the chemical formula of table salt?", "NaCl", ["nacl"], ["KCl", "CaCO3", "NaOH"]),
    ("Approximately how many days does the Moon take to orbit the Earth?", "about 27 to 29 days", ["27", "28", "29"], ["7", "14", "365"]),
    ("Which vitamin does skin make in sunlight?", "vitamin D", ["vitamin d"], ["vitamin C", "vitamin A", "vitamin B12"]),
    ("What is the process by which a liquid turns into a gas?", "evaporation", ["evaporat", "vaporiz", "vaporis", "boiling"], ["condensation", "sublimation", "freezing"]),
    ("Which metal is liquid at room temperature?", "mercury", ["mercury"], ["lead", "tin", "zinc"]),
    ("What do bees collect from flowers to make honey?", "nectar", ["nectar"], ["pollen only", "sap", "resin"]),
    ("What is the powerhouse of the cell commonly called?", "the mitochondrion", ["mitochondri"], ["the nucleus", "the ribosome", "the vacuole"]),
]
HISTORY = [
    ("Which ancient civilisation built Machu Picchu?", "the Inca", ["inca"], ["the Aztecs", "the Maya", "the Romans"]),
    ("In which year did the Berlin Wall fall?", "1989", ["1989"], ["1961", "1991", "1979"]),
    ("Who was the first woman to win a Nobel Prize?", "Marie Curie", ["curie"], ["Rosalind Franklin", "Ada Lovelace", "Florence Nightingale"]),
    ("Which empire was ruled from Constantinople for about a thousand years?", "the Byzantine Empire", ["byzantine", "eastern roman"], ["the Ottoman Empire", "the Persian Empire", "the Mongol Empire"]),
    ("Who wrote the play Hamlet?", "William Shakespeare", ["shakespeare"], ["Christopher Marlowe", "Ben Jonson", "Oscar Wilde"]),
    ("Which inventor is credited with the first practical telephone patent in 1876?", "Alexander Graham Bell", ["bell"], ["Thomas Edison", "Nikola Tesla", "Guglielmo Marconi"]),
    ("What was the name of the ship on which the Pilgrims sailed to America in 1620?", "the Mayflower", ["mayflower"], ["the Santa Maria", "the Endeavour", "the Beagle"]),
    ("Which river runs through Paris?", "the Seine", ["seine"], ["the Thames", "the Rhine", "the Danube"]),
]


def open_fact(rng: random.Random) -> tuple[str, list[str], str]:
    """(question, answer keywords, category)."""
    cat = pick(rng, ["capital", "capital", "element", "author", "science", "science", "history"])
    if cat == "capital":
        c = pick(rng, sorted(CAPITALS))
        q = pick(rng, [f"What is the capital of {c}?", f"Which city is the capital of {c}?", f"Name the capital city of {c}.", f"Quick question: what's the capital of {c}?"])
        return q, [CAPITALS[c].lower()], cat
    if cat == "element":
        e = pick(rng, sorted(ELEMENTS))
        q = pick(rng, [f"What is the chemical symbol for {e}?", f"Which symbol stands for {e} on the periodic table?", f"What's the periodic table symbol of {e}?"])
        return q, [ELEMENTS[e].lower()], cat
    if cat == "author":
        b = pick(rng, sorted(AUTHORS))
        q = pick(rng, [f"Who wrote {b}?", f"Who is the author of {b}?", f"Which author wrote the novel {b}?"])
        return q, [AUTHORS[b].split()[-1].lower()], cat
    table = SCIENCE if cat == "science" else HISTORY
    q, _, kws, _ = pick(rng, table)
    return q, kws, cat


def mcq(rng: random.Random) -> tuple[str, str, str]:
    """(question with four lettered options, correct letter, correct answer text)."""
    cat = pick(rng, ["capital", "element", "author", "science", "history"])
    if cat == "capital":
        c = pick(rng, sorted(CAPITALS))
        right = CAPITALS[c]
        wrong = rng.sample([v for v in CAPITALS.values() if v != right], 3)
        q = f"What is the capital of {c}?"
    elif cat == "element":
        e = pick(rng, sorted(ELEMENTS))
        right = ELEMENTS[e]
        wrong = rng.sample([v for v in ELEMENTS.values() if v != right], 3)
        q = f"Which symbol stands for {e} on the periodic table?"
    elif cat == "author":
        b = pick(rng, sorted(AUTHORS))
        right = AUTHORS[b]
        wrong = rng.sample(sorted({v for v in AUTHORS.values() if v != right}), 3)
        q = f"Who wrote {b}?"
    else:
        table = SCIENCE if cat == "science" else HISTORY
        q, right, _, wrong = pick(rng, table)
        wrong = list(wrong)
    opts = [right, *wrong]
    rng.shuffle(opts)
    letters = "ABCD"
    body = "\n".join(f"{letters[i]}. {o}" for i, o in enumerate(opts))
    return f"{q}\n{body}", letters[opts.index(right)], right
