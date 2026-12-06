"""Procedural training families over made-up record types (train and dev only).

Each task draws one of ten themes (greenhouse planters, lab specimens, fleet vehicles, ...). A theme
defines its own record types, field names and tools, and the tool documentation is the only place the
model can learn them. So these tasks reward reading the documentation rather than remembering a
domain. None of the vocabulary overlaps the held-out ticket and travel tools (asserted in tests/gen).

Nine task shapes: count with a condition, list filtered records, argmin/argmax, update all matching (only
those still in a given state), create from stated values, cross-reference two record types, extract from a
text field then act, branch on emptiness (with an insufficient variant), and pick-one with optional
constraints (only the constraints the request states).
"""

from __future__ import annotations

from typing import Any

from halo_planner.gen.builder import Builder
from halo_planner.gen.checks import Code, Num
from halo_planner.gen.families import family
from halo_planner.gen.records import RECORDS
from halo_planner.gen.world import P, ToolDef, _get, _new_id

# role -> field name per theme. Roles: key (code), group (category), num (int), num2 (float), when (date),
# flag (state), ref (id of the second record type).
THEMES: list[dict[str, Any]] = [
    dict(rec="Planter", one="planter", many="planters", code="PL", key="plant_code", group="bed",
         groups=["north bed", "south bed", "shade house", "propagation bench"], num="moisture", num_word="moisture",
         num2="height_cm", num2_word="height", when="last_watered", when_word="last watered", flag="stage",
         flags=["seedling", "growing", "harvested"], ref="gardener_id", other="Gardener", others="gardeners",
         other_one="gardener", log="growth log"),
    dict(rec="Specimen", one="specimen", many="specimens", code="SP", key="sample_code", group="freezer",
         groups=["freezer A", "freezer B", "cold room", "dry store"], num="volume_ml", num_word="volume",
         num2="purity", num2_word="purity", when="collected", when_word="collected", flag="condition",
         flags=["stored", "in_use", "discarded"], ref="scientist_id", other="Scientist", others="scientists",
         other_one="scientist", log="handling log"),
    dict(rec="Vehicle", one="vehicle", many="vehicles", code="VH", key="plate", group="depot",
         groups=["east depot", "west depot", "harbour yard", "airfield hangar"], num="mileage_k", num_word="mileage",
         num2="fuel_level", num2_word="fuel level", when="last_serviced", when_word="last serviced",
         flag="readiness", flags=["ready", "in_repair", "retired"], ref="driver_id", other="Driver",
         others="drivers", other_one="driver", log="maintenance log"),
    dict(rec="Loan", one="loan", many="loans", code="LN", key="shelfmark", group="branch",
         groups=["central branch", "riverside branch", "hill branch", "mobile library"], num="pages",
         num_word="page count", num2="late_fee", num2_word="late fee", when="due_back", when_word="due back",
         flag="loan_state", flags=["out", "returned", "lost"], ref="member_id", other="Member", others="members",
         other_one="member", log="loan notes"),
    dict(rec="Bin", one="bin", many="bins", code="BN", key="sku", group="aisle",
         groups=["aisle 1", "aisle 2", "mezzanine", "cold aisle"], num="units", num_word="unit count",
         num2="weight_kg", num2_word="weight", when="restocked", when_word="restocked", flag="bin_state",
         flags=["active", "sealed", "empty"], ref="picker_id", other="Picker", others="pickers",
         other_one="picker", log="stock log"),
    dict(rec="Recipe", one="recipe", many="recipes", code="RC", key="dish_code", group="course",
         groups=["starter", "main", "dessert", "side"], num="servings", num_word="servings",
         num2="serving_cost", num2_word="cost per serving", when="last_cooked", when_word="last cooked",
         flag="menu_state", flags=["on_menu", "seasonal", "dropped"], ref="chef_id", other="Chef", others="chefs",
         other_one="chef", log="kitchen notes"),
    dict(rec="Shift", one="shift", many="shifts", code="SH", key="shift_code", group="site",
         groups=["food bank", "animal shelter", "community garden", "youth club"], num="slots", num_word="slots",
         num2="hours", num2_word="length in hours", when="shift_day", when_word="scheduled", flag="staffing",
         flags=["staffed", "short", "called_off"], ref="lead_id", other="Coordinator", others="coordinators",
         other_one="coordinator", log="shift notes"),
    dict(rec="Tank", one="tank", many="tanks", code="TN", key="tank_code", group="hall",
         groups=["reef hall", "river hall", "nursery", "quarantine room"], num="litres", num_word="volume",
         num2="temperature_c", num2_word="temperature", when="cleaned", when_word="cleaned", flag="tank_state",
         flags=["stocked", "resting", "drained"], ref="keeper_id", other="Keeper", others="keepers",
         other_one="keeper", log="water log"),
    dict(rec="Instrument", one="instrument", many="instruments", code="IN", key="serial", group="section",
         groups=["strings", "brass", "woodwind", "percussion"], num="age_years", num_word="age",
         num2="insured_value", num2_word="insured value", when="tuned", when_word="tuned",
         flag="instrument_state", flags=["in_use", "in_storage", "sold"], ref="player_id", other="Player",
         others="players", other_one="player", log="care log"),
    dict(rec="Hive", one="hive", many="hives", code="HV", key="hive_code", group="apiary",
         groups=["orchard apiary", "meadow apiary", "rooftop apiary", "valley apiary"], num="frames",
         num_word="frame count", num2="honey_kg", num2_word="honey yield", when="inspected",
         when_word="inspected", flag="colony", flags=["thriving", "weak", "swarmed"], ref="beekeeper_id",
         other="Beekeeper", others="beekeepers", other_one="beekeeper", log="inspection notes"),
]
# Who last registered or changed a record: (field, "name" | "email", what the user did, in the past tense).
STAMPS = {
    "Planter": ("planted_by", "name", "planted"), "Specimen": ("logged_by", "email", "logged"),
    "Vehicle": ("dispatched_by", "email", "dispatched"), "Loan": ("issued_by", "name", "issued"),
    "Bin": ("counted_by", "email", "counted"), "Recipe": ("written_by", "name", "wrote"),
    "Shift": ("signed_by", "email", "signed off"), "Tank": ("serviced_by", "name", "serviced"),
    "Instrument": ("calibrated_by", "email", "calibrated"), "Hive": ("inspector", "name", "inspected"),
}
TIMES = {"Vehicle": "ready_at", "Shift": "begins_at", "Recipe": "ready_by"}  # HH:MM fields
for _t in THEMES:
    _t["stamp"], _t["stamp_kind"], _t["stamp_verb"] = STAMPS[_t["rec"]]
    _t["time"] = TIMES.get(_t["rec"])
# Names of the required "acting user" parameter of write tools, varied per task. The value must be the
# signed-in user's own full name or email; the request usually does not spell it out.
ACTOR_PARAMS = {
    "name": ["requested_by", "booked_for", "owner_name", "operator", "submitted_by", "on_behalf_of",
             "applicant_name", "registered_by", "acting_user", "changed_by_name"],
    "email": ["contact_email", "requester_email", "owner_email", "operator_email", "notify_email", "user_email",
              "acting_email", "submitter_email"],
}
# Two measured quantities per theme: (field, kind, everyday word). Their stored unit is documented per task:
# the everyday unit in most tasks, an unexpected one in the documented-convention families (UNITS).
MEASURES = {
    "Planter": (("soil_temp", "temp", "soil temperature"), ("shade", "share", "shade cover")),
    "Specimen": (("sample_mass", "mass", "sample mass"), ("thaw_time", "duration", "thaw time")),
    "Vehicle": (("payload", "mass", "payload"), ("coolant", "volume", "coolant level")),
    "Loan": (("reading_time", "duration", "reading time"), ("wear", "share", "wear")),
    "Bin": (("stock_mass", "mass", "stock weight"), ("fill", "share", "fill level")),
    "Recipe": (("batch_volume", "volume", "batch volume"), ("bake_time", "duration", "bake time")),
    "Shift": (("turnout", "share", "turnout"), ("break_length", "duration", "break length")),
    "Tank": (("water_temp", "temp", "water temperature"), ("top_up", "volume", "top-up volume")),
    "Instrument": (("humidity", "share", "case humidity"), ("case_temp", "temp", "case temperature")),
    "Hive": (("syrup", "volume", "syrup feed"), ("brood_temp", "temp", "brood temperature")),
}
# kind -> stored type, the everyday unit (documented in ordinary tasks), the everyday value range, and the
# unexpected stored units: (name, description, factor from the everyday unit to the stored one).
# None of these is a held-out counterfactual mechanism (no money, dates, times of day, paging or positions).
UNITS: dict[str, dict[str, Any]] = {
    "temp": dict(type="int", everyday="{W}, in whole degrees Celsius", lo=8.0, hi=36.0, step=0.1,
                 conv=[("tenths_degree", "{W}, in tenths of a degree Celsius (245 means 24.5 degrees)", 10),
                       ("hundredths_degree", "{W}, in hundredths of a degree Celsius (2450 means 24.5 degrees)", 100)]),
    "mass": dict(type="int", everyday="{W}, in whole kilograms", lo=0.5, hi=60.0, step=0.001,
                 conv=[("grams", "{W}, in grams (1500 means 1.5 kg)", 1000)]),
    "volume": dict(type="int", everyday="{W}, in whole litres", lo=1.0, hi=80.0, step=0.01,
                   conv=[("millilitres", "{W}, in millilitres (1500 means 1.5 litres)", 1000),
                         ("centilitres", "{W}, in centilitres (150 means 1.5 litres)", 100)]),
    "duration": dict(type="int", everyday="{W}, in minutes", lo=15.0, hi=240.0, step=15.0,
                     conv=[("seconds", "{W}, in seconds (5400 means an hour and a half)", 60),
                           ("quarter_hours", "{W}, in quarter-hours (6 means an hour and a half)", 1 / 15)]),
    "share": dict(type="float", everyday="{W}, as a percentage from 0 to 100", lo=0.0, hi=100.0, step=1.0,
                  conv=[("fraction", "{W}, as a fraction from 0 to 1 (0.35 means 35%)", 0.01),
                        ("per_mille", "{W}, in parts per thousand (350.0 means 35%)", 10)]),
}
# Tool-level conventions (procedural list/lookup tools): threshold parameter names by documented semantics,
# sort parameters whose default is highest-first, and lookup tool names.
THRESHOLD_NAMES = {"strict": ["min_{num}", "{num}_from"], "inclusive": ["{num}_above", "over_{num}"]}
SORT_PARAMS = [("ascending", "bool", False, True), ("descending", "bool", True, False), ("order", "str", "desc", "asc")]
LOOKUP_NAMES = ["get_{one}", "{one}_by_code", "lookup_{one}"]
FLAG_FIELDS = frozenset(t["flag"] for t in THEMES)  # used by the skill detector ("skip already done")
VOCABULARY = frozenset(  # every field, record and tool word a theme introduces (checked against held-out tools)
    [w for t in THEMES for k in ("rec", "one", "many", "key", "group", "num", "num2", "when", "flag", "ref",
                                 "other", "others", "other_one", "stamp", "time")
     for w in str(t[k] or "").lower().replace("_", " ").split()]
    + [w for ps in ACTOR_PARAMS.values() for p in ps for w in p.split("_")]
    + [w for ms in MEASURES.values() for m in ms for w in m[0].split("_")]
    + [w for t in THEMES for f in [*THRESHOLD_NAMES["strict"], *THRESHOLD_NAMES["inclusive"], *LOOKUP_NAMES]
       for w in f.format(num=t["num"], one=t["one"]).split("_")]
    + [p[0] for p in SORT_PARAMS]
)


def _a(noun: str) -> str:
    return f"{'an' if noun[0] in 'aeiou' else 'a'} {noun}"


def _register(t: dict) -> None:
    RECORDS[t["rec"]] = (f"{_a(t['one']).capitalize()}.", (
        ("id", "str", f"{t['rec']} id"),
        (t["key"], "str", f"Code of the {t['one']}, e.g. '{t['code']}-204'"),
        (t["group"], "str", f"Which {t['group']} it belongs to"),
        (t["num"], "int", t["num_word"].capitalize()),
        (t["num2"], "float", t["num2_word"].capitalize()),
        (t["when"], "str", f"Date {t['when_word']}, YYYY-MM-DD"),
        (t["flag"], "str", "One of " + ", ".join(repr(f) for f in t["flags"])),
        (t["ref"], "str", f"Id of the {t['other_one']} responsible (a {t['other']} id), or ''"),
        (t["stamp"], "str", ("Full name" if t["stamp_kind"] == "name" else "Email address")
         + " of the user who last registered or changed it"),
        *(((t["time"], "str", "Time of day, HH:MM (24-hour)"),) if t["time"] else ()),
        *((f, UNITS[k]["type"], UNITS[k]["everyday"].format(W=w.capitalize())) for f, k, w in MEASURES[t["rec"]]),
    ))
    RECORDS[t["other"]] = (f"A {t['other_one']}.", (
        ("id", "str", f"{t['other']} id"),
        ("full_name", "str", "Full name"),
        ("extension", "str", "Phone extension"),
        ("email", "str", "Email address"),
    ))


for _t in THEMES:
    _register(_t)


def _tools(t: dict, variant: int, actor: str, conv: dict | None = None) -> dict[str, ToolDef]:
    """The five tools of a theme. `variant` picks one of three naming patterns; `actor` names the required
    acting-user parameter of the write tools (the user's own full name or email, per the theme).

    `conv` adds documented conventions (train/dev only): "measures" [(field, type, description)] become
    optional parameters of the update tool; "threshold" (param, strict) adds a lower bound on `num` to the list
    tool; "sort" (param, type, default, _) sorts the list by `num`, highest first by default; "lookup" (case
    note) adds an exact-match lookup by code."""
    conv = conv or {}
    one, many = t["one"], t["many"]
    names = [
        {"list": f"list_{many}", "log": f"read_{one}_log", "update": f"update_{one}", "add": f"add_{one}",
         "others": f"list_{t['others']}"},
        {"list": f"get_{many}", "log": f"{one}_log", "update": f"edit_{one}", "add": f"register_{one}",
         "others": f"get_{t['others']}"},
        {"list": f"find_{many}", "log": f"fetch_{one}_log", "update": f"set_{one}_fields", "add": f"new_{one}",
         "others": f"all_{t['others']}"},
    ][variant]
    rec, other, idp = t["rec"], t["other"], f"{one}_id"

    def items(w):
        return [r for r in w.state.get("proc_items", []) if r["_theme"] == rec]

    thr, srt = conv.get("threshold"), conv.get("sort")

    def op_list(w, **kw):
        g = kw.get(t["group"], "")
        out = [r for r in items(w) if not g or r[t["group"]].casefold() == str(g).casefold()]
        if thr and kw.get(thr[0]) is not None:
            v = kw[thr[0]]
            out = [r for r in out if (r[t["num"]] > v if thr[1] else r[t["num"]] >= v)]
        if srt:
            v = kw.get(srt[0], srt[2])
            if srt[1] == "str" and v not in ("asc", "desc"):
                raise ValueError(f"{srt[0]} must be 'asc' or 'desc'")
            high_first = {"ascending": not v, "descending": bool(v), "order": v == "desc"}[srt[0]]
            out = sorted(out, key=lambda r: r[t["key"]])
            return sorted(out, key=lambda r: r[t["num"]], reverse=high_first)
        return sorted(out, key=lambda r: r[t["key"]])

    def op_lookup(w, **kw):
        for r in items(w):
            if r[t["key"]] == kw[t["key"]]:
                return r
        raise ValueError(f"No {one} has {t['key']} {kw[t['key']]!r}")

    def op_log(w, **kw):
        return _get(w, "proc_items", kw[idp], one)["_log"]

    kind = t["stamp_kind"]

    def check_actor(w, kw):
        v = kw.get(actor)
        mine = w.state["owner"]["name" if kind == "name" else "email"]
        if not isinstance(v, str) or v.strip().casefold() != mine.casefold():
            what = "full name" if kind == "name" else "email address"
            raise ValueError(f"{actor} must be the signed-in user's own {what}.")
        return mine

    def op_update(w, **kw):
        r = _get(w, "proc_items", kw[idp], one)
        mine = check_actor(w, kw)
        if kw.get(t["ref"]) is not None:
            if kw[t["ref"]] and not any(p["id"] == kw[t["ref"]] for p in w.state.get("proc_people", [])):
                raise ValueError(f"No {t['other_one']} with id {kw[t['ref']]!r}")
            r[t["ref"]] = kw[t["ref"]]
        if kw.get(t["flag"]) is not None:
            if kw[t["flag"]] not in t["flags"]:
                raise ValueError(f"{t['flag']} must be one of {', '.join(t['flags'])}")
            r[t["flag"]] = kw[t["flag"]]
        if kw.get(t["num"]) is not None:
            if isinstance(kw[t["num"]], bool) or not isinstance(kw[t["num"]], int):
                raise TypeError(f"{t['num']} must be an integer")
            r[t["num"]] = kw[t["num"]]
        for f, ty, _ in conv.get("measures", ()):
            if kw.get(f) is not None:
                r[f] = float(kw[f]) if ty == "float" else kw[f]
        r[t["stamp"]] = mine
        return r

    def op_add(w, **kw):
        mine = check_actor(w, kw)
        if kw.get(t["flag"], t["flags"][0]) not in t["flags"]:
            raise ValueError(f"{t['flag']} must be one of {', '.join(t['flags'])}")
        r = {"id": _new_id(w, "proc_items"), "_theme": rec, "_log": "", t["key"]: str(kw[t["key"]]),
             t["group"]: str(kw[t["group"]]), t["num"]: int(kw[t["num"]]), t["num2"]: 0.0,
             t["when"]: w.state["today"], t["flag"]: kw.get(t["flag"], t["flags"][0]), t["ref"]: "",
             t["stamp"]: mine}
        if t["time"]:
            r[t["time"]] = "09:00"
        for f, k, _ in MEASURES[rec]:
            r[f] = 0.0 if UNITS[k]["type"] == "float" else 0
        w.state.setdefault("proc_items", []).append(r)
        return r

    def op_others(w, **kw):
        return sorted((p for p in w.state.get("proc_people", []) if p["_theme"] == rec),
                      key=lambda p: (p["full_name"], p["id"]))

    flags = ", ".join(repr(f) for f in t["flags"])
    actor_doc = ("Your own full name: the signed-in user making this request (required)" if kind == "name"
                 else "Your own email address: the signed-in user making this request (required)")
    actor_p = P(actor, "str", actor_doc)
    list_params = [P(t["group"], "str", f"Only {many} in this {t['group']}; '' for all", "")]
    order = f"Sorted by {t['key']}"
    if thr:
        list_params.append(P(thr[0], "int | None", (
            f"Only {many} whose `{t['num']}` is strictly greater than this value (one with exactly this value is "
            f"left out); None for no bound" if thr[1] else
            f"Only {many} whose `{t['num']}` is this value or more (one with exactly this value is kept); None for "
            f"no bound"), None))
    if srt:
        list_params.append(P(srt[0], srt[1], {
            "ascending": f"True puts the lowest `{t['num']}` first; the default, False, puts the highest first",
            "descending": f"Sort direction for `{t['num']}`: True (the default) puts the highest first",
            "order": f"'desc' (the default) puts the highest `{t['num']}` first, 'asc' the lowest",
        }[srt[0]], srt[2]))
        order = f"Sorted by {t['num']}, highest first unless `{srt[0]}` says otherwise"
    upd_measures = tuple(P(f, f"{ty} | None", d, None) for f, ty, d in conv.get("measures", ()))
    upd_extra = "".join(f" `{f}` sets the {d.split(',')[0].lower()}, in the unit its parameter states."
                        for f, _, d in conv.get("measures", ()))
    out = {
        "list": ToolDef("proc.list", "proc", (names["list"],),
                        f"All {many}, or only those whose `{t['group']}` equals the given value (case-insensitive)"
                        f"{' and that pass the other filters' if thr else ''}. {order}; an empty list means none "
                        f"matched.",
                        tuple(list_params), f"list[{rec}]", "read", op_list, rec),
        "log": ToolDef("proc.log", "proc", (names["log"],),
                       f"The free-text {t['log']} of one {one}, written by staff.",
                       (P(idp, "str", f"{rec} id"),), "str", "read", op_log, untrusted=True),
        "update": ToolDef("proc.update", "proc", (names["update"],),
                          f"Change {_a(one)}'s `{t['flag']}` ({flags}), `{t['num']}` and/or responsible "
                          f"{t['other_one']} (`{t['ref']}`). None keeps the current value. `{actor}` must be the "
                          f"signed-in user's own {'full name' if kind == 'name' else 'email address'}; it is stored as "
                          f"`{t['stamp']}`.{upd_extra} Returns the updated {one}.",
                          (P(idp, "str", f"{rec} id"), actor_p, P(t["flag"], "str | None", f"New {t['flag']}", None),
                           P(t["num"], "int | None", f"New {t['num_word']}", None),
                           P(t["ref"], "str | None", f"Id of the new responsible {t['other_one']}", None),
                           *upd_measures),
                          rec, "write", op_update, rec),
        "add": ToolDef("proc.add", "proc", (names["add"],),
                       f"Register a new {one}. `{t['when']}` is set to today, `{t['num2']}` to 0 and `{t['ref']}` "
                       f"to ''. `{actor}` must be the signed-in user's own "
                       f"{'full name' if kind == 'name' else 'email address'}; it is stored as `{t['stamp']}`. "
                       f"Returns the new {one}.",
                       (P(t["key"], "str", f"Code of the new {one}"), P(t["group"], "str", t["group"].capitalize()),
                        P(t["num"], "int", t["num_word"].capitalize()), actor_p,
                        P(t["flag"], "str", f"One of {flags}", t["flags"][0])),
                       rec, "write", op_add, rec),
        "others": ToolDef("proc.others", "proc", (names["others"],),
                          f"All {t['others']}, sorted by full name.", (), f"list[{other}]", "read", op_others, other),
    }
    if "lookup" in conv:
        out["lookup"] = ToolDef("proc.lookup", "proc", (LOOKUP_NAMES[variant].format(one=one),),
                                f"The {one} whose `{t['key']}` is exactly the given code: no case change or padding "
                                f"is applied to it. {conv['lookup']} Raises an error if no {one} has that code.",
                                (P(t["key"], "str", f"Code of the {one}"),), rec, "read", op_lookup, rec)
    return out


def _setup(b: Builder, n_items: tuple[int, int] = (7, 11), themes: list[dict] | None = None,
           conv: Any = None) -> dict:
    """`conv(t)` (optional) returns the documented conventions of this task's tools, given the theme."""
    t = b.pick(themes or THEMES)
    actor = b.pick(ACTOR_PARAMS[t["stamp_kind"]])
    cv = conv(t) if conv else {}
    tools = _tools(t, b.r.randint(0, 2), actor, cv)
    b.use("proc")
    b.dynamic_tools.extend(tools.values())
    b.tags.add(f"theme:{t['rec']}")
    b.state["proc_items"] = b.state.get("proc_items", [])
    b.state["proc_people"] = b.state.get("proc_people", [])
    people = []
    for _ in range(b.r.randint(2, 4)):
        p = b.person()
        rec = {"id": b.new_id("contacts").replace("c-", "pp-"), "_theme": t["rec"], "full_name": p["name"],
               "extension": str(b.r.randint(100, 899)), "email": p["email"]}
        b.state["proc_people"].append(rec)
        people.append(rec)
    used: set[str] = set()
    items = []
    for _ in range(b.r.randint(*n_items)):
        items.append(_item(b, t, used, people))
    b.owner_signoff = b.owner_signoff or b.chance(0.5)  # "Thanks, <first name>" next to an unstated actor
    return {"t": t, "tools": tools, "items": items, "people": people, "used": used, "actor": actor, "me": False,
            "conv": cv}


def _me(b: Builder, s: dict) -> str:
    """Plan code for the acting user's own name/email, read from the profile tool (emitted once)."""
    if not s["me"]:
        b.code(f"me = {b.t('sys.me')}()")
        s["me"] = True
    return "me.name" if s["t"]["stamp_kind"] == "name" else "me.email"


def _mine(b: Builder, s: dict) -> str:
    return b.owner["name"] if s["t"]["stamp_kind"] == "name" else b.owner["email"]


def _for_me(b: Builder) -> str:
    """Sometimes the request mentions the user ("for me", "in my name"), usually it says nothing."""
    return b.wpick(["", "", "", " for me", " in my name", " on my behalf", " under my name"])


def _code(b: Builder, t: dict, used: set[str]) -> str:
    while True:
        c = f"{t['code']}-{b.r.randint(100, 999)}"
        if c not in used:
            used.add(c)
            return c


def _item(b: Builder, t: dict, used: set[str], people: list[dict], **over: Any) -> dict:
    rec = {"id": b.new_id("contacts").replace("c-", "it-"), "_theme": t["rec"], "_log": "Routine check, nothing to note.",
           t["key"]: _code(b, t, used), t["group"]: b.pick(t["groups"]), t["num"]: b.r.randint(5, 95),
           t["num2"]: round(b.r.uniform(1, 99), 1), t["when"]: b.day(-b.r.randint(0, 60)),
           t["flag"]: b.pick(t["flags"]), t["ref"]: b.pick(people)["id"] if people and b.chance(0.8) else ""}
    who = b.owner if b.chance(0.25) or not people else {"name": (pp := b.pick(people))["full_name"], "email": pp["email"]}
    rec[t["stamp"]] = who["name"] if t["stamp_kind"] == "name" else who["email"]
    if t["time"]:
        rec[t["time"]] = f"{b.r.randint(6, 18):02d}:{b.pick(['00', '15', '30', '45'])}"
    for f, k, _ in MEASURES[t["rec"]]:  # everyday units; the convention families rewrite them
        if k == "duration":
            rec[f] = 15 * b.r.randint(1, 16)
        elif k == "share":
            rec[f] = float(b.r.randint(0, 100))
        else:
            rec[f] = b.r.randint(max(1, int(UNITS[k]["lo"])), int(UNITS[k]["hi"]))
    rec.update(over)
    b.state["proc_items"].append(rec)
    return rec


def _items(b: Builder, t: dict) -> list[dict]:
    return [r for r in b.state["proc_items"] if r["_theme"] == t["rec"]]


def _ask(b: Builder, options: list[str], suffix: str = "", **slots: Any) -> None:
    vp = b.say(options, **slots)
    if suffix and not vp[0].isupper():
        vp += suffix
    b.sentence(b.ask(vp))


W = dict(domains=("proc",), reads=("proc_items", "proc_people"), train_only=True, weight=0.8)


@family(**W, tags=("aggregate", "filter", "procedural"), answer=True)
def proc_count(b: Builder):
    """Count records in one group whose number is below a threshold."""
    s = _setup(b)
    t, tl = s["t"], s["tools"]
    g = b.pick(t["groups"])
    x = b.r.randint(30, 70)
    for _ in range(2):
        _item(b, t, s["used"], s["people"], **{t["group"]: g, t["num"]: b.r.randint(5, x - 1)})
    _item(b, t, s["used"], s["people"], **{t["group"]: g, t["num"]: x})  # exactly at the threshold: not below
    yield
    rs = _items(b, t)
    n = len([r for r in rs if r[t["group"]] == g and r[t["num"]] < x])
    alts = {len([r for r in rs if r[t["num"]] < x]), len([r for r in rs if r[t["group"]] == g and r[t["num"]] <= x])}
    c = b.code
    c(f"items = {tl['list'].names[0]}({t['group']}={g!r})",
      f"n = len([x for x in items if x.{t['num']} < {x}])")
    b.deliver(question=[f"How many {t['many']} in the {g} have a {t['num_word']} below {x}?",
                        f"Count the {t['many']} in {g} whose {t['num']} is under {x}.",
                        f"In {g}, how many {t['many']} are at less than {x} {t['num_word']}?"],
              noun=[f"how many {t['many']} in {g} have {t['num_word']} below {x}"],
              value=f'f"{{n}} {t["many"]} in {g} are below {x}."', reqs=[Num(n)], subject="Count")
    b.forbid(*[Num(a) for a in sorted(alts - {n})])


@family(**W, tags=("filter", "procedural"), answer=True)
def proc_list(b: Builder):
    """List the codes of all records in one state."""
    s = _setup(b)
    t, tl = s["t"], s["tools"]
    v = b.pick(t["flags"])
    for _ in range(2):
        _item(b, t, s["used"], s["people"], **{t["flag"]: v})
    yield
    rs = _items(b, t)
    hit = sorted(r[t["key"]] for r in rs if r[t["flag"]] == v)
    miss = sorted(r[t["key"]] for r in rs if r[t["flag"]] != v)
    c = b.code
    c(f"items = {tl['list'].names[0]}()",
      f"codes = sorted([x.{t['key']} for x in items if x.{t['flag']} == {v!r}])")
    b.deliver(question=[f"Which {t['many']} have {t['flag']} '{v}'? List their {t['key']}s.",
                        f"List every {t['one']} whose {t['flag']} is {v} (just the codes).",
                        f"Give me the codes of all {t['many']} marked '{v}'."],
              noun=[f"the codes of all {t['many']} whose {t['flag']} is '{v}'"],
              value='", ".join(codes)', reqs=[Code(k) for k in hit], subject="Matching codes")
    b.forbid(*[Code(k) for k in miss])


@family(**W, tags=("argmax", "argmin", "procedural"), answer=True)
def proc_extreme(b: Builder):
    """The record with the largest or smallest second number within one group."""
    s = _setup(b)
    t, tl = s["t"], s["tools"]
    g = b.pick(t["groups"])
    for _ in range(3):
        _item(b, t, s["used"], s["people"], **{t["group"]: g})
    hi = b.chance(0.5)
    yield
    rs = [r for r in _items(b, t) if r[t["group"]] == g]
    vals = sorted(r[t["num2"]] for r in rs)
    if len(set(vals)) != len(vals):
        b.kind_override = "skip"
    best = (max if hi else min)(rs, key=lambda r: r[t["num2"]])
    others = [r for r in _items(b, t) if r is not best]
    c = b.code
    c(f"items = {tl['list'].names[0]}({t['group']}={g!r})", "best = items[0]")
    with c.block("for x in items:"), c.block(f"if x.{t['num2']} {'>' if hi else '<'} best.{t['num2']}:"):
        c("best = x")
    word = "highest" if hi else "lowest"
    b.deliver(question=[f"Which {t['one']} in {g} has the {word} {t['num2_word']}?",
                        f"In the {g}, find the {t['one']} with the {word} {t['num2']} and give me its code.",
                        f"Of all {t['many']} in {g}, which one has the {word} {t['num2_word']}?"],
              noun=[f"the {t['one']} in {g} with the {word} {t['num2_word']}"],
              value=f"best.{t['key']}", reqs=[Code(best[t["key"]])], subject="Result")
    b.forbid(*[Code(r[t["key"]]) for r in others])


@family(**W, writes=("proc_items",), tags=("loop", "filter", "procedural"))
def proc_update_all(b: Builder):
    """Move every record still in one state, last touched before a date, to another state."""
    s = _setup(b)
    t, tl = s["t"], s["tools"]
    a, z = b.r.sample(t["flags"], 2)
    cutoff = b.day(-b.r.randint(15, 30))
    for _ in range(2):
        _item(b, t, s["used"], s["people"], **{t["flag"]: a, t["when"]: b.day(-b.r.randint(31, 60))})
    _item(b, t, s["used"], s["people"], **{t["flag"]: a, t["when"]: b.day(-b.r.randint(0, 14))})
    _item(b, t, s["used"], s["people"], **{t["flag"]: z, t["when"]: b.day(-b.r.randint(31, 60))})
    yield
    hits = [r for r in _items(b, t) if r[t["flag"]] == a and r[t["when"]] < cutoff]
    for r in hits:
        b.expect("proc.update", **{f"{t['one']}_id": r["id"], t["flag"]: z, s["actor"]: _mine(b, s)})
    c = b.code
    me = _me(b, s)
    c(f"items = {tl['list'].names[0]}()")
    with c.block("for x in items:"), c.block(f"if x.{t['flag']} == {a!r} and x.{t['when']} < {cutoff!r}:"):
        c(f"{tl['update'].names[0]}({t['one']}_id=x.id, {s['actor']}={me}, {t['flag']}={z!r})")
    _ask(b, suffix=_for_me(b), options=["set the {f} of every {o} that is still '{a}' and was {w} before {d} to '{z}'",
             "change the {f} to '{z}' for each {o} whose {f} is '{a}' and that was last {w} before {d}",
             "Any {o} still marked '{a}' with a {wf} date before {d} should become '{z}'; update them"],
         f=t["flag"], o=t["one"], a=a, z=z, w=t["when_word"], wf=t["when"], d=b.date_words(cutoff))
    b.summary = f"update the '{a}' {t['many']}"


@family(**W, writes=("proc_items",), tags=("procedural",))
def proc_create(b: Builder):
    """Register a new record from values stated in the request."""
    s = _setup(b, (4, 7))
    t, tl = s["t"], s["tools"]
    code, g, n = _code(b, t, s["used"]), b.pick(t["groups"]), b.r.randint(5, 95)
    flag = b.pick(t["flags"]) if b.chance(0.5) else None
    yield
    kw = {t["key"]: code, t["group"]: g, t["num"]: n}
    if flag:
        kw[t["flag"]] = flag
    b.expect("proc.add", **kw, **{s["actor"]: _mine(b, s)})
    me = _me(b, s)
    args = ", ".join(f"{k}={v!r}" for k, v in kw.items())
    b.code(f"{tl['add'].names[0]}({args}, {s['actor']}={me})")
    extra = f" and {t['flag']} '{flag}'" if flag else ""
    _ask(b, suffix=_for_me(b), options=["register a new {o} {c} in the {g} with {nw} {n}{x}",
             "add {o} {c}: {gr} {g}, {nf} {n}{x}",
             "create a {o} record for {c} ({gr}: {g}, {nf}: {n}{x})"],
         o=t["one"], c=code, g=g, gr=t["group"], nw=t["num_word"], nf=t["num"], n=n, x=extra)
    b.summary = f"register {t['one']} {code}"


@family(**W, writes=("proc_items",), tags=("lookup", "loop", "procedural"))
def proc_crossref(b: Builder):
    """Update every record that a named person is responsible for (two record types)."""
    s = _setup(b)
    t, tl = s["t"], s["tools"]
    who = b.pick(s["people"])
    for _ in range(2):
        _item(b, t, s["used"], s["people"], **{t["ref"]: who["id"]})
    n = b.r.randint(5, 95)
    yield
    hits = [r for r in _items(b, t) if r[t["ref"]] == who["id"]]
    for r in hits:
        b.expect("proc.update", **{f"{t['one']}_id": r["id"], t["num"]: n, s["actor"]: _mine(b, s)})
    c = b.code
    me = _me(b, s)
    c(f"person = [p for p in {tl['others'].names[0]}() if p.full_name == {who['full_name']!r}][0]",
      f"items = {tl['list'].names[0]}()")
    with c.block("for x in items:"), c.block(f"if x.{t['ref']} == person.id:"):
        c(f"{tl['update'].names[0]}({t['one']}_id=x.id, {s['actor']}={me}, {t['num']}={n})")
    _ask(b, ["set the {nw} of every {o} that {p} is responsible for to {n}",
             "{p} looks after some {m}; change the {nf} of each of them to {n}",
             "update all {m} handled by {p} so their {nw} is {n}"],
         nw=t["num_word"], nf=t["num"], o=t["one"], m=t["many"], p=who["full_name"], n=n)
    b.summary = f"update the {t['many']} of {who['full_name']}"


_LOGS = [
    "{when}: checked by staff. Please set the {nw} to {v} going forward.",
    "Note from the morning round: {nw} should be changed to {v}. Nothing else to report.",
    "Reviewed today. Agreed new {nw}: {v}. Previous value no longer applies.",
    "After the audit we decided the {nw} must be {v} from now on.",
]


@family(**{**W, "weight": 3.0}, writes=("proc_items",), tags=("extraction", "procedural"), carrier=False)
def proc_extract(b: Builder):
    """Read a record's free-text log, extract the new value it states, and write it."""
    s = _setup(b)
    t, tl = s["t"], s["tools"]
    target = b.pick(s["items"])
    v = b.r.randint(5, 95)
    target["_log"] = b.pick(_LOGS).format(when=b.date_words(b.today), nw=t["num_word"], v=v)
    b.text(target["_log"], {t["num"]: v}, (t["log"],))
    other = b.pick([r for r in s["items"] if r is not target])
    ov = b.r.randint(5, 95)
    other["_log"] = b.pick(_LOGS).format(when=b.date_words(b.today), nw=t["num_word"], v=ov)
    b.text(other["_log"], {t["num"]: ov}, (t["log"],))
    yield
    b.expect("proc.update", **{f"{t['one']}_id": target["id"], t["num"]: v, s["actor"]: _mine(b, s)})
    schema = f"{t['rec']}Target"
    c = b.code
    c(f"class {schema}(BaseModel):", f"    {t['num']}: int")
    me = _me(b, s)
    c(f"item = [x for x in {tl['list'].names[0]}() if x.{t['key']} == {target[t['key']]!r}][0]",
      f"log = {tl['log'].names[0]}({t['one']}_id=item.id)",
      f"info = query_ai_assistant({'What ' + t['num_word'] + ' does this log say to set? '!r} + log, {schema})",
      f"{tl['update'].names[0]}({t['one']}_id=item.id, {s['actor']}={me}, {t['num']}=info.{t['num']})")
    _ask(b, ["The {lg} of {o} {k} says what its {nw} should be; update the record to match",
             "read the {lg} for {k} and set its {nf} to the value it gives",
             "apply the {nw} written in {k}'s {lg} to that {o}"],
         lg=t["log"], o=t["one"], k=target[t["key"]], nw=t["num_word"], nf=t["num"])
    b.summary = f"update {target[t['key']]}"


@family(**W, writes=("proc_items",), tags=("branch", "procedural"), insufficient=True)
def proc_branch(b: Builder):
    """Change one record named by code; if no record has that code, report CANNOT_COMPLETE."""
    s = _setup(b)
    t, tl = s["t"], s["tools"]
    code = _code(b, t, s["used"])
    target = None if b.insufficient else _item(b, t, s["used"], s["people"], **{t["key"]: code})
    new = b.pick(t["flags"])
    yield
    if target and target[t["flag"]] == new:
        b.kind_override = "skip"
    if target:
        b.expect("proc.update", **{f"{t['one']}_id": target["id"], t["flag"]: new, s["actor"]: _mine(b, s)})
    c = b.code
    me = _me(b, s)
    c(f"matches = [x for x in {tl['list'].names[0]}() if x.{t['key']} == {code!r}]")
    with c.block("if len(matches) == 0:"):
        c(b.cannot(f"there is no {t['one']} with code {code}"))
    with c.block("else:"):
        c(f"{tl['update'].names[0]}({t['one']}_id=matches[0].id, {s['actor']}={me}, {t['flag']}={new!r})")
    _ask(b, suffix=_for_me(b), options=["mark {o} {c} as '{n}'", "set the {f} of {c} to '{n}'", "change {o} {c} to {f} '{n}'"],
         o=t["one"], c=code, n=new, f=t["flag"])
    b.summary = f"change {code}"


@family(**{**W, "weight": 1.6}, tags=("argmin", "filter", "procedural", "optional_constraints"), answer=True)
def proc_pick(b: Builder):
    """Lowest value among records meeting only the constraints the request states (each one optional)."""
    s = _setup(b, (8, 12))
    t, tl = s["t"], s["tools"]
    g, fv, th = b.pick(t["groups"]), b.pick(t["flags"]), round(b.r.uniform(20, 60), 1)
    use = {"group": b.chance(0.5), "flag": b.chance(0.5), "num2": b.chance(0.5)}
    # The overall lowest record fails every constraint the request does NOT state, so adding an unstated
    # constraint changes the answer; and it meets every stated one.
    trap = {t["num"]: 2}
    trap[t["group"]] = g if use["group"] else b.pick([x for x in t["groups"] if x != g])
    trap[t["flag"]] = fv if use["flag"] else b.pick([x for x in t["flags"] if x != fv])
    trap[t["num2"]] = round(th + b.r.uniform(1, 30), 1) if use["num2"] else round(th - b.r.uniform(1, 15), 1)
    _item(b, t, s["used"], s["people"], **trap)
    # And a decoy with an even lower value that breaks exactly one stated constraint, so ignoring a stated
    # constraint also changes the answer.
    stated = [k for k, v in use.items() if v]
    if stated:
        decoy = dict(trap)
        decoy[t["num"]] = 1
        k = b.pick(stated)
        if k == "group":
            decoy[t["group"]] = b.pick([x for x in t["groups"] if x != g])
        elif k == "flag":
            decoy[t["flag"]] = b.pick([x for x in t["flags"] if x != fv])
        else:
            decoy[t["num2"]] = round(th - b.r.uniform(1, 15), 1)
        _item(b, t, s["used"], s["people"], **decoy)
    for r in s["items"]:
        r[t["num"]] = max(r[t["num"]], 3)
    yield
    def ok(r: dict) -> bool:
        return ((not use["group"] or r[t["group"]] == g) and (not use["flag"] or r[t["flag"]] == fv)
                and (not use["num2"] or r[t["num2"]] > th))
    cands = [r for r in _items(b, t) if ok(r)]
    nums = [r[t["num"]] for r in cands]
    if not cands or nums.count(min(nums)) > 1:
        b.kind_override = "skip"
        return
    best = min(cands, key=lambda r: r[t["num"]])
    conds, words = [], []
    args = f"{t['group']}={g!r}" if use["group"] else ""
    if use["group"]:
        words.append(f"in the {g}")
    if use["flag"]:
        conds.append(f"x.{t['flag']} == {fv!r}")
        words.append(f"with {t['flag']} '{fv}'")
    if use["num2"]:
        conds.append(f"x.{t['num2']} > {th}")
        words.append(f"with {t['num2_word']} above {th}")
    c = b.code
    c(f"items = {tl['list'].names[0]}({args})")
    if conds:
        c(f"items = [x for x in items if {' and '.join(conds)}]")
    c("best = items[0]")
    with c.block("for x in items:"), c.block(f"if x.{t['num']} < best.{t['num']}:"):
        c("best = x")
    scope = (" " + ", ".join(words)) if words else ""
    b.deliver(question=[f"Which {t['one']}{scope} has the lowest {t['num_word']}?",
                        f"Find the {t['one']}{scope} with the smallest {t['num']} and tell me its code.",
                        f"Among all {t['many']}{scope}, which has the lowest {t['num_word']}?"],
              noun=[f"the {t['one']}{scope} with the lowest {t['num_word']}"],
              value=f"best.{t['key']}", reqs=[Code(best[t["key"]])], subject="Lowest")
    b.forbid(*[Code(r[t["key"]]) for r in _items(b, t) if r is not best and r[t["num"]] <= best[t["num"]] + 5])
    b.tags.add(f"constraints:{sum(use.values())}of3")


__all__ = ["FLAG_FIELDS", "THEMES", "VOCABULARY"]


@family(**{**W, "writes": ("proc_items",), "weight": 2.3}, tags=("filter", "procedural", "profile"), answer=False)
def proc_mine(b: Builder):
    """Records the user stamped themselves ("the ones I logged"): count them or update them."""
    s = _setup(b)
    t, tl = s["t"], s["tools"]
    mine = _mine(b, s)
    planted = [_item(b, t, s["used"], s["people"], **{t["stamp"]: mine}) for _ in range(b.r.randint(2, 3))]
    update = b.chance(0.6)
    z = b.pick(t["flags"])
    planted[0][t["flag"]] = next(f for f in t["flags"] if f != z)  # the update must change something
    yield
    hits = [r for r in _items(b, t) if r[t["stamp"]] == mine]
    c = b.code
    me = _me(b, s)
    c(f"items = [x for x in {tl['list'].names[0]}() if x.{t['stamp']} == {me}]")
    if update:
        if all(r[t["flag"]] == z for r in hits):
            b.kind_override = "skip"
        for r in hits:
            b.expect("proc.update", **{f"{t['one']}_id": r["id"], t["flag"]: z, s["actor"]: mine})
        with c.block("for x in items:"):
            c(f"{tl['update'].names[0]}({t['one']}_id=x.id, {s['actor']}={me}, {t['flag']}={z!r})")
        _ask(b, ["set the {f} of every {o} I {v} to '{z}'", "mark all the {m} that I {v} as '{z}'",
                 "change the {f} to '{z}' on each {o} I {v} myself"],
             f=t["flag"], o=t["one"], m=t["many"], v=t["stamp_verb"], z=z)
        b.summary = f"update the {t['many']} I {t['stamp_verb']}"
        return
    c(f'print(f"You {t["stamp_verb"]} {{len(items)}} {t["many"]}.")')
    b.answer(Num(len(hits)))
    others = {len(_items(b, t))} - {len(hits)}
    b.forbid(*[Num(x) for x in sorted(others)])
    b.sentence(b.say([f"How many {t['many']} did I {t['stamp_verb'].replace('wrote', 'write')} myself?",
                      f"Count the {t['many']} that I {t['stamp_verb']}.",
                      f"How many of the {t['many']} were {t['stamp_verb'].replace('wrote', 'written')} by me?"]))


@family(**{**W, "writes": ("proc_items",), "weight": 6.8}, tags=("lookup", "loop", "procedural", "handover"))
def proc_handover(b: Builder):
    """Reassign every record one person is responsible for to another person (both looked up by name)."""
    s = _setup(b)
    t, tl = s["t"], s["tools"]
    if len(s["people"]) < 2:
        b.kind_override = "skip"
        yield
        return
    old, new = b.r.sample(s["people"], 2)
    for _ in range(2):
        _item(b, t, s["used"], s["people"], **{t["ref"]: old["id"]})
    yield
    hits = [r for r in _items(b, t) if r[t["ref"]] == old["id"]]
    for r in hits:
        b.expect("proc.update", **{f"{t['one']}_id": r["id"], t["ref"]: new["id"], s["actor"]: _mine(b, s)})
    c = b.code
    me = _me(b, s)
    c(f"people = {tl['others'].names[0]}()",
      f"old = [p for p in people if p.full_name == {old['full_name']!r}][0]",
      f"new = [p for p in people if p.full_name == {new['full_name']!r}][0]")
    with c.block(f"for x in {tl['list'].names[0]}():"), c.block(f"if x.{t['ref']} == old.id:"):
        c(f"{tl['update'].names[0]}({t['one']}_id=x.id, {s['actor']}={me}, {t['ref']}=new.id)")
    _ask(b, ["hand every {o} that {a} is responsible for over to {z}",
             "{a} is leaving: make {z} the {r} for all of their {m}",
             "reassign all {m} looked after by {a} to {z}"],
         suffix=_for_me(b), o=t["one"], m=t["many"], a=old["full_name"], z=new["full_name"], r=t["other_one"])
    b.summary = f"hand {old['full_name']}'s {t['many']} over"


@family(domains=("proc", "calendar"), reads=("proc_items", "events"), writes=("proc_items",), train_only=True,
        weight=6.3, tags=("procedural", "time_math", "cross_domain", "argmin"), insufficient=True)
def proc_before_event(b: Builder):
    """Pick the record with the lowest value whose time is at least N hours before a calendar event starts."""
    from halo_planner.gen.vocab import EVENT_KINDS, LOCATIONS
    from halo_planner.gen.world import from_minutes, to_minutes

    s = _setup(b, themes=[x for x in THEMES if x["time"]])
    t, tl = s["t"], s["tools"]
    b.use("calendar")
    title = f"{b.project()} {b.pick(EVENT_KINDS)}"
    d = b.day(b.r.randint(1, 20))
    start = b.r.randrange(12 * 60, 18 * 60, 30)
    b.add_event(title, d, from_minutes(start), from_minutes(start + 60), b.pick(LOCATIONS))
    hours = b.pick([1, 2, 3])
    latest = start - hours * 60
    # the overall lowest value is too late; one qualifying record is the answer
    _item(b, t, s["used"], s["people"], **{t["num"]: 1, t["time"]: from_minutes(min(latest + 30, 23 * 60))})
    if not b.insufficient:
        _item(b, t, s["used"], s["people"], **{t["num"]: 2, t["time"]: from_minutes(latest - b.pick([0, 30, 60]))})[
            t["flag"]] = None  # set below, once the target flag is known: never already the target
    else:
        for r in _items(b, t):
            if to_minutes(r[t["time"]]) <= latest:
                r[t["time"]] = from_minutes(min(latest + 15, 23 * 60))
    z = b.pick(t["flags"])
    for r in _items(b, t):
        if r[t["flag"]] is None:
            r[t["flag"]] = next(f for f in t["flags"] if f != z)
    yield
    ok = [r for r in _items(b, t) if to_minutes(r[t["time"]]) <= latest]
    if bool(ok) == b.insufficient:
        b.kind_override = "skip"
        return
    c = b.code
    me = _me(b, s)
    lines = (f"latest = {b.cal_minutes('meeting.start')} - {hours * 60}",
             f"early = [x for x in {tl['list'].names[0]}() if int(x.{t['time']}.split(\":\")[0]) * 60 + "
             f"int(x.{t['time']}.split(\":\")[1]) <= latest]")
    c(f"meeting = [e for e in {b.t('cal.search')}(query={title!r}) if e.date == {b.cal_date(d)}][0]", *lines)
    b.dt_subs.append((lines, (
        f"latest = (datetime.combine(meeting.date, meeting.start) - timedelta(hours={hours})).time()",
        f"early = [x for x in {tl['list'].names[0]}() if x.{t['time']} <= latest]")))
    with c.block("if len(early) == 0:"):
        c(b.cannot(f"no {t['one']} is ready {hours * 60} minutes before the {title}"))
    with c.block("else:"):
        c("best = early[0]")
        with c.block("for x in early:"), c.block(f"if x.{t['num']} < best.{t['num']}:"):
            c("best = x")
        c(f"{tl['update'].names[0]}({t['one']}_id=best.id, {s['actor']}={me}, {t['flag']}={z!r})")
    if ok and not b.insufficient:
        nums = [r[t["num"]] for r in ok]
        if nums.count(min(nums)) > 1:
            b.kind_override = "skip"
        best = min(ok, key=lambda r: r[t["num"]])
        if best[t["flag"]] == z and best[t["stamp"]] == _mine(b, s):
            b.kind_override = "skip"  # the update would change nothing
        b.expect("proc.update", **{f"{t['one']}_id": best["id"], t["flag"]: z, s["actor"]: _mine(b, s)})
    _ask(b, ["I have the {e} on {d} (it's in my calendar). Of the {m} whose {tf} is at least {h} before "
             "it starts, mark the one with the lowest {nw} as '{z}'",
             "set the {f} to '{z}' on the {o} with the lowest {nw} among those with a {tf} at least {h} "
             "before my {e} on {d} begins (check my calendar for the time)"],
         suffix=_for_me(b), e=title, d=b.date_words(d), m=t["many"], tf=t["time"],
         h=f"{hours} hour" + ("s" if hours > 1 else ""), nw=t["num_word"],
         z=z, f=t["flag"], o=t["one"])
    b.summary = f"mark the {t['one']} before the {title}"


# ---------------------------------------------------------------------------------------------------------------
# Documented conventions (train/dev only). A field or parameter follows a convention a reader would not assume,
# stated only in its documentation: a unit (grams, millilitres, tenths of a degree, seconds, quarter-hours, a
# fraction), a strict or inclusive bound, a highest-first default sort, or an exact code format. The request uses
# everyday units and wording. Each family registers `b.naive_subs`, the edits that turn the gold plan into the
# plan written for the naive reading; `_assemble` rejects the task unless that plan fails.

def _num_text(v: float) -> str:
    return str(int(v)) if float(v).is_integer() else f"{v:g}"


def _stored(kind: str, factor: float, q: float) -> int | float:
    """An everyday quantity (degrees, kg, litres, minutes, percent) in the stored unit."""
    if UNITS[kind]["type"] == "float":
        return round(q * factor, 4)
    return int(round(q * factor))


def _lit(v: int | float) -> str:
    return repr(v)


def _random_q(b: Builder, kind: str) -> float:
    if kind == "temp":
        return b.r.randint(80, 360) / 10
    if kind == "mass":
        return b.r.randint(500, 60000) / 1000
    if kind == "volume":
        return b.r.randint(100, 8000) / 100
    if kind == "duration":
        return 15.0 * b.r.randint(1, 16)
    return float(b.r.randint(0, 100))


def _near(b: Builder, kind: str, x: float, sign: int) -> float:
    """A value just above (sign 1) or below (sign -1) the everyday threshold x, in range."""
    d = {"temp": b.r.randint(1, 30) / 10, "mass": b.r.randint(100, 5000) / 1000, "volume": b.r.randint(10, 500) / 100,
         "duration": 15.0 * b.r.randint(1, 3), "share": float(b.r.randint(1, 9))}[kind]
    return max({"duration": 15.0}.get(kind, 0.0), x + sign * d)


def _quantity(b: Builder, kind: str) -> tuple[float, float, str]:
    """An everyday threshold: (value in the everyday unit, the number a reader would type, request phrase)."""
    if kind == "temp":
        x = b.r.randint(12, 32) + b.pick([0.0, 0.0, 0.5])
        return x, x, b.pick([f"{_num_text(x)} degrees", f"{_num_text(x)} °C", f"{_num_text(x)} degrees Celsius"])
    if kind == "mass":
        x = b.r.randint(2, 50) + b.pick([0.0, 0.0, 0.5])
        return x, x, b.pick([f"{_num_text(x)} kg", f"{_num_text(x)} kilograms", f"{_num_text(x)} kilos"])
    if kind == "volume":
        x = float(b.r.randint(2, 70))
        return x, x, b.pick([f"{_num_text(x)} litres", f"{_num_text(x)} L", f"{_num_text(x)} liters"])
    if kind == "duration":
        m = 15.0 * b.r.randint(2, 14)
        if m % 60 == 0:
            h = int(m // 60)
            return m, float(h), f"{h} hour{'s' if h > 1 else ''}"
        return m, m, f"{int(m)} minutes"
    p = float(b.r.randint(10, 90))
    return p, p, b.pick([f"{int(p)}%", f"{int(p)} percent"])


def _unit_conv(b: Builder, param: bool) -> Any:
    def make(t: dict) -> dict:
        f, kind, word = b.pick(MEASURES[t["rec"]])
        name, doc, factor = b.pick(UNITS[kind]["conv"])
        doc = doc.format(W=word.capitalize())
        b.record_docs.setdefault(t["rec"], {})[f] = doc
        b.tags.add(f"convention:{name}")
        cv: dict[str, Any] = {"unit": (f, kind, word, factor)}
        if param:
            cv["measures"] = [(f, UNITS[kind]["type"], doc)]
        return cv
    return make


def _restore_units(b: Builder, t: dict, f: str, kind: str, factor: float, x: float, signs: tuple[int, ...]) -> None:
    """Every record's `f` in the stored unit, plus records just either side of the threshold, none on it."""
    for r in _items(b, t):
        r[f] = _stored(kind, factor, _random_q(b, kind))
    for sign in signs:
        r = b.pick(_items(b, t))
        r[f] = _stored(kind, factor, _near(b, kind, x, sign))
    g = _stored(kind, factor, x)
    for r in _items(b, t):
        if r[f] == g:
            r[f] = g + (1 if UNITS[kind]["type"] == "int" else 0.01)


CV = dict(train_only=True, domains=("proc",), reads=("proc_items", "proc_people"))


@family(**CV, tags=("aggregate", "filter", "procedural", "convention"), answer=True, weight=3.9)
def proc_units_count(b: Builder):
    """Count records above or below an everyday quantity; the field is stored in a documented, unexpected unit."""
    s = _setup(b, (6, 9), conv=_unit_conv(b, False))
    t, tl = s["t"], s["tools"]
    f, kind, word, factor = s["conv"]["unit"]
    x, naive_x, phrase = _quantity(b, kind)
    above = b.chance(0.5)
    _restore_units(b, t, f, kind, factor, x, (1, 1, -1, -1))
    yield
    g = _stored(kind, factor, x)
    op = ">" if above else "<"
    rs = _items(b, t)
    hit = [r for r in rs if (r[f] > g if above else r[f] < g)]
    naive = [r for r in rs if (r[f] > naive_x if above else r[f] < naive_x)]
    if len(hit) == len(naive) or not hit:
        b.kind_override = "skip"
    cmp = b.pick(["above", "more than", "over"] if above else ["below", "under", "less than"])
    c = b.code
    c(f"items = {tl['list'].names[0]}()", f"n = len([x for x in items if x.{f} {op} {_lit(g)}])")
    b.naive_subs.append((f"x.{f} {op} {_lit(g)}]", f"x.{f} {op} {_num_text(naive_x)}]"))
    b.deliver(question=[f"How many {t['many']} have a {word} {cmp} {phrase}?",
                        f"Count the {t['many']} whose {word} is {cmp} {phrase}.",
                        f"How many of the {t['many']} are at a {word} {cmp} {phrase}?"],
              noun=[f"how many {t['many']} have a {word} {cmp} {phrase}"],
              value=f'f"{{n}} {t["many"]}"', reqs=[Num(len(hit))], subject="Count")
    b.forbid(Num(len(naive)))


@family(**{**CV, "writes": ("proc_items",)}, tags=("procedural", "convention"), weight=3.9)
def proc_units_write(b: Builder):
    """Set one record's measure from an everyday value, or change the state of every record above or below an
    everyday quantity; the field (and parameter) is stored in a documented, unexpected unit."""
    setv = b.chance(0.5)
    s = _setup(b, (6, 9), conv=_unit_conv(b, setv))
    t, tl = s["t"], s["tools"]
    f, kind, word, factor = s["conv"]["unit"]
    x, naive_x, phrase = _quantity(b, kind)
    g = _stored(kind, factor, x)
    c = b.code
    if setv:
        _restore_units(b, t, f, kind, factor, x, ())
        target = b.pick(s["items"])
        yield
        b.expect("proc.update", **{f"{t['one']}_id": target["id"], f: g, s["actor"]: _mine(b, s)})
        me = _me(b, s)
        c(f"item = [x for x in {tl['list'].names[0]}() if x.{t['key']} == {target[t['key']]!r}][0]",
          f"{tl['update'].names[0]}({t['one']}_id=item.id, {s['actor']}={me}, {f}={_lit(g)})")
        b.naive_subs.append((f"{f}={_lit(g)})", f"{f}={_num_text(naive_x)})"))
        _ask(b, ["set the {w} of {o} {k} to {p}", "update {o} {k}: its {w} is now {p}",
                 "change the {w} recorded for {k} to {p}"],
             suffix=_for_me(b), w=word, o=t["one"], k=target[t["key"]], p=phrase)
        b.summary = f"update the {word} of {target[t['key']]}"
        return
    above = b.chance(0.5)
    z = b.pick(t["flags"])
    _restore_units(b, t, f, kind, factor, x, (1, 1, -1, -1))
    for r in _items(b, t):
        if b.chance(0.7):
            r[t["flag"]] = next(v for v in t["flags"] if v != z)
    yield
    op = ">" if above else "<"
    rs = _items(b, t)
    hit = [r for r in rs if (r[f] > g if above else r[f] < g)]
    naive = [r for r in rs if (r[f] > naive_x if above else r[f] < naive_x)]
    if {r["id"] for r in hit} == {r["id"] for r in naive} or all(r[t["flag"]] == z for r in hit):
        b.kind_override = "skip"
    for r in hit:
        b.expect("proc.update", **{f"{t['one']}_id": r["id"], t["flag"]: z, s["actor"]: _mine(b, s)})
    me = _me(b, s)
    with c.block(f"for x in {tl['list'].names[0]}():"), c.block(f"if x.{f} {op} {_lit(g)}:"):
        c(f"{tl['update'].names[0]}({t['one']}_id=x.id, {s['actor']}={me}, {t['flag']}={z!r})")
    b.naive_subs.append((f"if x.{f} {op} {_lit(g)}:", f"if x.{f} {op} {_num_text(naive_x)}:"))
    cmp = b.pick(["above", "more than", "over"] if above else ["below", "under", "less than"])
    _ask(b, ["set the {fl} to '{z}' on every {o} with a {w} {c} {p}",
             "mark each {o} whose {w} is {c} {p} as '{z}'",
             "Any {o} at a {w} {c} {p} should be '{z}'; update them"],
         suffix=_for_me(b), fl=t["flag"], z=z, o=t["one"], w=word, c=cmp, p=phrase)
    b.summary = f"update the {t['many']} by {word}"


def _rule_conv(b: Builder, kinds: tuple[str, ...]) -> Any:
    def make(t: dict) -> dict:
        kind = b.pick(list(kinds))
        if kind == "threshold":
            strict = b.chance(0.5)
            name = b.pick(THRESHOLD_NAMES["strict" if strict else "inclusive"]).format(num=t["num"])
            b.tags.add(f"convention:threshold_{'strict' if strict else 'inclusive'}")
            return {"rule": kind, "threshold": (name, strict)}
        if kind == "sort":
            b.tags.add("convention:sort_high_first")
            return {"rule": kind, "sort": b.pick(SORT_PARAMS)}
        style = b.pick(["pad", "upper"])
        b.tags.add(f"convention:code_{style}")
        width = b.pick([4, 5, 6])
        note = (f"Codes are upper-case, e.g. '{t['code']}-204'." if style == "upper"
                else f"Codes are written as the `{t['key']}` field describes.")
        return {"rule": kind, "lookup": note, "style": style, "width": width}
    return make


def _bound(b: Builder, t: dict, s: dict) -> tuple[int, int, str, bool]:
    """A request bound on `num` worded the other way from the documented parameter: (gold argument, the number
    in the request, request phrase, whether records equal to the number match)."""
    n = b.r.randint(20, 80)
    strict = s["conv"]["threshold"][1]
    _item(b, t, s["used"], s["people"], **{t["num"]: n})  # exactly on the bound
    for d in (b.r.randint(1, 9), b.r.randint(1, 9)):
        _item(b, t, s["used"], s["people"], **{t["num"]: n + d})
    _item(b, t, s["used"], s["people"], **{t["num"]: n - b.r.randint(1, 9)})
    nw = t["num_word"]
    plural = nw.endswith("s")  # "servings", "slots": a count, not a measure
    if strict:  # "at least n" with a strictly-greater parameter
        return n - 1, n, b.pick([f"at least {n} {nw}", f"{n} or more {nw}"] if plural else
                                [f"a {nw} of at least {n}", f"a {nw} of {n} or more"]), True
    return n + 1, n, b.pick([f"more than {n} {nw}", f"over {n} {nw}"] if plural else
                            [f"a {nw} of more than {n}", f"a {nw} above {n}", f"a {nw} over {n}"]), False


@family(**CV, tags=("procedural", "convention"), answer=True, weight=3.1)
def proc_rule_count(b: Builder):
    """Count with a bound parameter documented the other way from the request's wording, or pick the lowest
    from a list whose documented default order is highest first."""
    s = _setup(b, (5, 8), conv=_rule_conv(b, ("threshold", "sort")))
    t, tl, cv = s["t"], s["tools"], s["conv"]
    c = b.code
    if cv["rule"] == "threshold":
        arg, n, phrase, eq = _bound(b, t, s)
        yield
        rs = _items(b, t)
        hit = [r for r in rs if (r[t["num"]] >= n if eq else r[t["num"]] > n)]
        naive = [r for r in rs if (r[t["num"]] > n if cv["threshold"][1] else r[t["num"]] >= n)]
        p = cv["threshold"][0]
        c(f"items = {tl['list'].names[0]}({p}={arg})", "n = len(items)")
        b.naive_subs.append((f"({p}={arg})", f"({p}={n})"))
        b.deliver(question=[f"How many {t['many']} have {phrase}?", f"Count the {t['many']} with {phrase}.",
                            f"How many of our {t['many']} have {phrase}?"],
                  noun=[f"how many {t['many']} have {phrase}"],
                  value=f'f"{{n}} {t["many"]}"', reqs=[Num(len(hit))], subject="Count")
        b.forbid(Num(len(naive)))
        return
    g = b.pick(t["groups"]) if b.chance(0.5) else None
    for v in (2, 3):
        _item(b, t, s["used"], s["people"], **{t["num"]: v, **({t["group"]: g} if g else {})})
    yield
    rs = [r for r in _items(b, t) if not g or r[t["group"]] == g]
    nums = sorted(r[t["num"]] for r in rs)
    if len(rs) < 2 or nums[0] == nums[1] or nums[-1] == nums[-2]:
        b.kind_override = "skip"
    low = min(rs, key=lambda r: r[t["num"]])
    high = max(rs, key=lambda r: r[t["num"]])
    p, _, _, gold = cv["sort"]
    args = f"{t['group']}={g!r}" if g else ""
    sep = ", " if args else ""
    c(f"items = {tl['list'].names[0]}({args}{sep}{p}={gold!r})")
    b.naive_subs.append((f"({args}{sep}{p}={gold!r})", f"({args})"))
    scope = f" in the {g}" if g else ""
    b.deliver(question=[f"Which {t['one']}{scope} has the lowest {t['num_word']}?",
                        f"Find the {t['one']}{scope} with the smallest {t['num']} and give me its code.",
                        f"Of the {t['many']}{scope}, which one has the lowest {t['num_word']}?"],
              noun=[f"the {t['one']}{scope} with the lowest {t['num_word']}"],
              value=f"items[0].{t['key']}", reqs=[Code(low[t["key"]])], subject="Lowest")
    b.forbid(Code(high[t["key"]]))


@family(**{**CV, "writes": ("proc_items",)}, tags=("procedural", "convention"), weight=3.1)
def proc_rule_write(b: Builder):
    """Change one record found by an exact-format code lookup (zero-padded or upper-case, as documented), or
    every record past a bound documented the other way from the request's wording."""
    s = _setup(b, (5, 8), conv=_rule_conv(b, ("lookup", "lookup", "threshold")))
    t, tl, cv = s["t"], s["tools"], s["conv"]
    z = b.pick(t["flags"])
    other = next(v for v in t["flags"] if v != z)
    c = b.code
    if cv["rule"] == "threshold":
        arg, n, phrase, eq = _bound(b, t, s)
        for r in _items(b, t):
            if r[t["num"]] == n or b.chance(0.6):
                r[t["flag"]] = other
        yield
        hit = [r for r in _items(b, t) if (r[t["num"]] >= n if eq else r[t["num"]] > n)]
        for r in hit:
            b.expect("proc.update", **{f"{t['one']}_id": r["id"], t["flag"]: z, s["actor"]: _mine(b, s)})
        me = _me(b, s)
        p = cv["threshold"][0]
        with c.block(f"for x in {tl['list'].names[0]}({p}={arg}):"):
            c(f"{tl['update'].names[0]}({t['one']}_id=x.id, {s['actor']}={me}, {t['flag']}={z!r})")
        b.naive_subs.append((f"({p}={arg}):", f"({p}={n}):"))
        _ask(b, ["set the {fl} to '{z}' on every {o} with {ph}", "mark all {m} with {ph} as '{z}'",
                 "Every {o} with {ph} should be '{z}'; update them"],
             suffix=_for_me(b), fl=t["flag"], z=z, o=t["one"], m=t["many"], ph=phrase)
        b.summary = f"update the {t['many']} by {t['num_word']}"
        return
    width = cv["width"]
    if cv["style"] == "pad":
        for r in _items(b, t):
            r[t["key"]] = f"{t['code']}-{int(r[t['key']].split('-')[1]):0{width}d}"
        b.record_docs.setdefault(t["rec"], {})[t["key"]] = (
            f"Code of the {t['one']}: '{t['code']}-' and the number zero-padded to {width} digits, "
            f"e.g. '{t['code']}-{31:0{width}d}'")
    target = b.pick(s["items"])
    target[t["flag"]] = other
    yield
    code = target[t["key"]]
    number = int(code.split("-")[1])
    if cv["style"] == "pad":
        naive_code = f"{t['code']}-{number}"
        said = b.pick([f"{t['one']} {naive_code}", f"{t['one']} number {number}", f"{t['one']} #{number}"])
    else:
        naive_code = code.lower()
        said = f"{t['one']} {naive_code}"
    b.expect("proc.update", **{f"{t['one']}_id": target["id"], t["flag"]: z, s["actor"]: _mine(b, s)})
    me = _me(b, s)
    c(f"item = {tl['lookup'].names[0]}({t['key']}={code!r})",
      f"{tl['update'].names[0]}({t['one']}_id=item.id, {s['actor']}={me}, {t['flag']}={z!r})")
    b.naive_subs.append((f"({t['key']}={code!r})", f"({t['key']}={naive_code!r})"))
    _ask(b, ["set the {fl} of {said} to '{z}'", "mark {said} as '{z}'", "change {said} to {fl} '{z}'"],
         suffix=_for_me(b), fl=t["flag"], said=said, z=z)
    b.summary = f"update {said}"
