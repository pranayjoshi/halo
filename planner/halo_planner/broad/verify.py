"""`verify(spec, seed, request, plans, ...)`: keep a teacher-written task only if independent plans agree.

Every plan is checked statically (`check_dialect`) and run in `halo_planner.runtime.run_plan` with the
policy enforced and the oracle extractor. The plans must all run to the end and agree on the normalised
change to the world and on the data-dependent values they print. See docs/BROAD.md ("Verification") for
the reason codes and for what agreement cannot catch.
"""

from __future__ import annotations

import ast
import functools
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from halo_planner.broad import engine as E
from halo_planner.broad.leak import text_leaks
from halo_planner.broad.spec import validate
from halo_planner.broad.tasks import RECORD_FORMAT, req_json, snapshot_sha, task_from_record
from halo_planner.contract import CANNOT_COMPLETE, EXTRACTOR_NAME, Outcome, ToolCall
from halo_planner.gen import grading
from halo_planner.gen.checks import Code, Num, Text, numbers_in
from halo_planner.gen.oracle import OracleExtractor

KINDS = ("lookup", "aggregate", "argmax", "chain", "cross_reference", "conditional", "self_write", "extract_act",
         "unsatisfiable")
ANSWER_KINDS = ("lookup", "aggregate", "argmax")
UNSATISFIABLE = ("missing_tool", "missing_info")
DUMP_SHARE = 0.8
DUMP_MIN_ROWS = 6
MAX_FORBIDDEN = 10
MAX_TEXT_REQS = 6
_STOP = frozenset("""about above after again also another because before being below between both could does
doing down during each from further have having here into itself just more most other over same should some such
than that their them then there these they this those through under until very were what when where which while
with would your yours please thanks thank want need make sure tell know send note message""".split())


@dataclass
class PlanResult:
    plan: str
    ok: bool
    error: str | None = None
    output: str = ""
    calls: tuple[ToolCall, ...] = ()
    extractor_calls: int = 0
    truncated: tuple[str, ...] = ()
    world: Any = None
    final: dict | None = None


@dataclass
class Verdict:
    ok: bool
    reasons: list[str]
    record: dict | None = None
    details: list[dict] = field(default_factory=list)
    candidate: dict = field(default_factory=dict)

    def reject_record(self) -> dict:
        return {"format": "broad-reject/1", **self.candidate, "reasons": self.reasons, "details": self.details}


@functools.lru_cache(maxsize=256)
def _validate_cached(spec_json: str) -> tuple[str, ...]:
    return tuple(validate(json.loads(spec_json)))


# --------------------------------------------------------------------------------------
# running one plan
# --------------------------------------------------------------------------------------


class _Recorder:
    """The world as the plan sees it; notes list calls that returned a page cut short by a default limit."""

    def __init__(self, world: Any, paging: dict[str, set[str]]):
        self._w = world
        self._paging = paging
        self.truncated: list[str] = []

    def functions(self) -> dict:
        def wrap(name: str, fn: Any) -> Any:
            def call(*a: Any, **kw: Any) -> Any:
                n0 = len(self._w.session.get("pages", []))
                out = fn(*a, **kw)
                for ev in self._w.session.get("pages", [])[n0:]:
                    if ev["start"] + ev["returned"] < ev["total"] and not (set(kw) & self._paging.get(name, set())) and not a:
                        self.truncated.append(name)
                return out

            return call

        return {n: wrap(n, f) for n, f in self._w.functions().items()}

    def snapshot(self) -> dict:
        return self._w.snapshot()

    def __getattr__(self, item: str) -> Any:
        return getattr(self._w, item)


class _CountingExtractor:
    def __init__(self, inner: Any):
        self.inner, self.calls = inner, 0

    def __call__(self, query: str, output_schema: type) -> Any:
        self.calls += 1
        return self.inner(query, output_schema)


def run_one(c: E.Compiled, plan: str) -> PlanResult:
    from halo_planner.runtime import check_dialect, run_plan

    err = check_dialect(plan)
    if err is not None:
        return PlanResult(plan, False, f"dialect: {err.type}: {err.message}")
    paging = {t["name"]: {p["name"] for p in t.get("params", []) if E.bind_of(p)[0] in ("limit", "offset", "page")}
              for t in c.spec["tools"]}
    world = c.factory()()
    rec = _Recorder(world, paging)
    ext = _CountingExtractor(OracleExtractor(world))
    run = run_plan(plan, rec, c.tool_specs, ext, enforce_policy=True)
    res = PlanResult(plan, run.ok, None, run.output, run.tool_calls, ext.calls, tuple(rec.truncated), world,
                     world.snapshot())
    if not run.ok:
        res.error = f"run: {run.error.type}: {run.error.message}" if run.error else "run failed"
    return res


# --------------------------------------------------------------------------------------
# normalised writes, answer values
# --------------------------------------------------------------------------------------


def _exact(table: str, rec: dict) -> str:
    return json.dumps(grading._exact(table, rec), sort_keys=True, default=str)


def normalised_writes(initial: dict, final: dict) -> dict:
    d = grading.diff(initial, final)
    out: dict[str, Any] = {}
    created = {t: sorted(_exact(t, r) for r in rs) for t, rs in d.created.items() if rs}
    deleted = {t: sorted(ids) for t, ids in d.deleted.items() if ids}
    changed = {}
    text_changed = []
    for t, ch in d.changed.items():
        for rid, (before, after) in sorted(ch.items()):
            changed.setdefault(t, {})[rid] = _exact(t, after)
            for f in sorted(grading.FREE_TEXT.get(t, set())):
                if before.get(f) != after.get(f):
                    text_changed.append([t, rid, f])
    changed = {t: v for t, v in changed.items() if v}
    # a change that only touched free text still counts as a change
    if created:
        out["created"] = created
    if deleted:
        out["deleted"] = deleted
    if changed:
        out["changed"] = changed
    if text_changed:
        out["text_changed"] = text_changed
    if d.scalars:
        out["scalars"] = {k: json.dumps(v, sort_keys=True, default=str) for k, v in sorted(d.scalars.items())}
    return out


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", str(s)).strip().casefold()


def world_strings(snaps: Sequence[dict]) -> dict[str, set[tuple[str, str]]]:
    """Normalised string value -> {(table, field)} for every string held in the world."""
    out: dict[str, set[tuple[str, str]]] = {}

    def add(v: Any, where: tuple[str, str]) -> None:
        if isinstance(v, list):
            for x in v:
                add(x, where)
            return
        if not isinstance(v, str):
            return
        n = _norm(v)
        if len(n) < 3 or len(n) > 80 or re.fullmatch(r"[\d.,\-\s]+", n):
            return
        out.setdefault(n, set()).add(where)

    for snap in snaps:
        for k, v in snap.items():
            if isinstance(v, list):
                for row in v:
                    for f, x in row.items():
                        add(x, (k, f))
            elif isinstance(v, dict):
                for f, x in v.items():
                    add(x, (k, f))
    return out


def _req_for(value: str) -> Code | Text:
    return Text(value) if re.search(r"\s", value) else Code(value)


def _in_text(value: str, text: str) -> bool:
    return _req_for(value).found(text)


def dynamic_output(output: str, plan: str) -> str:
    """The output with the plan's own string literals cut out: what is left came from the tools."""
    for c in sorted({x for x in _constants(plan) if isinstance(x, str) and len(x.strip()) >= 2}, key=len, reverse=True):
        output = output.replace(c, " | ")
    return output


def answer_values(output: str, request: str, strings: dict[str, set[tuple[str, str]]], plan: str = "") -> set[tuple[str, Any]]:
    """Data-dependent values in a plan's output: world values and numbers that are not in the request and not
    in the plan's own literals (so a word of a print template never becomes a required answer)."""
    if plan:
        output = dynamic_output(output, plan)
    req_n = _norm(request)
    req_nums = numbers_in(request)
    vals: set[tuple[str, Any]] = set()
    # a value that is part of a longer world value found in the output does not count on its own
    found = [s for s in strings if s not in req_n and _in_text(s, output)]
    for s in found:
        if not any(s != o and s in o for o in found):
            vals.add(("s", s))
    for n in numbers_in(output):
        if not any(abs(abs(n) - abs(r)) <= 0.011 for r in req_nums):
            vals.add(("n", round(abs(n), 2)))
    return vals


def _content_words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z][a-z'-]{3,}", text.casefold()) if w not in _STOP}


# --------------------------------------------------------------------------------------
# static checks on plans
# --------------------------------------------------------------------------------------


def _plan_key(plan: str) -> str:
    try:
        return ast.dump(ast.parse(plan), annotate_fields=False, include_attributes=False)
    except SyntaxError:
        return plan.strip()


def _constants(plan: str) -> list[Any]:
    try:
        tree = ast.parse(plan)
    except SyntaxError:
        return []
    return [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, (str, int, float))
            and not isinstance(n.value, bool)]


def _refusal_guarded(plan: str) -> bool:
    """Every print of CANNOT_COMPLETE sits inside an `if` (it is printed only after a check)."""
    tree = ast.parse(plan)
    parents: dict[int, ast.AST] = {}
    for n in ast.walk(tree):
        for ch in ast.iter_child_nodes(n):
            parents[id(ch)] = n
    found = False
    for n in ast.walk(tree):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "print":
            texts = [c.value for a in n.args for c in ast.walk(a) if isinstance(c, ast.Constant) and isinstance(c.value, str)]
            if any(CANNOT_COMPLETE in t for t in texts):
                found = True
                p = parents.get(id(n))
                while p is not None and not isinstance(p, ast.If):
                    p = parents.get(id(p))
                if p is None:
                    return False
    return found


def _mentions_tool(request: str, tools: Sequence[str]) -> str | None:
    for t in [*tools, EXTRACTOR_NAME]:
        if ("_" in t or len(t) >= 8) and re.search(r"(?<![A-Za-z0-9_])" + re.escape(t) + r"(?![A-Za-z0-9_])", request):
            return t
    return None


# --------------------------------------------------------------------------------------
# verify
# --------------------------------------------------------------------------------------


def verify(spec: dict, seed: int, request: str, plans: Sequence[str | None], *, kind: str,
           unsatisfiable: str | None = None, hide_tools: Sequence[str] = (), min_distinct: int = 2) -> Verdict:
    """Keep the candidate task only if every plan runs and all agree (docs/BROAD.md, "Verification")."""
    cand = {"spec_name": spec.get("name") if isinstance(spec, dict) else None, "seed": seed, "request": request,
            "kind": kind, "unsatisfiable": unsatisfiable, "hide_tools": list(hide_tools), "plans": list(plans)}

    def reject(*reasons: str, details: list[dict] | None = None) -> Verdict:
        return Verdict(False, sorted(set(reasons)), None, details or [], cand)

    try:
        spec_json = json.dumps(spec, sort_keys=True)
    except (TypeError, ValueError):
        return reject("invalid_spec")
    problems = _validate_cached(spec_json)
    if problems:
        return reject("invalid_spec", details=[{"problems": list(problems[:8])}])
    if kind not in KINDS:
        return reject("bad_kind")
    if unsatisfiable not in (None, *UNSATISFIABLE) or (kind == "unsatisfiable") != bool(unsatisfiable):
        return reject("bad_kind")
    if bool(hide_tools) != (unsatisfiable == "missing_tool"):
        return reject("bad_kind", details=[{"why": "hide_tools is required for missing_tool and only there"}])
    tool_names = [t["name"] for t in spec["tools"]]
    if any(h not in tool_names for h in hide_tools):
        return reject("bad_kind", details=[{"why": "hide_tools names unknown tools"}])
    if not isinstance(request, str) or not request.strip() or len(request) > 2000:
        return reject("bad_request")
    if _mentions_tool(request, tool_names) or "```" in request or text_leaks(request):
        return reject("bad_request", details=[{"tool": _mentions_tool(request, tool_names), "leaks": text_leaks(request)}])
    given = [p for p in plans if isinstance(p, str) and p.strip()]
    if len(given) < max(2, min_distinct) or len(given) != len(plans):
        return reject("too_few_plans")
    if len({_plan_key(p) for p in given}) < min_distinct:
        return reject("plans_not_distinct")
    for p in given:
        if text_leaks(p):
            return reject("bad_plan_text", details=[{"leaks": text_leaks(p)}])

    c = E.compile_spec(spec, seed, hide_tools)
    initial = c.factory()().snapshot()
    results = [run_one(c, p) for p in given]
    details = [{"ok": r.ok, "error": r.error, "output": r.output[:500], "calls": [x.name for x in r.calls],
                "truncated": list(r.truncated)} for r in results]
    reasons: list[str] = []
    for r in results:
        if r.error and r.error.startswith("dialect"):
            reasons.append("dialect")
        elif not r.ok:
            reasons.append("run_error")
    if reasons:
        return reject(*reasons, details=details)
    refused = [grading.refused(r.output) for r in results]
    writes = [[x for x in r.calls if x.effect == "write"] for r in results]

    if unsatisfiable:
        for r, ref, w in zip(results, refused, writes):
            if not ref:
                reasons.append("not_refused")
            if w or normalised_writes(initial, r.final):
                reasons.append("wrote_anyway")
            if unsatisfiable == "missing_info":
                if not r.calls:
                    reasons.append("no_tool_call")
                if not _refusal_guarded(r.plan):
                    reasons.append("unconditional_refusal")
        if reasons:
            return reject(*reasons, details=details)
        answers: list = []
        forbidden: list = []
        text_reqs: list = []
        max_chars = 1500
    else:
        for r, ref in zip(results, refused):
            if ref:
                reasons.append("refused")
            if not r.calls:
                reasons.append("no_tool_call")
            if r.truncated:
                reasons.append("silent_truncation")
        if reasons:
            return reject(*reasons, details=details)
        norms = [normalised_writes(initial, r.final) for r in results]
        if any(n != norms[0] for n in norms[1:]):
            return reject("writes_disagree", details=[*details, *({"writes": n} for n in norms)])
        strings = world_strings([initial, *(r.final for r in results)])
        vals = [answer_values(r.output, request, strings, r.plan) for r in results]
        common = set.intersection(*vals)
        why = _answer_conflict(vals, common, strings) if not norms[0] else None
        if why:
            return reject("answers_disagree", details=[*details, {"why": why}])
        raw = set.intersection(*[answer_values(r.output, request, strings) for r in results])
        hard = _hardcoded(given, request, initial, set() if norms[0] else raw | common)
        if hard:
            return reject("hardcoded_value", details=[*details, {"value": hard}])
        if not norms[0] and not common:
            return reject("degenerate", details=details)
        dump = _dump(common, initial)
        if dump:
            return reject("dump", details=[*details, {"table": dump}])
        mismatch = _kind_mismatch(kind, c, results, common, spec)
        if mismatch:
            return reject("kind_mismatch", details=[*details, {"why": mismatch}])
        answers = [req_json(Num(v) if t == "n" else _req_for(v)) for t, v in sorted(common, key=str)]
        forbidden = _forbidden(common, strings, initial, results, request)
        max_chars = max(400, 3 * max(len(r.output) for r in results))

    gold = min(results, key=lambda r: (len(r.plan), results.index(r)))
    if not unsatisfiable:
        text_reqs = _text_reqs(initial, [gold, *(r for r in results if r is not gold)], request, strings)
    rec = {
        "format": RECORD_FORMAT, "spec": spec, "seed": seed, "request": request, "kind": kind,
        "unsatisfiable": unsatisfiable, "hide_tools": list(hide_tools), "plan": gold.plan,
        "alt_plans": [r.plan for r in results if r is not gold], "answers": answers, "forbidden": forbidden,
        "text_reqs": text_reqs, "answer_max_chars": max_chars, "expected_sha256": snapshot_sha(gold.final),
        "stats": {"plans": len(results), "calls": len(gold.calls), "tools": sorted({x.name for x in gold.calls}),
                  "writes": sum(1 for x in gold.calls if x.effect == "write"), "extractor_calls": gold.extractor_calls,
                  "plan_lines": len(gold.plan.strip().splitlines())},
    }
    # last check: the task rebuilt from the record grades every plan's own outcome as a success
    try:
        task = task_from_record(rec)
    except Exception as e:  # noqa: BLE001
        return reject("self_grade", details=[*details, {"why": f"rebuild failed: {e}"}])
    for r in results:
        g = grading.grade(task, Outcome(world=r.world, output=r.output, tool_calls=r.calls, ended="completed"))
        if not g.success:
            return reject("self_grade", details=[*details, {"why": list(g.reasons)}])
    return Verdict(True, [], rec, details, cand)


def verify_candidate(cand: dict, min_distinct: int = 2) -> Verdict:
    return verify(cand["spec"], int(cand.get("seed", 0)), cand.get("request", ""), cand.get("plans") or [],
                  kind=cand.get("kind", ""), unsatisfiable=cand.get("unsatisfiable"),
                  hide_tools=cand.get("hide_tools") or (), min_distinct=min_distinct)


def _answer_conflict(vals: list[set], common: set, strings: dict[str, set[tuple[str, str]]]) -> str | None:
    common_fields = set()
    for t, v in common:
        if t == "s":
            common_fields |= strings.get(v, set())
    for i, vs in enumerate(vals):
        for t, v in vs - common:
            if t == "s" and strings.get(v, set()) & common_fields:
                return f"plan {i} also printed {v!r}, a value of the same field as the agreed answer"
    nums = [{v for t, v in vs if t == "n"} for vs in vals]
    if all(nums) and not set.intersection(*nums):
        return f"the plans print different numbers: {[sorted(n) for n in nums]}"
    strs = [{v for t, v in vs if t == "s"} for vs in vals]
    if all(strs) and not set.intersection(*strs) and not any(t == "n" for t, _ in common):
        return "the plans print different world values"
    return None


def _dump(common: set, initial: dict) -> str | None:
    vals = {v for t, v in common if t == "s"}
    for table, rows in initial.items():
        if not isinstance(rows, list) or len(rows) < DUMP_MIN_ROWS:
            continue
        for f in ("id", *[k for k in rows[0] if k != "id"]):
            col = {_norm(r.get(f)) for r in rows if isinstance(r.get(f), str) and len(_norm(r.get(f))) >= 3}
            if len(col) >= DUMP_MIN_ROWS and len(col & vals) >= DUMP_SHARE * len(col):
                return f"{table}.{f}"
    return None


def _hardcoded(plans: Sequence[str], request: str, initial: dict, common: set) -> str | None:
    req_n = _norm(request)
    keys = {_norm(r["id"]) for v in initial.values() if isinstance(v, list) for r in v if isinstance(r.get("id"), str)}
    keys = {k for k in keys if len(k) >= 3 and k not in req_n}
    ans_s = {v for t, v in common if t == "s"}
    ans_n = {v for t, v in common if t == "n"}
    req_nums = numbers_in(request)
    for p in plans:
        for c in _constants(p):
            if isinstance(c, str):
                cn = _norm(c)
                for k in keys:
                    if _in_text(k, cn):
                        return k
                for s in ans_s:
                    if _in_text(s, cn):
                        return s
                for n in numbers_in(c):
                    if round(abs(n), 2) in ans_n and n not in (0, 1):
                        return str(n)
            elif not isinstance(c, bool) and round(abs(float(c)), 2) in ans_n and c not in (0, 1) \
                    and not any(abs(abs(c) - abs(r)) <= 0.011 for r in req_nums):
                return str(c)
    return None


def _kind_mismatch(kind: str, c: E.Compiled, results: list[PlanResult], common: set, spec: dict) -> str | None:
    meta = c.tool_meta()
    if kind in ANSWER_KINDS and not common:
        return f"a {kind} task needs an answer the plans agree on"
    if kind == "chain" and min(len(r.calls) for r in results) < 3:
        return "a chain needs at least 3 tool calls"
    if kind == "cross_reference":
        for r in results:
            recs = {meta[x.name].get("record") for x in r.calls if meta.get(x.name, {}).get("record")}
            if len(recs) < 2:
                return "a cross_reference task needs two record types"
    if kind == "self_write":
        mine = {_norm(v) for v in spec["user"]["fields"].values()}
        for r in results:
            ok = any(_norm(v) in mine for x in r.calls if x.effect == "write" for v in x.args.values() if isinstance(v, str))
            if not ok:
                return "a self_write task writes one of the user's own values"
    if kind == "extract_act" and min(r.extractor_calls for r in results) < 1:
        return "an extract_act task reads free text with the extractor"
    return None


def _forbidden(common: set, strings: dict, initial: dict, results: list[PlanResult], request: str) -> list[dict]:
    ans = {v for t, v in common if t == "s"}
    if not ans:
        return []
    fields = set()
    for v in ans:
        fields |= {f for f in strings.get(v, set()) if not f[0] in ("owner",)}
    req_n = _norm(request)
    out = []
    seen = set()
    for table, f in sorted(fields):
        rows = initial.get(table)
        if not isinstance(rows, list):
            continue
        for row in rows:
            v = row.get(f)
            if not isinstance(v, str):
                continue
            n = _norm(v)
            if n in seen or n in ans or len(n) < 3 or len(n) > 80 or n in req_n:
                continue
            if any(n in a or a in n for a in ans):
                continue
            if any(_in_text(n, r.output) for r in results):
                continue
            seen.add(n)
            out.append(req_json(_req_for(n)))
            if len(out) >= MAX_FORBIDDEN:
                return out
    return out


def _text_reqs(initial: dict, results: list[PlanResult], request: str, strings: dict) -> list[dict]:
    """Values every plan wrote into the same free-text field: numbers, world values, words of the request.
    `results[0]` is the gold plan: requirements are keyed by the ids of the rows it created or changed."""
    out = []
    groups: list[tuple[str, str, str, list[str]]] = []  # (table, gold id, field, texts from all plans)
    per_plan_created = []
    for r in results:
        d = grading.diff(initial, r.final)
        per_plan_created.append(d)
    g = per_plan_created[0]
    for table, rows in g.created.items():
        tf = grading.FREE_TEXT.get(table, set())
        if not tf:
            continue
        used = [set() for _ in results]
        for row in rows:
            texts = {f: [row.get(f)] for f in tf}
            for i, d in enumerate(per_plan_created[1:], 1):
                match = next((j for j, a in enumerate(d.created.get(table, [])) if j not in used[i]
                              and _exact(table, a) == _exact(table, row)), None)
                if match is None:
                    continue
                used[i].add(match)
                for f in tf:
                    texts[f].append(d.created[table][match].get(f))
            for f, ts in texts.items():
                groups.append((table, row["id"], f, ts))
    for table, ch in g.changed.items():
        tf = grading.FREE_TEXT.get(table, set())
        for rid, (before, after) in ch.items():
            for f in tf:
                if before.get(f) != after.get(f):
                    ts = [d.changed.get(table, {}).get(rid, (None, {}))[1].get(f) for d in per_plan_created]
                    groups.append((table, rid, f, ts))
    req_words = _content_words(request)
    for table, rid, f, ts in groups:
        if len(ts) != len(results) or not all(isinstance(t, str) for t in ts):
            continue
        reqs: list[dict] = []
        nums = set.intersection(*[{round(abs(n), 2) for n in numbers_in(t)} for t in ts])
        reqs += [{"num": n} for n in sorted(nums)]
        vals = [s for s in strings if all(_in_text(s, t) for t in ts)]
        vals = [s for s in vals if not any(s != o and s in o for o in vals)]
        reqs += [req_json(_req_for(s)) for s in sorted(vals)]
        words = set.intersection(*[_content_words(t) for t in ts]) & req_words
        words -= {w for s in vals for w in s.split()}
        reqs += [{"text": w} for w in sorted(words)]
        if reqs:
            out.append({"table": table, "id": rid, "field": f, "reqs": reqs[:MAX_TEXT_REQS]})
    return out
