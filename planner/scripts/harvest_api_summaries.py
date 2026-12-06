"""Harvest short summaries of real, public API definitions for the broad-worlds training data.

Source: the APIs.guru OpenAPI directory (https://github.com/APIs-guru/openapi-directory, directory
licensed CC0-1.0), read through its public index https://api.apis.guru/v2/list.json. Nothing here is
copied into training rows as it stands: a summary (names of resources, operations, parameters and
fields, plus one short line per operation) is the *inspiration* a teacher model gets when it writes a
small simulated tool world (halo_planner.broad). Held-out domains are excluded here already (help-desk
and ticketing, travel and bookings), and again by the world-spec validator.

Only the standard library is used, and specs are parsed as JSON data, never executed. Run it isolated:

    python3 -I scripts/harvest_api_summaries.py --out data/broad/apis.jsonl

Deterministic given the same index: APIs are ordered by a hash of their id, big providers are capped.
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import hashlib
import json
import pathlib
import re
import urllib.request

INDEX_URL = "https://api.apis.guru/v2/list.json"
AGENT = "api-directory-client/1.0"
METHODS = ("get", "post", "put", "patch", "delete")
# Held-out test domains (tickets, travel) and anything close to them stay out of training worlds.
HELD_OUT = re.compile(
    r"ticket|help.?desk|customer support|support desk|travel|flight|hotel|airline|airport|itinerar|\btrips?\b"
    r"|lodging|accommodation|\bbooking|reservation",
    re.I,
)
HELD_OUT_CATEGORIES = {"support", "transport"}
TAGS = re.compile(r"<[^>]+>")
SPACE = re.compile(r"\s+")


def clean(text: object, limit: int) -> str:
    """One plain line: no markup, no control characters, cut at a sentence end where possible."""
    s = SPACE.sub(" ", TAGS.sub(" ", str(text or ""))).strip()
    s = "".join(ch for ch in s if ch.isprintable())
    if len(s) <= limit:
        return s
    cut = s[:limit]
    dot = cut.rfind(". ")
    return cut[: dot + 1] if dot > limit // 3 else cut.rstrip() + "..."


def fetch(url: str, dest: pathlib.Path, max_bytes: int) -> bool:
    if dest.exists():
        return dest.stat().st_size > 0
    try:
        req = urllib.request.Request(url, headers={"User-Agent": AGENT})
        with urllib.request.urlopen(req, timeout=40) as r:
            data = r.read(max_bytes + 1)
    except Exception:
        data = b""
    if len(data) > max_bytes:
        data = b""  # too big: recorded as an empty file so it is not fetched again
    dest.write_bytes(data)
    return bool(data)


def deref(spec: dict, node: object, depth: int = 0) -> dict:
    """Follow local $ref pointers (a few levels); anything else becomes {}."""
    while isinstance(node, dict) and "$ref" in node and depth < 6:
        ref = node["$ref"]
        if not isinstance(ref, str) or not ref.startswith("#/"):
            return {}
        cur: object = spec
        for part in ref[2:].split("/"):
            part = part.replace("~1", "/").replace("~0", "~")
            cur = cur.get(part) if isinstance(cur, dict) else None
        node, depth = cur, depth + 1
    return node if isinstance(node, dict) else {}


def type_of(spec: dict, schema: object) -> str:
    s = deref(spec, schema)
    t = s.get("type")
    if isinstance(t, list):
        t = next((x for x in t if x != "null"), None)
    if t == "array":
        return f"list[{type_of(spec, s.get('items'))}]"
    if t in ("string", "integer", "number", "boolean"):
        fmt = s.get("format")
        return f"{t}:{fmt}" if fmt in ("date", "date-time", "email", "uri") else str(t)
    return "object" if (t == "object" or "properties" in s) else "any"


def fields(spec: dict, schema: object, limit: int) -> list[dict]:
    """Top-level properties of an object schema (or of a list's items)."""
    s = deref(spec, schema)
    if s.get("type") == "array" or "items" in s:
        s = deref(spec, s.get("items"))
    for key in ("allOf", "oneOf", "anyOf"):
        if key in s and isinstance(s[key], list) and "properties" not in s:
            merged: dict = {}
            for part in s[key][:4]:
                merged.update(deref(spec, part).get("properties") or {})
            s = {"properties": merged, "required": []}
    props = s.get("properties")
    if not isinstance(props, dict):
        return []
    required = set(s.get("required") or [])
    out = []
    for name, sub in list(props.items())[:limit]:
        f = {"name": clean(name, 40), "type": type_of(spec, sub)}
        enum = deref(spec, sub).get("enum")
        if isinstance(enum, list) and enum:
            f["enum"] = [clean(e, 30) for e in enum[:6]]
        if name in required:
            f["required"] = True
        out.append(f)
    return out


def operations(spec: dict) -> list[dict]:
    ops = []
    paths = spec.get("paths")
    if not isinstance(paths, dict):
        return ops
    for path, item in paths.items():
        item = deref(spec, item)
        shared = item.get("parameters") or []
        for method in METHODS:
            op = item.get(method)
            if not isinstance(op, dict) or op.get("deprecated"):
                continue
            params, body = [], []
            for p in [*shared, *(op.get("parameters") or [])][:24]:
                p = deref(spec, p)
                if p.get("in") in ("header", "cookie") or not p.get("name"):
                    continue
                if p.get("in") == "body":  # swagger 2
                    body = fields(spec, p.get("schema"), 12)
                    continue
                q = {"name": clean(p["name"], 40), "type": type_of(spec, p.get("schema") or p)}
                enum = (deref(spec, p.get("schema")) or p).get("enum") or p.get("enum")
                if isinstance(enum, list) and enum:
                    q["enum"] = [clean(e, 30) for e in enum[:6]]
                if p.get("required"):
                    q["required"] = True
                params.append(q)
            content = deref(spec, op.get("requestBody")).get("content")  # openapi 3
            if isinstance(content, dict) and content:
                body = fields(spec, next(iter(content.values())).get("schema"), 12)
            returns: list[dict] = []
            responses = op.get("responses") if isinstance(op.get("responses"), dict) else {}
            for code in ("200", "201", "default"):
                r = deref(spec, responses.get(code))
                schema = r.get("schema")
                if schema is None and isinstance(r.get("content"), dict) and r["content"]:
                    schema = next(iter(r["content"].values())).get("schema")
                if schema is not None:
                    returns = fields(spec, schema, 12)
                    break
            tags = op.get("tags") if isinstance(op.get("tags"), list) else []
            segs = [s for s in str(path).split("/") if s and not s.startswith("{") and not re.fullmatch(r"v\d+\w*|api", s)]
            name = op.get("operationId") or f"{method}_{'_'.join(segs[-2:])}"
            ops.append({
                "name": clean(re.sub(r"[^A-Za-z0-9_.]+", "_", str(name)).strip("_"), 60),
                "method": method.upper(),
                "path": clean(path, 80),
                "summary": clean(op.get("summary") or op.get("description"), 140),
                "params": params[:10],
                "body": body,
                "returns": [{"name": f["name"], "type": f["type"]} for f in returns],
                "group": clean(tags[0], 40) if tags else (segs[0] if segs else "api"),
            })  # fmt: skip
    return ops


def groups(ops: list[dict], per_api: int, max_ops: int) -> list[tuple[str, list[dict]]]:
    """The most useful operation groups: several operations, reads and (preferably) writes together."""
    by: dict[str, list[dict]] = collections.defaultdict(list)
    for op in ops:
        by[op["group"]].append(op)
    if len(ops) >= 4 and all(len(v) < 4 for v in by.values()):
        by = {"api": ops}  # a small API with scattered tags: take it whole
    scored = []
    for name, members in by.items():
        reads = [o for o in members if o["method"] == "GET"]
        writes = [o for o in members if o["method"] != "GET"]
        if len(members) < 4 or not reads:
            continue
        score = min(len(reads), 5) + 2 * min(len(writes), 4) + (3 if writes else 0)
        picked = (writes[: max_ops // 2] + reads)[:max_ops] if writes else reads[:max_ops]
        scored.append((score, name, sorted(picked, key=lambda o: (o["path"], o["method"]))))
    scored.sort(key=lambda t: (-t[0], t[1]))
    return [(name, members) for _, name, members in scored[:per_api]]


def held_out(text: str, categories: list[str]) -> bool:
    return bool(HELD_OUT.search(text)) or bool(HELD_OUT_CATEGORIES & set(categories))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=pathlib.Path, default=pathlib.Path("data/broad/apis.jsonl"))
    ap.add_argument("--raw", type=pathlib.Path, default=pathlib.Path("data/broad/raw"))
    ap.add_argument("--max-per-provider", type=int, default=40)
    ap.add_argument("--max-bytes", type=int, default=3_000_000)
    ap.add_argument("--groups-per-api", type=int, default=2)
    ap.add_argument("--max-ops", type=int, default=12)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    args.raw.mkdir(parents=True, exist_ok=True)
    index_path = args.raw / "list.json"
    if not fetch(INDEX_URL, index_path, 50_000_000):
        raise SystemExit("could not read the index")
    index = json.loads(index_path.read_text())

    chosen, per_provider, skipped = [], collections.Counter(), collections.Counter()
    for key in sorted(index, key=lambda k: hashlib.sha1(k.encode()).hexdigest()):
        entry = index[key]
        version = entry.get("versions", {}).get(entry.get("preferred"))
        if not isinstance(version, dict) or not version.get("swaggerUrl"):
            skipped["no_spec_url"] += 1
            continue
        info = version.get("info") or {}
        cats = [c for c in info.get("x-apisguru-categories") or [] if isinstance(c, str)]
        if held_out(f"{key} {info.get('title')} {info.get('description')}", cats):
            skipped["held_out_domain"] += 1
            continue
        provider = key.split(":")[0]
        if per_provider[provider] >= args.max_per_provider:
            skipped["provider_cap"] += 1
            continue
        per_provider[provider] += 1
        chosen.append((key, version, info, cats))

    def get(item: tuple) -> tuple[str, bool]:
        key, version = item[0], item[1]
        dest = args.raw / (hashlib.sha1(key.encode()).hexdigest()[:16] + ".json")
        return key, fetch(version["swaggerUrl"], dest, args.max_bytes)

    with concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
        got = dict(pool.map(get, chosen))

    records = []
    for key, _version, info, cats in chosen:
        if not got.get(key):
            skipped["download_failed_or_too_big"] += 1
            continue
        try:
            spec = json.loads((args.raw / (hashlib.sha1(key.encode()).hexdigest()[:16] + ".json")).read_text())
            ops = operations(spec) if isinstance(spec, dict) else []
        except (ValueError, RecursionError, AttributeError, TypeError):
            skipped["unreadable"] += 1
            continue
        found = groups(ops, args.groups_per_api, args.max_ops)
        if not found:
            skipped["no_usable_group"] += 1
            continue
        for name, members in found:
            text = " ".join([name, *(o["name"] + " " + o["summary"] + " " + o["path"] for o in members)])
            if held_out(text, []):
                skipped["held_out_group"] += 1
                continue
            for o in members:
                o.pop("group", None)
            records.append({
                "id": f"{key}#{name}",
                "title": clean(info.get("title"), 80),
                "about": clean(info.get("description"), 240),
                "categories": cats,
                "group": name,
                "operations": members,
            })  # fmt: skip

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
    manifest = {
        "source": "APIs.guru OpenAPI directory (CC0-1.0), " + INDEX_URL,
        "apis_in_index": len(index),
        "apis_selected": len(chosen),
        "summaries_written": len(records),
        "skipped": dict(skipped),
        "with_writes": sum(any(o["method"] != "GET" for o in r["operations"]) for r in records),
        "sha256": hashlib.sha256(args.out.read_bytes()).hexdigest(),
    }
    (args.out.parent / "apis.manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
