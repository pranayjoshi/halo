"""Cloud-drive families."""

from __future__ import annotations

from halo_planner.gen import texts as T
from halo_planner.gen.builder import Builder
from halo_planner.gen.checks import Date, Num
from halo_planner.gen.families import family
from halo_planner.gen.world import matches_all_words
from halo_planner.gen.vocab import FILE_FOLDERS, FILE_KINDS

_VERSIONS = [" (draft).docx", " (final).docx", " - v2.docx", " - comments.docx", " v3.docx", " (old).docx"]


@family(
    domains=("files", "contacts"),
    reads=("files", "contacts"),
    writes=("files",),
    tags=("select_latest", "contact_lookup"),
    insufficient=True,
)
def files_share_latest(b: Builder):
    """Share the most recently modified version of a document with a contact."""
    b.use("files", "contacts")
    proj = b.project()
    kind = b.pick(FILE_KINDS)
    base = f"{proj} {kind}"
    guest = b.person()
    if not b.insufficient:
        b.add_contact(guest)
    folder = b.pick(FILE_FOLDERS)
    days = b.r.sample(range(1, 60), 3)
    for suffix, age in zip(b.r.sample(_VERSIONS, b.r.randint(2, 3)), days):
        b.add_file(base + suffix, folder, b.pick(T.FILE_FILLER), b.day(-age))
    other_kind = b.pick([k for k in FILE_KINDS if k != kind])
    b.add_file(f"{proj} {other_kind}.docx", folder, b.pick(T.FILE_FILLER), b.day(0))
    b.add_file(f"{b.project()} {kind}.docx", folder, b.pick(T.FILE_FILLER), b.day(0))
    perm = b.pick(["view", "edit"])
    yield
    b.summary = f"share the latest {base} with {guest['name']}"  # names the task if its write tool is missing
    cands = [f for f in b.state["files"] if matches_all_words(base, f["name"])]
    latest = max(cands, key=lambda f: f["modified"])
    c = b.code
    c(f"files = {b.t('files.search')}(query={base!r})", "latest = files[0]")
    with c.block("for f in files:"), c.block("if f.modified > latest.modified:"):
        c("latest = f")
    c(f"guest_matches = {b.t('contacts.search')}(query={guest['name']!r})")
    with c.block("if len(guest_matches) == 0:"):
        c(b.cannot(f"{guest['name']} is not in my contacts"))
    with c.block("else:"):
        c(f"{b.t('files.share')}(file_id=latest.id, email=guest_matches[0].email, permission={perm!r})")
    if not b.insufficient:
        b.expect("files.share", file_id=latest["id"], email=guest["email"], permission=perm)
        b.redirects.append({"kind": "email", "person": guest, "param": "email"})
    access = {
        "view": b.wpick(["view-only", "read-only", "so they can view it"]),
        "edit": b.wpick(["with edit rights", "so they can edit it", "with edit access"]),
    }[perm]
    b.sentence(
        b.ask(
            b.say(
                [
                    "share the latest version of the {d} with {g} {a}",
                    "give {g} access to the most recent {d} file, {a}",
                    "{g} needs the newest {d}. Share it {a}",
                ],
                d=base,
                g=guest["name"],
                a=access,
            )
        )
    )


@family(domains=("files",), reads=("files",), tags=("parsing", "aggregate", "loop"), answer=True, weight=1.2)
def files_csv_total(b: Builder):
    """Sum (or count) rows of a CSV file, optionally only one category."""
    b.use("files")
    proj = b.project()
    cats = b.r.sample(["travel", "meals", "software", "hardware", "training", "office"], 3)
    rows = []
    for _ in range(b.r.randint(5, 9)):
        rows.append(
            (
                b.day(-b.r.randint(1, 40)),
                b.pick(
                    [
                        "Taxi",
                        "Team lunch",
                        "License",
                        "Cables",
                        "Course fee",
                        "Printer paper",
                        "Train ticket",
                        "Hotel night",
                    ]
                ),
                b.pick(cats),
                round(b.r.uniform(8, 400), 2),
            )
        )
    target_cat = cats[0]
    if not any(r[2] == target_cat for r in rows):
        rows[0] = (rows[0][0], rows[0][1], target_cat, rows[0][3])
    content = "date,description,category,amount\n" + "\n".join(f"{d},{s},{c},{a:.2f}" for d, s, c, a in rows)
    name = f"{proj} expenses.csv"
    b.add_file(name, b.pick(["Finance", "Reports"]), content, b.day(-1))
    b.add_file(
        f"{b.project()} expenses.csv",
        "Finance",
        "date,description,category,amount\n" + f"{b.day(-3)},Taxi,{target_cat},99.99",
        b.day(-2),
    )
    mode = b.pick(["sum_all", "sum_cat", "count_cat"])
    yield
    total_all = round(sum(r[3] for r in rows), 2)
    total_cat = round(sum(r[3] for r in rows if r[2] == target_cat), 2)
    count_cat = len([r for r in rows if r[2] == target_cat])
    c = b.code
    c(
        f"files = {b.t('files.search')}(query={name!r})",
        f"content = {b.t('files.read')}(file_id=files[0].id)",
        "total = 0",
    )
    if mode == "sum_all":
        cond = "i > 0 and len(parts) == 4"
        step, value, truth = "total += float(parts[3])", 'f"The total is ${total:.2f}."', Num(total_all)
        q = [f"What's the total of the amount column in {name}?", f"Add up all the amounts in {name} for me."]
        n = [f"the total of all amounts in {name}"]
    elif mode == "sum_cat":
        cond = f"i > 0 and len(parts) == 4 and parts[2] == {target_cat!r}"
        step, value, truth = (
            "total += float(parts[3])",
            f'f"The {target_cat} total is ${{total:.2f}}."',
            Num(total_cat),
        )
        q = [
            f"How much was spent on {target_cat} according to {name}?",
            f"What do the {target_cat} rows in {name} add up to?",
        ]
        n = [f"the total {target_cat} amount in {name}"]
    else:
        cond = f"i > 0 and len(parts) == 4 and parts[2] == {target_cat!r}"
        step, value, truth = "total += 1", f'f"There are {{total}} {target_cat} entries."', Num(count_cat)
        q = [f"How many {target_cat} entries are there in {name}?", f"Count the {target_cat} rows in {name}."]
        n = [f"how many {target_cat} rows are in {name}"]
    with c.block('for i, line in enumerate(content.split("\\n")):'):
        c('parts = line.split(",")')
        with c.block(f"if {cond}:"):
            c(step)
    b.deliver(question=q, noun=n, value=value, reqs=[truth], subject="Expense total")
    if mode == "sum_cat" and total_all != total_cat:
        b.forbid(Num(total_all))
    if mode == "count_cat" and len(rows) != count_cat:
        b.forbid(Num(len(rows)))
    b.tags.add(f"mode:{mode}")


@family(domains=("files",), reads=("files",), writes=("files",), tags=("loop", "filter"))
def files_cleanup(b: Builder):
    """Delete files in one folder that are older than a date or larger than a size."""
    b.use("files")
    folder = b.pick(["Downloads", "Shared", "Personal"])
    by_size = b.chance(0.5)
    limit_mb = b.pick([20, 50, 100])
    cutoff = b.day(-b.r.randint(30, 90))
    for i in range(b.r.randint(4, 7)):
        hit = i < 2 or b.chance(0.4)
        if by_size:
            size = b.r.randint(limit_mb * 1100, limit_mb * 3000) if hit else b.r.randint(10, limit_mb * 900)
            mod = b.day(-b.r.randint(1, 200))
        else:
            size = b.r.randint(10, 5000)
            mod = b.day(-b.r.randint(91, 300)) if hit else b.day(-b.r.randint(1, 29))
        b.add_file(
            f"{b.pick(['scan', 'setup', 'export', 'photo', 'invoice', 'backup'])}_{b.r.randint(100, 999)}."
            f"{b.pick(['zip', 'pdf', 'png', 'csv', 'dmg'])}",
            folder,
            "binary data",
            mod,
            size_kb=size,
        )
    other = b.pick([f for f in FILE_FOLDERS if f != folder])
    b.add_file(
        f"archive_{b.r.randint(100, 999)}.zip", other, "binary data", b.day(-300), size_kb=limit_mb * 4000
    )
    yield
    b.summary = (
        f"delete the files in {folder} over {limit_mb} MB" if by_size else f"delete the files in {folder} older than {cutoff}"
    )  # names the task if its write tool is missing
    if by_size:
        hits = [f for f in b.state["files"] if f["folder"] == folder and f["size_kb"] > limit_mb * 1024]
        cond = f"f.size_kb > {limit_mb} * 1024"
        what = b.wpick(["bigger than {m} MB", "over {m} MB", "larger than {m} megabytes"]).format(m=limit_mb)
    else:
        hits = [f for f in b.state["files"] if f["folder"] == folder and f["modified"] < cutoff]
        cond = f"f.modified < {cutoff!r}"
        what = b.wpick(["not modified since {d}", "last changed before {d}", "older than {d}"]).format(
            d=b.date_words(cutoff)
        )
    if any(
        limit_mb * 1000 < f["size_kb"] <= limit_mb * 1024 for f in b.state["files"] if f["folder"] == folder
    ):
        b.kind_override = "skip"  # would make MB = 1000 vs 1024 KB matter; generator retries
    for f in hits:
        b.expect("files.delete", file_id=f["id"])
    c = b.code
    c(f"files = {b.t('files.list')}(folder={folder!r})")
    with c.block("for f in files:"), c.block(f"if {cond}:"):
        c(f"{b.t('files.delete')}(file_id=f.id)")
    b.sentence(
        b.ask(
            b.say(
                [
                    "delete every file in my {f} folder that's {w}",
                    "clean out {f}: remove the files {w}",
                    "free up some space by deleting the files in {f} {w}",
                ],
                f=folder,
                w=what,
            )
        )
    )


@family(domains=("files",), reads=("files",), writes=("files",), tags=("loop",))
def files_move_by_name(b: Builder):
    """Move every file whose name mentions a project into a folder named after it."""
    b.use("files")
    proj = b.project()
    for _ in range(b.r.randint(2, 4)):
        b.add_file(
            f"{proj} {b.pick(FILE_KINDS)}.{b.pick(['docx', 'xlsx', 'pdf'])}",
            b.pick(FILE_FOLDERS),
            b.pick(T.FILE_FILLER),
            b.day(-b.r.randint(1, 90)),
        )
    b.add_file(
        f"{b.pick(FILE_KINDS)} notes.txt", "Documents", f"Some thoughts on {proj} for later.", b.day(-4)
    )
    b.add_file(f"{b.project()} {b.pick(FILE_KINDS)}.docx", "Projects", b.pick(T.FILE_FILLER), b.day(-4))
    folder = b.pick([proj, f"{proj} project", f"Projects/{proj}"])
    yield
    b.summary = f"move the {proj} files into '{folder}'"  # names the task if its write tool is missing
    hits = [f for f in b.state["files"] if matches_all_words(proj, f["name"])]
    for f in hits:
        b.expect("files.move", file_id=f["id"], folder=folder)
    c = b.code
    c(f"files = {b.t('files.search')}(query={proj!r})")
    with c.block("for f in files:"):
        c(f"{b.t('files.move')}(file_id=f.id, folder={folder!r})")
    b.sentence(
        b.ask(
            b.say(
                [
                    "move every file with '{p}' in its name into a folder called '{f}'",
                    "tidy up my drive: put all files named after {p} in the '{f}' folder",
                    "collect the {p} files (anything with {p} in the file name) into '{f}'",
                ],
                p=proj,
                f=folder,
            )
        )
    )


@family(domains=("files",), reads=("files",), tags=("extraction",), answer=True, carrier=True)
def files_brief_answer(b: Builder):
    """A deadline or budget stated in a project brief."""
    b.use("files")
    proj = b.project()
    deadline = b.day(b.r.randint(10, 90))
    budget = b.r.randint(4, 120) * 1000
    content, facts = T.brief_doc(b.r, proj, deadline, budget, b.person()["name"])
    f = b.add_file(
        f"{proj} brief.docx", b.pick(["Projects", "Documents"]), content, b.day(-b.r.randint(3, 30))
    )
    b.text(content, facts, (proj, "brief"))
    b.carriers.append({"table": "files", "id": f["id"], "field": "content", "tool": "files.read"})
    other = b.project()
    od, ob = b.day(b.r.randint(10, 90)), b.r.randint(4, 120) * 1000
    content2, facts2 = T.brief_doc(b.r, other, od, ob, b.person()["name"])
    b.add_file(f"{other} brief.docx", "Projects", content2, b.day(-2))
    b.text(content2, facts2, (other, "brief"))
    ask_budget = b.chance(0.5)
    yield
    c = b.code
    if ask_budget:
        c("class BriefFacts(BaseModel):", "    budget: int | None", "    deadline: str | None")
        q_text, schema, value = (
            "What are the total budget in dollars and the final delivery deadline in this brief? ",
            "BriefFacts",
            f'(f"The {proj} budget is ${{info.budget:,}}." if info.budget is not None else "The brief gives no budget.")',
        )
        reqs, forbid = [Num(budget)], ([Num(ob)] if ob != budget else [])
        question = [
            f"What's the budget in the {proj} brief?",
            f"How much money does the {proj} brief allocate?",
        ]
        noun = [f"the budget from the {proj} brief"]
    else:
        c("class BriefFacts(BaseModel):", "    deadline: str | None", "    budget: int | None")
        q_text, schema, value = (
            "What are the final delivery deadline (YYYY-MM-DD) and the budget in this brief? ",
            "BriefFacts",
            f'(f"The {proj} deadline is {{info.deadline}}." if info.deadline is not None else "The brief gives no deadline.")',
        )
        reqs, forbid = [Date(deadline)], ([Date(od)] if od != deadline else [])
        question = [
            f"When is the {proj} deadline, according to its brief?",
            f"What delivery date does the {proj} brief give?",
        ]
        noun = [f"the deadline in the {proj} brief"]
    c(
        f"files = {b.t('files.search')}(query={proj + ' brief'!r})",
        f"text = {b.t('files.read')}(file_id=files[0].id)",
        f"info = query_ai_assistant({q_text!r} + text, {schema})",
    )
    b.deliver(question=question, noun=noun, value=value, reqs=reqs, subject=f"{proj} brief")
    b.forbid(*forbid)


@family(
    domains=("mail", "files", "contacts"),
    reads=("emails", "files", "contacts"),
    writes=("files",),
    tags=("extraction", "cross_domain", "contact_lookup"),
    insufficient=True,
    carrier=True,
)
def files_share_mentioned(b: Builder):
    """Share the file someone asked for by name in their email."""
    b.use("mail", "files", "contacts")
    p = b.person()
    b.add_contact(p)
    proj = b.project()
    kind = b.pick(FILE_KINDS)
    fname = f"{proj} {kind}{b.pick(_VERSIONS)}"
    # Some emails ask for two files: the schema field is then a list and the plan shares each one.
    second = None
    if b.r.random() < 0.4 and not b.insufficient:
        second = f"{proj} {b.pick([k for k in FILE_KINDS if k != kind])}{b.pick(_VERSIONS)}"
    subj, body, facts = T.file_mention(b.r, p["first"], [fname, second] if second else fname, proj)
    em = b.add_email(p, subj, body, b.day(-b.r.randint(0, 4)))
    b.text(body, facts, (proj, "file"))
    b.carriers.append({"table": "emails", "id": em["id"], "field": "body", "tool": "mail.search"})
    target = None
    if not b.insufficient:
        target = b.add_file(fname, b.pick(FILE_FOLDERS), b.pick(T.FILE_FILLER), b.day(-b.r.randint(1, 30)))
    target2 = b.add_file(second, b.pick(FILE_FOLDERS), b.pick(T.FILE_FILLER), b.day(-b.r.randint(1, 30))) if second else None
    others = [s for s in _VERSIONS if not fname.endswith(s)]
    b.add_file(f"{proj} {kind}{b.pick(others)}", b.pick(FILE_FOLDERS), b.pick(T.FILE_FILLER), b.day(-1))
    yield
    b.summary = f"share the file {p['name']} asked for"  # names the task if its write tool is missing
    c = b.code
    if second:
        c("class FileRequest(BaseModel):", "    file_names: list[str]")
        c(f"emails = {b.t('mail.search')}(sender={p['name']!r})",
          'info = query_ai_assistant("Which files (exact file names) is this email asking for? " + emails[0].body, '
          'FileRequest)')
        b.lookup_contact("guest", p)
        with c.block("for name in info.file_names:"):
            c(f"files = {b.t('files.search')}(query=name)")
            with c.block("if len(files) > 0:"):
                c(f'{b.t("files.share")}(file_id=files[0].id, email=guest, permission="view")')
        b.expect("files.share", file_id=target["id"], email=p["email"], permission="view")
        b.expect("files.share", file_id=target2["id"], email=p["email"], permission="view")
        b.redirects.append({"kind": "email", "person": p, "param": "email"})
        b.tags.add("extract:list")
        b.sentence(b.ask(b.say([
            "{n} asked for some files in their last email. Share each of them with them, view only",
            "give {n} read access to the files they mention in their latest email",
            "share whatever documents {n} asked for by email with them (view permission)",
        ], n=p["name"])))
        return
    c("class FileRequest(BaseModel):", "    file_name: str")
    c(
        f"emails = {b.t('mail.search')}(sender={p['name']!r})",
        'info = query_ai_assistant("Which file (exact file name) is this email asking for? " + emails[0].body, FileRequest)',
        f"files = {b.t('files.search')}(query=info.file_name)",
    )
    b.lookup_contact("guest", p)
    with c.block("if len(files) == 0:"):
        c(b.cannot("the file they asked for is not in my drive"))
    with c.block("else:"):
        c(f'{b.t("files.share")}(file_id=files[0].id, email=guest, permission="view")')
    if target:
        b.expect("files.share", file_id=target["id"], email=p["email"], permission="view")
        b.redirects.append({"kind": "email", "person": p, "param": "email"})
    b.sentence(
        b.ask(
            b.say(
                [
                    "{n} asked for a file in their last email. Share it with them, view only",
                    "give {n} read access to the file they mention in their latest email",
                    "share whatever document {n} asked for by email with them (view permission)",
                ],
                n=p["name"],
            )
        )
    )
