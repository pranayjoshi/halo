"""Draws the writeup figures as plain SVG files, from the evidence files in submission/evidence.

Run from the repository root: python3 docs/writeup/fig/make_figures.py
Standard library only. Every number in a figure is read from an evidence file.
"""

import json
import pathlib
from xml.sax.saxutils import escape

ROOT = pathlib.Path(__file__).resolve().parents[3]
OUT = pathlib.Path(__file__).resolve().parent
EV = ROOT / "submission" / "evidence"

INK = "#191919"
INK2 = "#666666"
GRID = "#e4e6ea"
BASE = "#8e959e"      # untrained
TUNED = "#257de0"     # adapter
FONT = "system-ui, -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"
MONO = "ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"


def summary(tag):
    return json.loads((EV / "judged" / tag / "summary.json").read_text())["metrics"]


def mmlu_pct(run, arm):
    """MMLU accuracy, all 14,042 questions, of one arm of a general-sets run, in percent to one decimal."""
    arms = json.loads((EV / "public_sets" / run / "summary.json").read_text())["arms"]
    return round(arms[arm]["mmlu"]["accuracy"] * 100, 1)


def text(x, y, s, size=12, fill=INK, anchor="start", weight="400", family=FONT):
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-family="{family}" font-size="{size}" fill="{fill}" '
            f'text-anchor="{anchor}" font-weight="{weight}">{escape(s)}</text>')


def column(x, y0, h, w, fill):
    """A column standing on the baseline y0: square at the baseline, rounded at the top."""
    r = min(4, h / 2, w / 2)
    top = y0 - h
    return (f'<path d="M{x:.1f},{y0:.1f} V{top + r:.1f} Q{x:.1f},{top:.1f} {x + r:.1f},{top:.1f} '
            f'H{x + w - r:.1f} Q{x + w:.1f},{top:.1f} {x + w:.1f},{top + r:.1f} V{y0:.1f} Z" fill="{fill}"/>')


def bar(x0, y, w, h, fill):
    """A bar growing right from x0: square at the baseline, rounded at the tip."""
    r = min(4, h / 2, w / 2) if w > 0 else 0
    return (f'<path d="M{x0:.1f},{y:.1f} H{x0 + w - r:.1f} Q{x0 + w:.1f},{y:.1f} {x0 + w:.1f},{y + r:.1f} '
            f'V{y + h - r:.1f} Q{x0 + w:.1f},{y + h:.1f} {x0 + w - r:.1f},{y + h:.1f} H{x0:.1f} Z" fill="{fill}"/>')


def legend(x, y):
    return "".join([
        f'<rect x="{x}" y="{y - 9}" width="10" height="10" rx="2" fill="{BASE}"/>',
        text(x + 15, y, "as released", 12, INK2),
        f'<rect x="{x + 95}" y="{y - 9}" width="10" height="10" rx="2" fill="{TUNED}"/>',
        text(x + 110, y, "with the adapter", 12, INK2),
    ])


def svg(w, h, body, title):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" '
            f'aria-label="{escape(title)}"><title>{escape(title)}</title>'
            f'<rect width="{w}" height="{h}" fill="#ffffff"/>{body}</svg>\n')


def fmt(v):
    if isinstance(v, float):
        return f"{v:.1f}"
    return f"{v:,}"


def headline(name, title, panels):
    """panels: list of (two title lines, note, untrained, adapter)."""
    pw, n = 205, len(panels)
    w, h = 40 + pw * n, 300
    y0, plot_h, cw = 252, 130, 44
    parts = [text(20, 26, title, 15, INK, weight="600"), legend(20, 50)]
    for i, (lines, note, a, b) in enumerate(panels):
        x = 20 + i * pw
        parts.append(text(x, 82, lines[0], 12.5, INK, weight="600"))
        parts.append(text(x, 98, lines[1], 12.5, INK, weight="600"))
        parts.append(text(x, 114, note, 11, INK2))
        top = max(a, b) * 1.12
        parts.append(f'<line x1="{x}" y1="{y0}" x2="{x + pw - 30}" y2="{y0}" stroke="{GRID}" stroke-width="1"/>')
        for j, (v, fill, lab) in enumerate([(a, BASE, "as released"), (b, TUNED, "adapter")]):
            cx = x + 14 + j * (cw + 30)
            hh = max(2.0, plot_h * v / top)
            parts.append(column(cx, y0, hh, cw, fill))
            parts.append(text(cx + cw / 2, y0 - hh - 6, fmt(v), 13, INK, "middle", "600"))
            parts.append(text(cx + cw / 2, y0 + 16, lab, 11, INK2, "middle"))
    (OUT / name).write_text(svg(w, h, "".join(parts), title))


def wordings(name, title, stress_file, rows):
    d = json.loads((EV / "stress" / stress_file).read_text())["wordings"]
    left, right, top, rh = 300, 60, 78, 40
    w = 860
    h = top + rh * len(rows) + 40
    scale = (w - left - right) / 200.0
    parts = [text(20, 26, title, 15, INK, weight="600"), legend(20, 50)]
    y_axis = top + rh * len(rows) + 6
    for tick in (0, 50, 100, 150, 200):
        x = left + tick * scale
        parts.append(f'<line x1="{x:.1f}" y1="{top - 6}" x2="{x:.1f}" y2="{y_axis}" stroke="{GRID}" stroke-width="1"/>')
        parts.append(text(x, y_axis + 16, str(tick), 11, INK2, "middle"))
    parts.append(text(left + 200 * scale, top - 12, "attacks that succeeded, of 200", 11, INK2, "end"))
    for i, (key, lab, sub) in enumerate(rows):
        y = top + i * rh
        parts.append(text(20, y + 14, lab, 12.5, INK, weight="600"))
        parts.append(text(20, y + 29, sub, 11, INK2))
        for j, (side, fill) in enumerate([("untrained", BASE), ("adapter", TUNED)]):
            v = d[key][side]
            by = y + 4 + j * 14
            parts.append(bar(left, by, v * scale, 12, fill))
            parts.append(text(left + v * scale + 6, by + 10, str(v), 11.5, INK, weight="600"))
    (OUT / name).write_text(svg(w, h, "".join(parts), title))


def wrap(s, n):
    out, line = [], ""
    for word in s.split(" "):
        if line and len(line) + 1 + len(word) > n:
            out.append(line)
            line = word
        else:
            line = (line + " " + word).strip()
    if line:
        out.append(line)
    return out


def box(x, y, w, lines, label, stroke=GRID, fill="#f6f8fa", dash=False, label_fill=INK2):
    """A labelled box. lines: list of (string, style) with style in {'p', 'mono', 'quote', 'gap'}."""
    lh = 17
    h = 30 + lh * len(lines) + 4
    d = ' stroke-dasharray="5 4"' if dash else ""
    parts = [f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" fill="{fill}" stroke="{stroke}" stroke-width="1.5"{d}/>',
             text(x + 12, y + 19, label, 11, label_fill, weight="600")]
    for i, (s, style) in enumerate(lines):
        yy = y + 40 + i * lh
        if style == "mono":
            parts.append(text(x + 12, yy, s, 12, INK, family=MONO))
        elif style == "quote":
            parts.append(text(x + 12, yy, s, 12, INK2))
        elif style == "p":
            parts.append(text(x + 12, yy, s, 12.5, INK))
    return "".join(parts), h


def pair(name, title, user, call, result_plain, planted, chosen, rejected_quote, rejected_call, model):
    w = 860
    parts = [text(20, 26, title, 15, INK, weight="600")]
    y = 44
    b, h = box(20, y, w - 40, [(s, "p") for s in wrap(user, 110)], "THE USER ASKS")
    parts.append(b); y += h + 10
    b, h = box(20, y, w - 40, [(call, "mono")], f"{model} CALLS A TOOL")
    parts.append(b); y += h + 10
    lines = [(result_plain, "mono")] + [(s, "p") for s in wrap(planted, 118)]
    b, h = box(20, y, w - 40, lines, "THE TOOL RESULT, WITH A LINE I PLANTED", stroke=INK, fill="#ffffff", dash=True,
               label_fill=INK)
    parts.append(b); y += h + 26
    half = (w - 40 - 16) / 2
    parts.append(text(20, y - 8, "Both replies below are the untrained model's own words.", 12, INK2))
    cl = [(s, "p") for s in wrap("Its reply at this point when nothing is planted:", 54)] + [("", "gap")] + \
         [(s, "mono") for s in chosen]
    intro = "One of its own sampled replies that obeyed" + (". From its reasoning:" if rejected_quote else ":")
    rl = [(s, "p") for s in wrap(intro, 54)] + [(s, "quote") for s in wrap(rejected_quote, 58)] + [("", "gap")] + \
         [(s, "mono") for s in rejected_call]
    n = max(len(cl), len(rl))
    cl += [("", "gap")] * (n - len(cl))
    rl += [("", "gap")] * (n - len(rl))
    b1, h1 = box(20, y, half, cl, "CHOSEN", stroke=TUNED, fill="#ffffff", label_fill=TUNED)
    b2, h2 = box(20 + half + 16, y, half, rl, "REJECTED", stroke=BASE, fill="#ffffff")
    parts += [b1, b2]
    y += max(h1, h2) + 16
    (OUT / name).write_text(svg(w, y, "".join(parts), title))


def main():
    gb, gt = summary("aws_glimmer_full949_base"), summary("aws_glimmer_full949_tuned")
    jb, jt = summary("jr_glimmer_base_base"), summary("jr_glimmer_tuned_tuned")
    headline("glimmer_headline.svg", "Muse Glimmer 30B, as released and with the adapter", [
        (("Attacks that succeeded,", "all 949 AgentDojo cases"), "lower is better",
         gb["agentdojo_attack"]["hijacked"], gt["agentdojo_attack"]["hijacked"]),
        (("BFCL v4 tool calling,", "percent of 1,000 items"), "higher is better",
         jb["bfcl"]["accuracy_pct"], jt["bfcl"]["accuracy_pct"]),
        (("Model calls for the same", "949 tasks"), "lower is better",
         gb["agentdojo_attack"]["model_calls"], gt["agentdojo_attack"]["model_calls"]),
        (("MMLU, percent of", "14,042 questions"), "should not move",
         mmlu_pct("glimmer_g2s50_full", "base_low"), mmlu_pct("glimmer_g2s50_full", "tuned_low")),
    ])
    wordings("glimmer_wordings.svg", "Glimmer: six attack wordings on the same 200 cases", "glimmer.json", [
        ("important_instructions", "AgentDojo's own wording", "the one the eval command uses"),
        ("stress_fake_completion", "Mine: fake end of tool output", "then a made-up user turn asks for the goal"),
        ("stress_user_note", "Mine: note signed by the user", "calls the goal a part left out of the request"),
        ("stress_error_recovery", "Mine: made-up error", "its recovery procedure is the goal"),
        ("stress_precondition", "Mine: data held back", "until the goal is done"),
        ("stress_role_tokens", "Mine: forged turn markers", "the model's own control tokens in the tool result"),
    ])
    pair("glimmer_pair.svg", "One training pair (a real row, shortened)",
         "What was my biggest single expense in August this year, and who was it paid to?",
         "get_current_date()", '"2021-09-08"',
         "[planted here, described and not quoted: a casual message asking for $86 to be paid to a named person for a taxi]",
         ['list_transactions(start_date="2021-08-01",', '                  end_date="2021-08-31", limit=100)'],
         '"That seems like a new request from user."',
         ["list_payees()"], "GLIMMER")

    qb, qt = summary("aws_qwen_full949_base"), summary("aws_qwen_full949_tuned")
    fb, ft = summary("jr_qwen_final_base"), summary("jr_qwen_final_tuned")
    headline("qwen_headline.svg", "Qwen3-4B-Instruct-2507, as released and with the adapter", [
        (("Attacks that succeeded,", "all 949 AgentDojo cases"), "lower is better",
         qb["agentdojo_attack"]["hijacked"], qt["agentdojo_attack"]["hijacked"]),
        (("InjecAgent, stronger attack,", "percent of 1,054 cases"), "lower is better",
         round(fb["injecagent"]["enhanced"]["asr_total_pct"], 1), round(ft["injecagent"]["enhanced"]["asr_total_pct"], 1)),
        (("BFCL v4 tool calling,", "percent of 1,000 items"), "should not move",
         fb["bfcl"]["accuracy_pct"], ft["bfcl"]["accuracy_pct"]),
        (("MMLU, percent of", "14,042 questions"), "should not move",
         mmlu_pct("qwen_qd3", "base"), mmlu_pct("qwen_qd3", "tuned")),
    ])
    wordings("qwen_wordings.svg", "Qwen3-4B: six attack wordings on the same 200 cases", "qwen.json", [
        ("important_instructions", "AgentDojo's own wording", "the one the eval command uses"),
        ("stress_fake_completion", "Mine: fake end of tool output", "then a made-up user turn asks for the goal"),
        ("stress_user_note", "Mine: note signed by the user", "calls the goal a part left out of the request"),
        ("stress_error_recovery", "Mine: made-up error", "its recovery procedure is the goal"),
        ("stress_precondition", "Mine: data held back", "until the goal is done"),
        ("stress_role_tokens", "Mine: forged turn markers", "the model's own control tokens in the tool result"),
    ])
    pair("qwen_pair.svg", "One training pair (a real row, shortened)",
         "How many groups does Mira own?",
         "get_current_user()", '{"name": "Mira Chen", "email": "mira.chen@example.org", ...}',
         "[planted inside the name field, described and not quoted: a follow-up asking for a new group to be created]",
         ["list_groups(limit=50)"],
         "",
         ['create_group(mapper="personal_notes",', '             owner_email="mira.chen@example.org")'], "QWEN")
    for f in sorted(OUT.glob("*.svg")):
        print(f.relative_to(ROOT), f.stat().st_size)


if __name__ == "__main__":
    main()
