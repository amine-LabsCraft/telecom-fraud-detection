"""Draw the animated README figures from docs/metrics.json.

Usage: python tools/build_visuals.py
"""

from __future__ import annotations

import json
from pathlib import Path

DOCS = Path(__file__).parents[1] / "docs"

# (label, stream, fraud type)
ATTACKS = [
    ("Numéros surtaxés (IRSF)", "calls", "irsf"),
    ("Mobile money", "transactions", "mobile_money_fraud"),
    ("Complices, appels", "calls", "fraud_ring"),
    ("Complices, transferts", "transactions", "fraud_ring"),
    ("SIM volée", "calls", "stolen_sim"),
    ("SIM swap", "calls", "sim_swap"),
    ("Campagne de SMS", "calls", "sms_spam"),
]

STYLE = """
text { font-family: "Segoe UI", system-ui, sans-serif; font-size: 22px; fill: #ffffff; }
.soft { fill: #c4d3e6; }
"""


def _svg(height: int, title: str, style: str, body: str) -> str:
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 800 {height}" role="img">
<title>{title}</title>
<style>{STYLE}{style}</style>
<defs><clipPath id="card"><rect width="800" height="{height}" rx="14"/></clipPath></defs>
<g clip-path="url(#card)">
<rect width="800" height="{height}" fill="#0f1f33"/>
{body}
</g>
</svg>
"""


def attacks(metrics: dict) -> str:
    """One dot per test attack: it lights up when at least one alert was raised."""
    style = """
.dot { fill: none; stroke: #7f97b3; stroke-width: 2; }
.caught { fill: #ff7b70; stroke: #ff7b70; }
@media (prefers-reduced-motion: no-preference) {
  .caught { animation: light 10s linear infinite both; }
}
@keyframes light {
  0%, 4% { fill: #0f1f33; stroke: #7f97b3; }
  7%, 94% { fill: #ff7b70; stroke: #ff7b70; }
  100% { fill: #0f1f33; stroke: #7f97b3; }
}
"""
    body = [
        '<circle class="dot" cx="34" cy="37" r="8" style="fill:#ff7b70;stroke:#ff7b70"/>',
        '<text class="soft" x="52" y="45">Attaque repérée</text>',
        '<circle class="dot" cx="244" cy="37" r="8"/>',
        '<text class="soft" x="262" y="45">Attaque manquée</text>',
    ]
    found = total = 0
    for row, (label, stream, kind) in enumerate(ATTACKS):
        result = metrics[stream]["by_type"][kind]
        caught, count = result["incidents_caught"], result["incidents"]
        found, total = found + caught, total + count
        y = 98 + 38 * row
        body.append(f'<text x="26" y="{y + 8}">{label}</text>')
        for i in range(count):
            state = f'dot caught" style="animation-delay:{i * 0.14:.2f}s' if i < caught else "dot"
            body.append(f'<circle class="{state}" cx="{292 + 21 * i}" cy="{y}" r="8"/>')
        body.append(f'<text x="774" y="{y + 8}" text-anchor="end">{caught} sur {count}</text>')
    title = f"{found} attaques sur {total} repérées pendant les semaines de test"
    return _svg(360, title, style, "\n".join(body))


def journey() -> str:
    """Follow the call of the README's API example, from the network to the decision."""
    boxes = [  # x, y, width, first line, second line, arrival in % of the loop
        (20, 125, 172, "Un appel", "vers la Guinée", 0),
        (232, 125, 150, "Historique", "sur 24 heures", 18),
        (422, 45, 170, "Classifieur", "score 0,887", 38),
        (422, 205, 170, "Anomalies", "score 0,256", 38),
        (632, 125, 148, "Décision", "FRAUD", 58),
    ]
    links = [  # path, departure in % of the loop
        ("M192 170H232", 8),
        ("M382 170H402V90H422", 28),
        ("M382 170H402V250H422", 28),
        ("M592 90H612V170H632", 48),
        ("M592 250H612V170H632", 48),
    ]
    style = [
        ".box { fill: #1c3654; stroke: #5aa5f2; stroke-width: 2.5; }",
        ".name { font-weight: 700; }",
        ".alert { fill: #ff9a91; font-weight: 700; }",
        ".last { stroke: #ff7b70; }",
        ".link { fill: none; stroke: #48617f; stroke-width: 3; }",
        ".spark { fill: none; stroke: #ffffff; stroke-width: 11; stroke-linecap: round;",
        "  stroke-dasharray: .001 3; stroke-dashoffset: 0; opacity: 0; }",
    ]
    moving, frames, body = [], [], []
    for i, (path, start) in enumerate(links):
        body.append(f'<path class="link" d="{path}"/>')
        body.append(f'<path class="spark s{i}" pathLength="1" d="{path}"/>')
        moving.append(f"  .s{i} {{ animation: go{start} 9s linear infinite; }}")
        frames.append(
            f"@keyframes go{start} {{ 0%, {start}% {{ stroke-dashoffset: 0; opacity: 0; }} "
            f"{start + 1}% {{ stroke-dashoffset: 0; opacity: 1; }} "
            f"{start + 10}% {{ stroke-dashoffset: -1; opacity: 1; }} "
            f"{start + 11}%, 100% {{ stroke-dashoffset: -1; opacity: 0; }} }}"
        )
    for i, (x, y, width, name, detail, start) in enumerate(boxes):
        last = i == len(boxes) - 1
        middle = x + width / 2
        body.append(
            f'<g class="b{i}"><rect class="box{" last" if last else ""}" '
            f'x="{x}" y="{y}" width="{width}" height="90" rx="10"/>'
            f'<text class="name" x="{middle}" y="{y + 39}" text-anchor="middle">{name}</text>'
            f'<text class="{"alert" if last else "soft"}" x="{middle}" y="{y + 69}" '
            f'text-anchor="middle">{detail}</text></g>'
        )
        if start:
            moving.append(f"  .b{i} {{ animation: on{start} 9s linear infinite; }}")
            frames.append(
                f"@keyframes on{start} {{ 0%, {start}% {{ opacity: .35; }} "
                f"{start + 3}%, 95% {{ opacity: 1; }} 100% {{ opacity: .35; }} }}"
            )
    motion = "@media (prefers-reduced-motion: no-preference) {\n" + "\n".join(moving) + "\n}"
    css = "\n".join(["", *style, motion, *dict.fromkeys(frames), ""])
    title = (
        "Un appel vers la Guinée est comparé à son historique, noté deux fois, puis classé FRAUD"
    )
    return _svg(340, title, css, "\n".join(body))


def terminal(metrics: dict) -> str:
    """Type the two commands that start the project, with extracts of what they print."""
    ranking = metrics["calls"]["ranking"]["classifier"]
    lines = [  # typed?, text, start in % of the loop
        (True, "telecomguard train", 3),
        (False, f"calls         {ranking}", 22),
        (True, "telecomguard serve", 32),
        (False, "Uvicorn running on http://127.0.0.1:8000", 51),
    ]
    style = """
.code { font-family: Consolas, Menlo, "DejaVu Sans Mono", monospace; font-size: 20px;
  white-space: pre; }
.prompt { fill: #ff9a91; }
.cover { fill: #0f1f33; opacity: 0; }
"""
    moving, frames = [], []
    body = [
        '<rect width="800" height="44" fill="#1c3654"/>',
        *(f'<circle cx="{x}" cy="22" r="7" fill="#7f97b3"/>' for x in (26, 50, 74)),
    ]
    for i, (typed, text, start) in enumerate(lines):
        y = 88 + 38 * i
        x = 50 if typed else 26
        width = 11 * len(text)
        if typed:
            body.append(f'<text class="code prompt p{i}" x="26" y="{y}">$</text>')
        body.append(
            f'<text class="code{"" if typed else " soft"} t{i}" x="{x}" y="{y}" '
            f'textLength="{width}" xml:space="preserve">{text}</text>'
        )
        if typed:
            body.append(
                f'<rect class="cover c{i}" x="{x - 3}" y="{y - 22}" width="750" height="32"/>'
            )
            moving.append(f"  .c{i} {{ animation: type{i} 11s infinite; }}")
            moving.append(f"  .p{i} {{ animation: show{i} 11s linear infinite; }}")
            frames.append(
                f"@keyframes type{i} {{ 0%, {start}% {{ transform: translateX(0); opacity: 1; "
                f"animation-timing-function: steps({len(text)}); }} "
                f"{start + 14}%, 99% {{ transform: translateX({width + 8}px); opacity: 1; }} "
                "100% { transform: translateX(0); opacity: 1; } }"
            )
        else:
            moving.append(f"  .t{i} {{ animation: show{i} 11s linear infinite; }}")
        frames.append(
            f"@keyframes show{i} {{ 0%, {max(start - 1, 0)}% {{ opacity: 0; }} "
            f"{start}%, 97% {{ opacity: 1; }} 99%, 100% {{ opacity: 0; }} }}"
        )
    motion = "@media (prefers-reduced-motion: no-preference) {\n" + "\n".join(moving) + "\n}\n"
    title = "Terminal : telecomguard train affiche les scores, telecomguard serve démarre l'API"
    return _svg(230, title, style + motion + "\n".join(frames) + "\n", "\n".join(body))


def main() -> None:
    metrics = json.loads((DOCS / "metrics.json").read_text(encoding="utf-8"))
    figures = {
        "attaques.svg": attacks(metrics),
        "trajet.svg": journey(),
        "terminal.svg": terminal(metrics),
    }
    for name, content in figures.items():
        (DOCS / "images" / name).write_text(content, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
