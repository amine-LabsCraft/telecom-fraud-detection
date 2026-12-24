"""Score the demo scenarios with the trained model, for the web demo and the README.

Run it after "telecomguard train", so that the demo shows real model output.
"""

from __future__ import annotations

import json
import random
from datetime import UTC, datetime, timedelta
from pathlib import Path

from telecomguard.config import Settings
from telecomguard.schemas import CallEvent
from telecomguard.scoring import FraudScorer

DOCS = Path(__file__).parents[1] / "docs"
IMAGES = DOCS / "images"
CARD_STYLE = """
.bg { fill: #ffffff; } .line { stroke: #257de0; } .grid { stroke: #e4e4e4; }
.limit { stroke: #b3261e; } .fraud { fill: #b3261e; } .ok { fill: #257de0; }
.ink { fill: #191919; } .muted { fill: #666666; } .ring { stroke: #ffffff; }
@media (prefers-color-scheme: dark) {
  .bg { fill: #191919; } .line { stroke: #338ced; } .grid { stroke: #3a3a3a; }
  .limit { stroke: #ff8a80; } .fraud { fill: #ff8a80; } .ok { fill: #338ced; }
  .ink { fill: #f1f1f1; } .muted { fill: #a8a8a8; } .ring { stroke: #191919; }
}
text { font: 17px "Segoe UI", system-ui, sans-serif; }
.title { font-size: 23px; font-weight: 600; }
.line { fill: none; stroke-width: 3; stroke-linejoin: round; stroke-dasharray: 1; }
.grid, .limit { stroke-width: 1; } .limit { stroke-dasharray: 6 5; } .ring { stroke-width: 2; }
@media (prefers-reduced-motion: no-preference) {
  .line { animation: draw 10s linear infinite; }
  .verdict { animation: reveal 10s linear infinite; }
}
@keyframes draw { 0% { stroke-dashoffset: 1; } 50%, 100% { stroke-dashoffset: 0; } }
@keyframes reveal { 0%, 50% { opacity: 0; } 54%, 100% { opacity: 1; } }
"""
PARIS = {
    "latitude": 48.8566,
    "longitude": 2.3522,
    "cell_tower_id": "FR-PAR-001",
    "roaming_flag": True,
}


def scenarios(rng: random.Random) -> list[dict]:
    """Return each scenario as a start hour (UTC) and events placed in minutes."""

    def number() -> str:
        return f"+2126{rng.randrange(10**8):08d}"

    friends = [number() for _ in range(3)]
    premium = f"+224{rng.randrange(10**7):07d}"
    return [
        {
            "id": "normal",
            "name": "Client ordinaire",
            "story": "Quelques appels et SMS à des proches, au fil de la journée.",
            "fraud": False,
            "hour": 9,
            "events": [
                {
                    "m": i * 70 + rng.randrange(25),
                    "receiver_id": friends[i % 3],
                    "call_type": "sms" if i % 3 == 1 else "voice",
                    "call_duration_sec": 0 if i % 3 == 1 else rng.randrange(40, 260),
                }
                for i in range(8)
            ],
        },
        {
            "id": "traveller",
            "name": "Voyageur",
            "story": "Un client appelle de Casablanca, prend l'avion, puis appelle de Paris.",
            "fraud": False,
            "hour": 8,
            "events": [
                {"m": m, "receiver_id": friends[i % 3], "call_duration_sec": 120, **place}
                for i, (m, place) in enumerate(
                    [(0, {}), (50, {}), (410, PARIS), (520, PARIS), (640, PARIS), (760, PARIS)]
                )
            ],
        },
        {
            "id": "irsf",
            "name": "Numéros surtaxés",
            "story": "Une ligne piratée appelle sans arrêt un numéro surtaxé à l'étranger.",
            "fraud": True,
            "hour": 1,
            "events": [
                {
                    "m": i * 6,
                    "receiver_id": premium,
                    "country_code": "GN",
                    "call_duration_sec": rng.randrange(200, 1200),
                }
                for i in range(12)
            ],
        },
        {
            "id": "sms",
            "name": "Campagne de SMS",
            "story": "Un numéro envoie un SMS d'hameçonnage à un inconnu toutes les 20 secondes.",
            "fraud": True,
            "hour": 14,
            "events": [
                {"m": i / 3, "receiver_id": number(), "call_type": "sms"} for i in range(40)
            ],
        },
        {
            "id": "swap",
            "name": "SIM swap",
            "story": "Le numéro d'un client de Casablanca apparaît à Paris 40 minutes plus tard.",
            "fraud": True,
            "hour": 16,
            "events": [
                {"m": 0, "receiver_id": friends[0], "call_duration_sec": 90},
                *(
                    {"m": 40 + i * 7, "receiver_id": number(), "call_type": "sms", **PARIS}
                    for i in range(7)
                ),
            ],
        },
        {
            "id": "company",
            "name": "Entreprise pressée",
            "story": "Une entreprise prévient ses clients par SMS, un toutes les 40 secondes.",
            "fraud": False,
            "hour": 9,
            "events": [
                {"m": i * 2 / 3, "receiver_id": number(), "call_type": "sms"} for i in range(30)
            ],
        },
    ]


def case_card(scenario: dict, threshold: float) -> str:
    """Draw the score of one scenario as an animated line, with its verdict."""
    left, width, top, bottom = 60, 700, 80, 230
    scores = [event["score"] for event in scenario["events"]]
    alerts = [event["decision"] != "NORMAL" for event in scenario["events"]]
    step = width / (len(scores) - 1)

    def y(score: float) -> float:
        return round(bottom - score * (bottom - top), 1)

    points = [(round(left + i * step, 1), y(score)) for i, score in enumerate(scores)]
    path = "M" + " L".join(f"{px} {py}" for px, py in points)
    marks = "".join(
        f'<circle class="fraud ring" cx="{px}" cy="{py}" r="6"/>'
        for (px, py), alert in zip(points, alerts)
        if alert
    )
    x, last = points[-1]
    if not alerts[-1]:
        marks += f'<circle class="ok ring" cx="{x}" cy="{last}" r="6"/>'
    if not any(alerts):
        verdict = "Aucune alerte"
    elif scenario["fraud"]:
        verdict = f"Alerte à l'événement {alerts.index(True) + 1} sur {len(alerts)}"
    else:
        verdict = f"Fausse alerte pendant {sum(alerts)} événements"
    grid = "".join(
        f'<path class="grid" d="M{left} {y(v)}h{width}"/>'
        f'<text class="muted" x="{left - 10}" y="{y(v) + 5}" text-anchor="end">{v}</text>'
        for v in (0, 1)
    )
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 800 260" role="img">
<title>{scenario["name"]} : {verdict}</title>
<style>{CARD_STYLE}</style>
<rect class="bg" width="800" height="260" rx="12"/>
<text class="ink title" x="24" y="44">{scenario["name"]}</text>
{grid}
<path class="limit" d="M{left} {y(threshold)}h{width}"/>
<text class="muted" x="{left + width}" y="{y(threshold) - 8}" text-anchor="end">Seuil</text>
<path class="line" pathLength="1" d="{path}"/>
<g class="verdict">{marks}
<text class="ink title" x="{left + width}" y="44" text-anchor="end">{verdict}</text></g>
</svg>
"""


def banner(data: dict) -> str:
    """Draw real scores as bars that pass under a scanner."""
    events = {scenario["id"]: scenario["events"] for scenario in data["scenarios"]}
    order = ["normal", "traveller", "normal", "sms", "normal", "swap", "traveller", "irsf"]
    stream = [event for name in order for event in events[name][:24]]
    pitch, scan, floor = 14, 820, 344
    width = pitch * len(stream)
    waiting, scored = [], []
    for i in range(2 * len(stream)):  # drawn twice, so that the loop has no seam
        event = stream[i % len(stream)]
        x, height = i * pitch, round(12 + 138 * event["score"])
        color = "normal" if event["decision"] == "NORMAL" else "fraud"
        waiting.append(f"M{x} {floor}v-26")
        scored.append((color, f"M{x} {floor}v-{height}"))
    paths = {
        color: "".join(path for name, path in scored if name == color)
        for color in ("normal", "fraud")
    }
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 370" role="img">
<title>TelecomGuard : sous le scanner, les fraudes ressortent en rouge</title>
<style>
text {{ font-family: "Segoe UI", system-ui, sans-serif; fill: #ffffff; }}
.name {{ font-size: 72px; font-weight: 700; }}
.tagline {{ font-size: 30px; fill: #c4d3e6; }}
.key {{ font-size: 24px; }}
.stream path {{ stroke-width: 8; stroke-linecap: round; }}
.waiting {{ stroke: #48617f; }} .normal {{ stroke: #5aa5f2; }} .fraud {{ stroke: #ff7b70; }}
@media (prefers-reduced-motion: no-preference) {{
  .stream {{ animation: pass {round(len(stream) * 0.3)}s linear infinite; }}
  .beam {{ animation: glow 1.8s ease-in-out infinite alternate; }}
}}
@keyframes pass {{ to {{ transform: translateX(-{width}px); }} }}
@keyframes glow {{ from {{ opacity: .15; }} to {{ opacity: .45; }} }}
</style>
<defs>
<clipPath id="card"><rect width="1200" height="370" rx="16"/></clipPath>
<clipPath id="before"><rect x="{scan}" width="{1200 - scan}" height="370"/></clipPath>
<clipPath id="after"><rect width="{scan}" height="370"/></clipPath>
</defs>
<g clip-path="url(#card)">
<rect width="1200" height="370" fill="#0f1f33"/>
<g clip-path="url(#before)"><g class="stream"><path class="waiting" d="{"".join(waiting)}"/></g></g>
<g clip-path="url(#after)"><g class="stream">
<path class="normal" d="{paths["normal"]}"/><path class="fraud" d="{paths["fraud"]}"/>
</g></g>
<rect class="beam" x="{scan - 14}" y="40" width="28" height="330" fill="#5aa5f2" opacity=".3"/>
<path d="M{scan} 40V370" stroke="#ffffff" stroke-width="3"/>
</g>
<text class="name" x="52" y="104">TelecomGuard</text>
<text class="tagline" x="56" y="152">Trouver le fraudeur dans la foule</text>
<path d="M880 92v-24" stroke="#5aa5f2" stroke-width="8" stroke-linecap="round"/>
<text class="key" x="902" y="90">Classé normal</text>
<path d="M880 138v-24" stroke="#ff7b70" stroke-width="8" stroke-linecap="round"/>
<text class="key" x="902" y="136">Classé fraude</text>
</svg>
"""


def main() -> None:
    """Score every scenario from a fresh account."""
    rng, scorer = random.Random(7), FraudScorer.load(Settings().model_path)
    model = scorer.artifact["calls"]
    output = []
    for scenario in scenarios(rng):
        start = datetime(2025, 3, 11, scenario.pop("hour"), tzinfo=UTC)
        caller = f"+2126{rng.randrange(10**8):08d}"
        steps = scenario.pop("events")
        events = [
            CallEvent(
                caller_id=caller,
                timestamp=start + timedelta(minutes=step["m"]),
                **{k: v for k, v in step.items() if k != "m"},
            ).record()
            for step in steps
        ]
        results, _ = scorer.score_calls(events)
        scenario["events"] = [
            {
                "minute": round(step["m"], 2),
                "type": event["call_type"],
                "country": event["country_code"],
                "place": "Paris" if event["roaming_flag"] else "Casablanca",
                "score": round(result["fraud_score"], 4),
                "anomaly": round(result["anomaly_score"], 4),
                "decision": result["decision"],
                "rules": result["triggered_rules"],
            }
            for step, event, result in zip(steps, events, results)
        ]
        output.append(scenario)
        decisions = [e["decision"][0] for e in scenario["events"]]
        print(f"{scenario['id']:<10} {''.join(decisions)}")
    data = {"threshold": round(model.fraud_threshold, 4), "scenarios": output}
    text = json.dumps(data, ensure_ascii=False, indent=1)
    (DOCS / "demo").mkdir(parents=True, exist_ok=True)
    files = {
        DOCS / "demo" / "scenarios.js": f"window.DEMO = {text};\n",
        IMAGES / "banniere.svg": banner(data),
    }
    for scenario in output[1:]:  # the ordinary customer has no case file
        files[IMAGES / f"dossier_{scenario['id']}.svg"] = case_card(scenario, data["threshold"])
    for path, content in files.items():
        path.write_text(content, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
