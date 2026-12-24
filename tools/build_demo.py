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
CHART_STYLE = """
.bg { fill: #ffffff; } .line { stroke: #257de0; } .grid { stroke: #e4e4e4; }
.limit { stroke: #b3261e; } .fraud { fill: #b3261e; } .ok { fill: #257de0; }
.ink { fill: #191919; } .muted { fill: #666666; } .ring { stroke: #ffffff; }
@media (prefers-color-scheme: dark) {
  .bg { fill: #191919; } .line { stroke: #338ced; } .grid { stroke: #3a3a3a; }
  .limit { stroke: #ff8a80; } .fraud { fill: #ff8a80; } .ok { fill: #338ced; }
  .ink { fill: #f1f1f1; } .muted { fill: #a8a8a8; } .ring { stroke: #191919; }
}
text { font: 15px "Segoe UI", system-ui, sans-serif; }
.title { font-size: 19px; font-weight: 600; }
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
    ]


def _panel(scenario: dict, threshold: float, left: int) -> str:
    """Draw one scenario as an animated score line."""
    width, top, bottom = 390, 100, 300
    scores = [event["score"] for event in scenario["events"]]
    step = width / (len(scores) - 1)

    def y(score: float) -> float:
        return round(bottom - score * (bottom - top), 1)

    points = [(round(left + i * step, 1), y(score)) for i, score in enumerate(scores)]
    path = "M" + " L".join(f"{px} {py}" for px, py in points)
    x, last = points[-1]
    fraud = scores[-1] >= threshold
    color, verdict = ("fraud", "Fraude") if fraud else ("ok", "Normal")
    final = f"{scores[-1]:.2f}".replace(".", ",")
    grid = "".join(
        f'<path class="grid" d="M{left} {y(v)}h{width}"/>'
        f'<text class="muted" x="{left - 10}" y="{y(v) + 5}" text-anchor="end">{text}</text>'
        for v, text in ((0, "0"), (0.5, "0,5"), (1, "1"))
    )
    return f"""
<text class="ink title" x="{left}" y="44">{scenario["name"]}</text>
<text class="muted" x="{left}" y="70">{len(scores)} événements, score de fraude</text>
{grid}
<path class="limit" d="M{left} {y(threshold)}h{width}"/>
<text class="muted" x="{left + width}" y="{y(threshold) - 8}"
 text-anchor="end">Seuil de fraude</text>
<path class="line" pathLength="1" d="{path}"/>
<g class="verdict">
<circle class="{color} ring" cx="{x}" cy="{last}" r="7"/>
<text class="ink title" x="{left + width}" y="44" text-anchor="end">{verdict} ({final})</text>
</g>"""


def animated_chart(data: dict) -> str:
    """Build the README animation: a hard legitimate case next to a real attack."""
    chosen = {scenario["id"]: scenario for scenario in data["scenarios"]}
    panels = _panel(chosen["traveller"], data["threshold"], 70)
    panels += _panel(chosen["sms"], data["threshold"], 560)
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 330" role="img">\n'
        "<title>Le score du voyageur reste sous le seuil, celui de la campagne de SMS le "
        f"dépasse</title>\n<style>{CHART_STYLE}</style>\n"
        f'<rect class="bg" width="1000" height="330" rx="12"/>{panels}\n</svg>\n'
    )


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
    for path, content in (
        (DOCS / "demo" / "scenarios.js", f"window.DEMO = {text};\n"),
        (DOCS / "images" / "score_anime.svg", animated_chart(data)),
    ):
        path.write_text(content, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
