const { threshold, scenarios } = window.DEMO;
const $ = (id) => document.getElementById(id);
const DECISIONS = { NORMAL: "Normal", SUSPICIOUS: "À vérifier", FRAUD: "Fraude" };
const TYPES = { voice: "Appel", sms: "SMS", data: "Données" };
const RULES = {
  IRSF_DESTINATION: "destination surtaxée", MASS_SMS: "SMS en masse",
  IMPOSSIBLE_TRAVEL: "déplacement impossible", NIGHT_BURST: "rafale nocturne", CLOSED_GROUP: "groupe fermé",
};
const AREA = { left: 40, right: 620, top: 16, bottom: 264 };
const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;
const decimal = (value) => value.toLocaleString("fr-FR", { minimumFractionDigits: 2, maximumFractionDigits: 2 });

let scenario = scenarios[0];
let current = 0;
let timer = null;

function shape(name, attributes, text) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", name);
  for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
  if (text) node.textContent = text;
  return node;
}

const x = (i) => AREA.left + (i * (AREA.right - AREA.left)) / (scenario.events.length - 1);
const y = (score) => AREA.bottom - score * (AREA.bottom - AREA.top);

function mark(event, i) {
  const size = scenario.events.length > 20 ? 5 : 6.5;
  if (event.decision !== "FRAUD") return shape("circle", { class: `mark ${event.decision}`, cx: x(i), cy: y(event.score), r: size });
  const d = size * 1.3;
  return shape("path", { class: "mark FRAUD", d: `M${x(i)} ${y(event.score) - d}l${d} ${d}l${-d} ${d}l${-d} ${-d}z` });
}

function drawChart() {
  const seen = scenario.events.slice(0, current + 1);
  const nodes = [];
  for (const [value, label] of [[0, "0"], [0.5, "0,5"], [1, "1"]]) {
    nodes.push(shape("path", { class: "grid", d: `M${AREA.left} ${y(value)}H${AREA.right}` }));
    nodes.push(shape("text", { x: AREA.left - 10, y: y(value) + 4, "text-anchor": "end" }, label));
  }
  nodes.push(shape("path", { class: "limit", d: `M${AREA.left} ${y(threshold)}H${AREA.right}` }));
  nodes.push(shape("text", { x: AREA.right, y: y(threshold) - 7, "text-anchor": "end" }, `Seuil de fraude ${decimal(threshold)}`));
  nodes.push(shape("path", { class: "cursor", d: `M${x(current)} ${AREA.top}V${AREA.bottom}` }));
  nodes.push(shape("path", { class: "score-line", d: "M" + seen.map((e, i) => `${x(i)} ${y(e.score)}`).join("L") }));
  nodes.push(...seen.map(mark));
  nodes.push(shape("text", { x: AREA.left, y: 290 }, "Premier événement"));
  nodes.push(shape("text", { x: AREA.right, y: 290, "text-anchor": "end" }, "Dernier événement"));
  $("chart").replaceChildren(...nodes);
}

function moment(minutes) {
  if (minutes < 1) return `${Math.round(minutes * 60)} s après le début`;
  if (minutes < 60) return `${Math.floor(minutes)} min après le début`;
  return `${Math.floor(minutes / 60)} h ${String(Math.floor(minutes % 60)).padStart(2, "0")} après le début`;
}

function conclusion() {
  const total = scenario.events.length;
  if (current < total - 1) return "";
  const first = scenario.events.findIndex((e) => e.decision !== "NORMAL");
  if (first < 0) return `Aucune alerte sur ${total} événements : ce client n'est pas dérangé.`;
  if (!scenario.fraud) {
    const alerts = scenario.events.filter((e) => e.decision !== "NORMAL").length;
    return `Fausse alerte : ${alerts} événements signalés à tort, puis le modèle change d'avis.`;
  }
  return `Première alerte dès l'événement ${first + 1} sur ${total}.`;
}

function show(index) {
  current = Math.max(0, Math.min(index, scenario.events.length - 1));
  const event = scenario.events[current];
  drawChart();
  $("slider").value = current + 1;
  $("slider").setAttribute("aria-valuetext", `Événement ${current + 1}, ${DECISIONS[event.decision]}, score ${decimal(event.score)}`);
  $("position").textContent = `${current + 1} sur ${scenario.events.length}`;
  $("verdict").dataset.decision = event.decision;
  $("decision").textContent = DECISIONS[event.decision];
  $("score").textContent = `Score de fraude : ${decimal(event.score)}`;
  $("time").textContent = current ? moment(event.minute) : "Début";
  $("type").textContent = event.country === "MA" ? `${TYPES[event.type]} vers le Maroc` : `${TYPES[event.type]} vers la Guinée`;
  $("place").textContent = event.place;
  $("rules").textContent = event.rules.map((rule) => RULES[rule] || rule).join(", ") || "Aucun";
  $("summary").textContent = conclusion();
}

function stop() {
  clearInterval(timer);
  timer = null;
  $("play").textContent = current === scenario.events.length - 1 ? "Rejouer" : "Lecture";
}

function play() {
  if (current === scenario.events.length - 1) show(0);
  clearInterval(timer);
  timer = setInterval(() => {
    show(current + 1);
    if (current === scenario.events.length - 1) stop();
  }, Math.max(140, 6000 / scenario.events.length));
  $("play").textContent = "Pause";
}

function choose(next) {
  scenario = next;
  for (const button of $("scenarios").children) button.setAttribute("aria-pressed", button.dataset.id === next.id);
  $("name").textContent = next.name;
  $("story").textContent = next.story;
  $("slider").max = next.events.length;
  for (const key of $("legend").children) key.hidden = !next.events.some((e) => e.decision === key.dataset.decision);
  clearInterval(timer);
  if (calm) { show(next.events.length - 1); stop(); } else { show(0); play(); }
}

for (const item of scenarios) {
  const button = document.createElement("button");
  button.textContent = item.name;
  button.dataset.id = item.id;
  button.onclick = () => choose(item);
  $("scenarios").append(button);
}
$("play").onclick = () => (timer ? stop() : play());
$("slider").oninput = (event) => { show(event.target.value - 1); stop(); };
$("chart").onpointermove = (event) => {
  if (timer) return; // reading along: do not fight the animation
  const box = $("chart").getBoundingClientRect();
  const position = ((event.clientX - box.left) / box.width) * 640;
  show(Math.round(((position - AREA.left) / (AREA.right - AREA.left)) * (scenario.events.length - 1)));
  stop();
};
const asked = new URLSearchParams(location.search).get("scenario");
choose(scenarios.find((item) => item.id === asked) || scenarios.find((item) => item.id === "sms"));
