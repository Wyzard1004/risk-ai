"use strict";

const playSessionKey = "atlas-active-match";
const playInstructions = {
  claim: "Choose an unclaimed territory, then confirm the claim.",
  setup: "Choose a territory you own and place your starting troops.",
  trade: "Trade a set of cards for reinforcements.",
  reinforce: "Choose a territory you own and place reinforcements.",
  attack: "Choose an origin and an enemy target, then choose how many dice to roll.",
  defend: "Choose how many dice to roll against the attack.",
  occupy: "Move troops into the territory you captured.",
  fortify: "Choose a territory to move troops from, or end your turn.",
  fortify_move: "Choose a connected territory to receive troops, or end your turn.",
};

let playMatch;
let playBusy = false;
let playSource = null;
let playTarget = null;

function playOptions(values, placeholder) {
  const options = values.map((id) => new Option(territoryName(id), String(id)));
  return [new Option(placeholder, ""), ...options];
}

function playSelection() {
  const actions = playMatch?.legal_actions || [];
  const phase = playMatch?.state.phase;
  const sources = [...new Set(actions.filter((action) => ["attack", "fortify"].includes(action.kind))
    .map((action) => action.source))];
  if (!sources.includes(playSource)) playSource = sources.length === 1 ? sources[0] : null;
  const targetMoves = actions.filter((action) => ["claim", "deploy", "fortify_move"].includes(action.kind)
    || (action.kind === "attack" && action.source === playSource));
  const targets = [...new Set(targetMoves.map((action) => action.target))];
  if (!targets.includes(playTarget)) playTarget = targets.length === 1 ? targets[0] : null;
  const available = actions.filter((action) => {
    if (action.kind === "attack") return action.source === playSource && action.target === playTarget;
    if (action.kind === "fortify") return action.source === playSource;
    if (targetMoves.includes(action)) return action.target === playTarget;
    return ["pass", "trade", "defend", "occupy"].includes(action.kind);
  });
  return { phase, sources, targets, available };
}

function renderPlay() {
  const state = playMatch?.state || opening;
  const selection = playSelection();
  if (state) {
    const highlight = playSource !== null && playTarget !== null
      ? { source: playSource, target: playTarget }
      : state.pending_source >= 0 ? { source: state.pending_source, target: playTarget ?? state.pending_target } : null;
    setMap("play-map", state, highlight, playTarget ?? playSource);
    const agents = playMatch ? Array.from({ length: state.players }, (_, seat) => seat === playMatch.human_seat ? null : playMatch.agent) : null;
    updateLegend("play-legend", state, agents, playMatch?.human_seat ?? null);
    updateTerritories("play-territories", state);
  }
  byId("play-start").disabled = playBusy;
  byId("play-position").textContent = playMatch ? positionLabel(state) : "Start a game to take your seat.";
  byId("play-phase").textContent = playMatch ? PHASE_LABELS[state.phase] : "Ready";
  const prompt = !playMatch ? "Select Start game to begin."
    : state.done ? state.winner === playMatch.human_seat ? "You won." : positionLabel(state) + "."
    : playMatch.human_eliminated ? "You were eliminated. Continue to watch the remaining players."
    : playMatch.paused ? "Continue to let the AI finish its turn."
    : playInstructions[selection.phase];
  byId("play-instruction").textContent = prompt;
  renderPlayResources();
  renderPlayChoices(selection);
  renderPlayLog();
}

function renderPlayResources() {
  const resources = byId("play-resources");
  resources.hidden = !playMatch;
  if (!playMatch) return;
  const { state, human_seat: seat } = playMatch;
  const hand = state.hands[seat];
  const tags = [hand[0] + " circles", hand[1] + " triangles", hand[2] + " squares"];
  if (state.player === seat && state.remaining > 0) tags.unshift(state.remaining + " troops to place");
  resources.replaceChildren(...tags.map((text) => {
    const tag = document.createElement("span");
    tag.textContent = text;
    return tag;
  }));
}

function renderPlayChoices({ phase, sources, targets, available }) {
  const from = byId("play-source");
  const to = byId("play-target");
  byId("play-source-field").hidden = sources.length === 0;
  byId("play-target-field").hidden = targets.length === 0;
  byId("play-target-label").textContent = ["attack", "fortify_move"].includes(phase) ? "To" : "Territory";
  from.replaceChildren(...playOptions(sources, "Choose a territory"));
  to.replaceChildren(...playOptions(targets, "Choose a territory"));
  from.value = playSource ?? "";
  to.value = playTarget ?? "";
  from.disabled = to.disabled = playBusy;
  const buttons = available.map((action) => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = action.kind === "pass" ? "secondary" : "primary";
    button.textContent = action.label;
    button.disabled = playBusy;
    button.addEventListener("click", () => submitPlay("move", action.id));
    return button;
  });
  if (playMatch?.paused && !playMatch.state.done) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "primary";
    button.textContent = "Continue AI turns";
    button.disabled = playBusy;
    button.addEventListener("click", () => submitPlay("advance"));
    buttons.push(button);
  }
  byId("play-actions").replaceChildren(...buttons);
}

function renderPlayLog() {
  const events = playMatch?.events || [];
  byId("play-log").replaceChildren(...events.slice().reverse().map((event) =>
    actionItem({ actor: event.actor, event }, event.sequence)));
}

function pickPlayTerritory(event) {
  if (!playMatch || playBusy) return;
  const tile = territoryAt("play-map", event);
  if (!tile) return;
  const { sources, targets } = playSelection();
  if (targets.includes(tile.id)) {
    playTarget = tile.id;
  } else if (sources.includes(tile.id)) {
    playSource = tile.id;
    playTarget = null;
  } else return;
  renderPlay();
}

function setPlayMatch(match) {
  playMatch = match;
  playSource = playTarget = null;
  try { sessionStorage.setItem(playSessionKey, match.id); } catch { /* The current page can still play. */ }
}

async function startPlay(event) {
  event.preventDefault();
  if (playBusy || !byId("play-agent").value) return;
  const seed = byId("play-seed").value;
  const payload = {
    players: Number(byId("play-players").value),
    human_seat: Number(byId("play-seat").value),
    agent: byId("play-agent").value,
    seed: seed === "" ? crypto.getRandomValues(new Uint32Array(1))[0] : Number(seed),
  };
  playBusy = true;
  renderPlay();
  status("play-status", "Starting game…");
  try {
    setPlayMatch(await request("/api/play/new", payload));
    status("play-status", "You are " + playerName(playMatch.human_seat) + " · Seed " + payload.seed);
  } catch (error) {
    status("play-status", error.message, true);
  } finally {
    playBusy = false;
    renderPlay();
  }
}

async function submitPlay(operation, actionId) {
  if (!playMatch || playBusy) return;
  playBusy = true;
  renderPlay();
  status("play-status", "Playing moves…");
  try {
    setPlayMatch(await request("/api/play/" + operation, {
      id: playMatch.id, revision: playMatch.revision, action_id: actionId,
    }));
    status("play-status", "You are " + playerName(playMatch.human_seat) + " · " + positionLabel(playMatch.state));
  } catch (error) {
    status("play-status", error.message, true);
    if (error.status === 409) await restorePlay(playMatch.id);
  } finally {
    playBusy = false;
    renderPlay();
    const next = byId("play-actions").querySelector(".primary:enabled")
      || [byId("play-source"), byId("play-target")].find((field) => !field.parentElement.hidden);
    if (next && !byId("play-view").hidden) next.focus({ preventScroll: true });
  }
}

async function restorePlay(id) {
  try {
    setPlayMatch(await request("/api/play/" + encodeURIComponent(id)));
    renderPlay();
  } catch (error) {
    if (error.status === 404) {
      try { sessionStorage.removeItem(playSessionKey); } catch { /* Storage is optional. */ }
      status("play-status", "The previous game expired. Start a new game.");
    }
  }
}

function setupPlay() {
  const seats = byId("play-seat");
  const count = byId("play-players");
  const refreshSeats = () => {
    const previous = Number(seats.value);
    seats.replaceChildren(...Array.from({ length: Number(count.value) }, (_, seat) => new Option(playerName(seat), seat)));
    seats.value = Math.min(previous, Number(count.value) - 1);
  };
  refreshSeats();
  count.addEventListener("change", refreshSeats);
  byId("play-map").addEventListener("click", pickPlayTerritory);
  byId("play-source").addEventListener("change", (event) => {
    playSource = event.target.value === "" ? null : Number(event.target.value);
    playTarget = null;
    renderPlay();
  });
  byId("play-target").addEventListener("change", (event) => {
    playTarget = event.target.value === "" ? null : Number(event.target.value);
    renderPlay();
  });
  byId("play-form").addEventListener("submit", startPlay);
  byId("play-territories").addEventListener("toggle", () => updateTerritories("play-territories", playMatch?.state || opening));
  try {
    const id = sessionStorage.getItem(playSessionKey);
    if (id) restorePlay(id);
  } catch { /* The current page can still start a match. */ }
}
