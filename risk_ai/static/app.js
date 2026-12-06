"use strict";

const byId = (id) => document.getElementById(id);
const PALETTE = ["#e6b260", "#69b9a5", "#df8477", "#a39ad8", "#85bce0"];
const BOARD_W = 1000;
const BOARD_H = 600;
const FORMAT = new Intl.NumberFormat(undefined, { maximumFractionDigits: 1 });
const DATE = new Intl.DateTimeFormat(undefined, { dateStyle: "medium", timeStyle: "short" });
const MODEL_OPTIONS = [
  ["heuristic", "Heuristic baseline"],
  ["random", "Random baseline"],
];
const PHASE_LABELS = {
  claim: "Claim territory",
  setup: "Setup",
  trade: "Card trade",
  reinforce: "Reinforce",
  attack: "Attack",
  defend: "Defend",
  occupy: "Occupy",
  fortify: "Fortify",
  fortify_move: "Fortify movement",
  finished: "Finished",
};
const CHART_METRICS = {
  win_rate: { label: "Win rate", color: "#23715d", format: percent },
  mean_return: { label: "Mean return", color: "#946a2c", format: amount },
  steps_per_second: { label: "Training speed", color: "#356684", format: amount },
  policy_loss: { label: "Policy loss", color: "#855177", format: decimal },
  value_loss: { label: "Value loss", color: "#87563d", format: decimal },
  entropy: { label: "Policy entropy", color: "#477540", format: decimal },
};

let board;
let cells;
let opening;
let metrics = [];
let checkpoints = [];
let replay;
let frameIndex = 0;
let playbackTimer;
let statePosition;
let arenaBusy = false;
let stateBusy = false;
const maps = new Map();

function amount(value) {
  return Number.isFinite(value) ? FORMAT.format(value) : "—";
}

function decimal(value) {
  return Number.isFinite(value) ? Number(value.toPrecision(3)).toString() : "—";
}

function percent(value) {
  return Number.isFinite(value) ? amount(value * 100) + "%" : "—";
}

function playerName(id) {
  return "Player " + (id + 1);
}

function territoryName(id) {
  return board?.territories[id]?.name || "territory";
}

function policyName(spec) {
  return MODEL_OPTIONS.find(([key]) => key === spec)?.[1] || spec;
}

function formatBytes(bytes) {
  if (bytes >= 1024 * 1024) return amount(bytes / (1024 * 1024)) + " MB";
  if (bytes >= 1024) return amount(bytes / 1024) + " KB";
  return amount(bytes) + " B";
}

async function request(url, payload) {
  const options = payload === undefined ? {} : {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  };
  const response = await fetch(url, options);
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || "The request failed.");
  return data;
}

function status(id, message, failed = false) {
  const node = byId(id);
  node.textContent = message;
  node.classList.toggle("error", failed);
}

function changeView(focusHeading = false) {
  const name = location.hash.slice(1);
  const view = ["training", "arena", "state"].includes(name) ? name : "training";
  document.querySelectorAll(".view").forEach((section) => {
    section.hidden = section.id !== view + "-view";
  });
  document.querySelectorAll("[data-view]").forEach((link) => {
    if (link.dataset.view === view) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  });
  if (view !== "arena") stopPlayback();
  if (focusHeading) {
    const heading = byId(view + "-title");
    heading.tabIndex = -1;
    heading.focus({ preventScroll: true });
    window.scrollTo(0, 0);
  }
  requestAnimationFrame(renderCanvases);
}

function canvasSurface(canvas) {
  const { width, height } = canvas.getBoundingClientRect();
  if (!width || !height) return null;
  const scale = Math.min(window.devicePixelRatio || 1, 2);
  const backingWidth = Math.round(width * scale);
  const backingHeight = Math.round(height * scale);
  if (canvas.width !== backingWidth || canvas.height !== backingHeight) {
    canvas.width = backingWidth;
    canvas.height = backingHeight;
  }
  const context = canvas.getContext("2d");
  if (!context) return null;
  context.setTransform(scale, 0, 0, scale, 0, 0);
  context.clearRect(0, 0, width, height);
  return { context, width, height };
}

function drawChart() {
  const canvas = byId("learning-chart");
  const surface = canvasSurface(canvas);
  if (!surface) return;
  const { context: ctx, width, height } = surface;
  const key = byId("chart-metric").value;
  const metric = CHART_METRICS[key];
  const needsResults = key === "win_rate" || key === "mean_return";
  const points = metrics
    .filter((row) => Number.isFinite(row.update) && Number.isFinite(row[key]) && (!needsResults || row.episodes > 0))
    .map((row) => [row.update, row[key]]);
  const empty = !points.length;
  byId("chart-empty").hidden = !empty;
  byId("chart-empty").textContent = metrics.length
    ? "Waiting for the first completed game."
    : "Start a training run to see the curve.";
  canvas.setAttribute("aria-label", empty
    ? metric.label + " chart. No data yet."
    : metric.label + ", last update " + points.at(-1)[0] + ": " + metric.format(points.at(-1)[1]));
  const bounds = { left: 43, right: width - 10, top: 12, bottom: height - 28 };
  const xRange = bounds.right - bounds.left;
  const yRange = bounds.bottom - bounds.top;
  const minX = empty ? 0 : points[0][0];
  const maxX = empty ? 100 : points.at(-1)[0];
  let minY = 0;
  let maxY = 1;
  if (key !== "win_rate" && !empty) {
    minY = Math.min(...points.map(([, value]) => value));
    maxY = Math.max(...points.map(([, value]) => value));
    const padding = Math.max((maxY - minY) * .12, Math.abs(maxY) * .08, .002);
    minY -= padding;
    maxY += padding;
  }
  const tx = (x) => bounds.left + (maxX === minX ? .5 : (x - minX) / (maxX - minX)) * xRange;
  const ty = (y) => bounds.bottom - (y - minY) / (maxY - minY) * yRange;
  ctx.lineWidth = 1;
  ctx.font = '11px "Segoe UI", sans-serif';
  ctx.fillStyle = "#5b6d64";
  ctx.strokeStyle = "#e4e8dd";
  ctx.textAlign = "right";
  ctx.textBaseline = "middle";
  for (let index = 0; index <= 4; index++) {
    const fraction = index / 4;
    const y = Math.round(bounds.top + fraction * yRange) + .5;
    ctx.beginPath();
    ctx.moveTo(bounds.left, y);
    ctx.lineTo(bounds.right, y);
    ctx.stroke();
    if (!empty) ctx.fillText(metric.format(maxY - fraction * (maxY - minY)), bounds.left - 7, y);
  }
  ctx.textAlign = "center";
  const xTicks = Math.min(5, Math.max(1, maxX - minX + 1));
  for (let index = 0; index < xTicks; index++) {
    const fraction = xTicks === 1 ? .5 : index / (xTicks - 1);
    const x = Math.round(bounds.left + fraction * xRange) + .5;
    ctx.beginPath();
    ctx.moveTo(x, bounds.top);
    ctx.lineTo(x, bounds.bottom);
    ctx.stroke();
    if (!empty) ctx.fillText(String(Math.round(minX + fraction * (maxX - minX))), x, height - 12);
  }
  if (empty) return;

  const screenPoints = points.map(([x, y]) => [tx(x), ty(y)]);
  const trace = () => {
    ctx.moveTo(...screenPoints[0]);
    screenPoints.slice(1).forEach(([x, y]) => ctx.lineTo(x, y));
  };
  if (screenPoints.length > 1) {
    const fill = ctx.createLinearGradient(0, bounds.top, 0, bounds.bottom);
    fill.addColorStop(0, metric.color + "38");
    fill.addColorStop(1, metric.color + "07");
    ctx.beginPath();
    trace();
    ctx.lineTo(screenPoints.at(-1)[0], bounds.bottom);
    ctx.lineTo(screenPoints[0][0], bounds.bottom);
    ctx.closePath();
    ctx.fillStyle = fill;
    ctx.fill();
    ctx.beginPath();
    trace();
    ctx.strokeStyle = metric.color;
    ctx.lineWidth = 2.5;
    ctx.lineJoin = "round";
    ctx.stroke();
  }
  ctx.beginPath();
  ctx.arc(...screenPoints.at(-1), 4, 0, 2 * Math.PI);
  ctx.fillStyle = metric.color;
  ctx.fill();
}

function refreshModelOptions() {
  const models = checkpoints.map(({ name }) => [name, name]);
  for (const select of document.querySelectorAll(".model-select")) {
    const selection = select.value
      || (select.id === "arena-first" ? models[0]?.[0] : null)
      || (select.id === "arena-second" ? models[1]?.[0] : null)
      || select.dataset.default;
    const options = [...models, ...MODEL_OPTIONS].map(([value, label]) => new Option(label, value));
    select.replaceChildren(...options);
    select.value = options.some((option) => option.value === selection) ? selection : select.dataset.default;
  }
}

function drawCheckpoints() {
  const rows = byId("checkpoint-rows");
  const description = byId("checkpoints-description");
  if (!checkpoints.length) {
    const row = document.createElement("tr");
    const cell = row.insertCell();
    cell.colSpan = 4;
    cell.className = "table-empty";
    cell.textContent = "Checkpoints appear here after training saves them.";
    rows.replaceChildren(row);
    description.textContent = "Saved policies from this training run";
    return;
  }
  description.textContent = "Showing the " + Math.min(6, checkpoints.length) + " most recent of " + checkpoints.length;
  const items = checkpoints.slice(0, 6).map(({ name, modified, bytes }) => {
    const row = document.createElement("tr");
    const nameCell = row.insertCell();
    nameCell.className = "checkpoint-name";
    nameCell.textContent = name;
    row.insertCell().textContent = DATE.format(modified * 1000);
    row.insertCell().textContent = formatBytes(bytes);
    const link = document.createElement("a");
    link.className = "text-button";
    link.href = "#arena";
    link.textContent = "Use in arena";
    link.setAttribute("aria-label", "Use " + name + " in arena");
    link.addEventListener("click", () => { byId("arena-first").value = name; });
    row.insertCell().append(link);
    return row;
  });
  rows.replaceChildren(...items);
}

async function updateOverview() {
  try {
    const data = await request("/api/overview");
    const previousCheckpointNames = checkpoints.map((item) => item.name).join("|");
    const previousCheckpointTimes = checkpoints.map((item) => item.modified).join("|");
    metrics = data.metrics;
    checkpoints = data.checkpoints;
    byId("feed-status").textContent = "Connected";
    byId("feed-dot").className = "feed-dot connected";
    byId("run-indicator").textContent = data.run;
    const recent = metrics.at(-1) || {};
    const lastComplete = metrics.findLast((row) => row.episodes > 0) || recent;
    byId("metric-episodes").textContent = amount(recent.episodes);
    byId("metric-update").textContent = recent.update ? "Through update " + recent.update : "Across this training run";
    byId("metric-win").textContent = lastComplete.episodes ? percent(lastComplete.win_rate) : "—";
    byId("metric-return").textContent = lastComplete.episodes ? amount(lastComplete.mean_return) : "—";
    byId("metric-speed").textContent = amount(recent.steps_per_second);
    byId("metric-device").textContent = recent.device
      ? "Actions/sec · " + recent.device.toUpperCase()
      : "Environment actions per second";
    const selectorsEmpty = !byId("arena-first").options.length;
    const checkpointListChanged = previousCheckpointNames !== checkpoints.map((item) => item.name).join("|");
    if (selectorsEmpty || checkpointListChanged) {
      refreshModelOptions();
    }
    if (selectorsEmpty || checkpointListChanged || previousCheckpointTimes !== checkpoints.map((item) => item.modified).join("|")) {
      drawCheckpoints();
    }
    drawChart();
  } catch (error) {
    byId("feed-status").textContent = "Disconnected";
    byId("feed-dot").className = "feed-dot offline";
    byId("run-indicator").textContent = "Feed unavailable";
  }
}

function clipCell(polygon, center, other) {
  const normalX = other.x - center.x;
  const normalY = other.y - center.y;
  const midpointX = (center.x + other.x) / 2;
  const midpointY = (center.y + other.y) / 2;
  const distance = ([x, y]) => (x - midpointX) * normalX + (y - midpointY) * normalY;
  const clipped = [];
  let previous = polygon.at(-1);
  for (const point of polygon) {
    const first = distance(previous);
    const second = distance(point);
    if ((first <= 0) !== (second <= 0)) {
      const ratio = first / (first - second);
      clipped.push([previous[0] + ratio * (point[0] - previous[0]), previous[1] + ratio * (point[1] - previous[1])]);
    }
    if (second <= 0) clipped.push(point);
    previous = point;
  }
  return clipped;
}

function makeCells() {
  return board.territories.map((territory) => {
    let polygon = [[0, 0], [BOARD_W, 0], [BOARD_W, BOARD_H], [0, BOARD_H]];
    for (const other of board.territories) {
      if (other.region === territory.region && other.id !== territory.id) {
        polygon = clipCell(polygon, territory, other);
      }
    }
    return polygon;
  });
}

function tracePolygon(ctx, points) {
  ctx.beginPath();
  ctx.moveTo(...points[0]);
  for (const vertex of points.slice(1)) ctx.lineTo(...vertex);
  ctx.closePath();
}

function traceRoute(ctx, first, second) {
  ctx.beginPath();
  if (Math.abs(first.x - second.x) < 620) {
    ctx.moveTo(first.x, first.y);
    ctx.lineTo(second.x, second.y);
    return;
  }
  const [west, east] = [first, second].sort((a, b) => a.x - b.x);
  ctx.moveTo(west.x, west.y);
  ctx.lineTo(east.x - BOARD_W, east.y);
  ctx.moveTo(west.x + BOARD_W, west.y);
  ctx.lineTo(east.x, east.y);
}

function drawCompass(ctx) {
  ctx.save();
  ctx.translate(65, 476);
  ctx.strokeStyle = "#bacbb26e";
  ctx.fillStyle = "#d4bc86";
  ctx.lineWidth = 1.3;
  ctx.beginPath();
  ctx.arc(0, 0, 24, 0, 2 * Math.PI);
  ctx.stroke();
  ctx.fillText("N", 0, -36);
  tracePolygon(ctx, [[0, -23], [5, -5], [18, 0], [5, 5], [0, 23], [-5, 5], [-18, 0], [-5, -5]]);
  ctx.stroke();
  tracePolygon(ctx, [[0, -23], [5, -5], [0, 0], [-5, -5]]);
  ctx.fill();
  ctx.restore();
}

function drawMap(id) {
  const canvas = byId(id);
  const surface = canvasSurface(canvas);
  if (!surface || !board) return;
  const { context: ctx, width, height } = surface;
  const view = maps.get(id) || {};
  const state = view.state;
  const action = view.action;
  const scale = Math.min(width / BOARD_W, height / BOARD_H);
  const xOffset = (width - BOARD_W * scale) / 2;
  const yOffset = (height - BOARD_H * scale) / 2;
  if (view.state !== undefined) Object.assign(view, { xOffset, yOffset, scale });
  const ocean = ctx.createRadialGradient(width * .58, height * .37, 0, width * .58, height * .37, width * .7);
  ocean.addColorStop(0, "#2a534b");
  ocean.addColorStop(1, "#133630");
  ctx.fillStyle = ocean;
  ctx.fillRect(0, 0, width, height);
  ctx.save();
  ctx.translate(xOffset, yOffset);
  ctx.scale(scale, scale);
  ctx.strokeStyle = "#a7c8ac2b";
  ctx.lineWidth = 1.4;
  for (let x = 25; x < BOARD_W; x += 50) {
    ctx.beginPath();
    ctx.moveTo(x, 20);
    ctx.lineTo(x, BOARD_H - 20);
    ctx.stroke();
  }
  for (let y = 25; y < BOARD_H; y += 50) {
    ctx.beginPath();
    ctx.moveTo(20, y);
    ctx.lineTo(BOARD_W - 20, y);
    ctx.stroke();
  }
  ctx.strokeStyle = "#b5c9ac55";
  ctx.strokeRect(22, 22, BOARD_W - 44, BOARD_H - 44);
  ctx.font = "13px Georgia, serif";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  drawCompass(ctx);

  for (const [source, target] of board.edges) {
    const first = board.territories[source];
    const second = board.territories[target];
    if (first.region === second.region) continue;
    traceRoute(ctx, first, second);
    ctx.strokeStyle = "#d2be86a9";
    ctx.lineWidth = 2.5;
    ctx.setLineDash([4, 7]);
    ctx.stroke();
  }
  ctx.setLineDash([]);
  for (const region of board.regions) {
    tracePolygon(ctx, region.outline);
    ctx.fillStyle = region.color;
    ctx.fill();
    ctx.save();
    ctx.clip();
    for (const territory of board.territories.filter((tile) => tile.region === region.id)) {
      const owner = state?.owners[territory.id];
      const color = PALETTE[owner];
      tracePolygon(ctx, cells[territory.id]);
      ctx.fillStyle = color ? color + "56" : "#09241c24";
      ctx.fill();
      ctx.strokeStyle = "#122f2a68";
      ctx.lineWidth = 2;
      ctx.stroke();
    }
    ctx.restore();
    tracePolygon(ctx, region.outline);
    ctx.strokeStyle = "#e0cb9294";
    ctx.lineWidth = 2.2;
    ctx.stroke();
  }

  for (const [source, target] of board.edges) {
    const first = board.territories[source];
    const second = board.territories[target];
    if (first.region !== second.region) continue;
    traceRoute(ctx, first, second);
    ctx.strokeStyle = "#142e2873";
    ctx.lineWidth = 2;
    ctx.stroke();
  }

  const source = board.territories[action?.source];
  const target = board.territories[action?.target];
  if (source && target) {
    traceRoute(ctx, source, target);
    ctx.strokeStyle = "#fff0bc";
    ctx.lineWidth = 4;
    ctx.stroke();
  }
  const radius = Math.max(15, 7 / scale);
  ctx.font = "700 " + Math.max(17, 8 / scale) + 'px "Segoe UI", sans-serif';
  for (const territory of board.territories) {
    const owner = state?.owners[territory.id];
    const color = PALETTE[owner] || "#d5d0a8";
    const selected = territory === target || territory === source;
    const garrison = state?.troops[territory.id];
    ctx.beginPath();
    ctx.arc(territory.x, territory.y, selected ? radius + 2 : radius, 0, 2 * Math.PI);
    ctx.fillStyle = color;
    ctx.fill();
    ctx.lineWidth = selected ? 3.8 : 2.1;
    ctx.strokeStyle = selected ? "#fff3bf" : "#142c27";
    ctx.stroke();
    ctx.fillStyle = "#142d28";
    ctx.fillText(garrison > 99 ? "99+" : garrison ?? "·", territory.x, territory.y, radius * 1.65);
  }
  ctx.restore();
}

function setMap(id, state, action = null) {
  const canvas = byId(id);
  maps.set(id, { state, action });
  if (state) {
    const occupied = state.owners.filter((owner) => owner >= 0).length;
    canvas.setAttribute("aria-label", "Atlas Arena map. " + state.players + " players, " + occupied
      + " occupied territories. " + (PHASE_LABELS[state.phase] || state.phase) + " phase.");
  }
  drawMap(id);
}

function updateMapTooltip(id, tooltipId, event) {
  const view = maps.get(id);
  const tooltip = byId(tooltipId);
  const rect = event.currentTarget.getBoundingClientRect();
  if (!view?.scale || !view.state) return;
  const x = (event.clientX - rect.left - view.xOffset) / view.scale;
  const y = (event.clientY - rect.top - view.yOffset) / view.scale;
  const nearby = board.territories.find((tile) => Math.hypot(tile.x - x, tile.y - y) < Math.max(23, 12 / view.scale));
  tooltip.hidden = !nearby;
  if (!nearby) return;
  const owner = view.state.owners[nearby.id];
  const garrison = view.state.troops[nearby.id];
  tooltip.textContent = nearby.name + " · " + (owner < 0 ? "Unclaimed" : playerName(owner) + " · " + garrison);
  const maxX = rect.width - tooltip.offsetWidth - 5;
  tooltip.style.left = Math.max(4, Math.min(maxX, event.clientX - rect.left + 10)) + "px";
  tooltip.style.top = Math.max(4, event.clientY - rect.top - 33) + "px";
}

function renderCanvases() {
  drawChart();
  for (const name of ["preview-map", "arena-map", "state-map"]) drawMap(name);
}

function updateLegend(id, state, agents) {
  const target = byId(id);
  if (!state) {
    target.replaceChildren();
    return;
  }
  const counts = Array(state.players).fill(0);
  for (const owner of state.owners) {
    if (owner >= 0) counts[owner]++;
  }
  const tokens = counts.map((count, index) => {
    const token = document.createElement("span");
    token.className = "seat-token";
    const mark = document.createElement("i");
    mark.style.backgroundColor = PALETTE[index];
    mark.setAttribute("aria-hidden", "true");
    const label = playerName(index) + " · " + count;
    token.append(mark, label);
    token.setAttribute("aria-label", playerName(index) + ", " + count + " territories");
    if (agents?.[index]) token.title = policyName(agents[index]);
    return token;
  });
  target.replaceChildren(...tokens);
}

function updateTerritories(id, state) {
  const details = byId(id);
  if (!details.open || !state || !board) return;
  const list = details.querySelector("ul");
  const rows = board.territories.map((tile) => {
    const item = document.createElement("li");
    const name = document.createElement("strong");
    name.textContent = tile.name;
    const owner = state.owners[tile.id];
    item.append(name, owner < 0 ? "Unclaimed" : playerName(owner) + " · " + state.troops[tile.id] + " troops");
    return item;
  });
  list.replaceChildren(...rows);
}

function actionLabel(frame) {
  const action = frame.event || frame.action;
  if (!action) return "Opening position";
  const source = territoryName(action.source);
  const target = territoryName(action.target);
  const quantity = action.amount;
  switch (action.kind) {
    case "claim": return "Claimed " + target;
    case "deploy": return "Deployed " + quantity + " to " + target;
    case "attack": return "Attacked " + target + " from " + source;
    case "defend": return "Defended " + target;
    case "occupy": return "Occupied " + target + " with " + quantity;
    case "trade": return "Traded cards for " + action.bonus + " troops";
    case "fortify": return "Selected " + source + " for fortification";
    case "fortify_move": return "Moved " + quantity + " from " + source + " to " + target;
    case "pass": return "Passed " + (PHASE_LABELS[action.phase] || action.phase).toLowerCase();
    default: return action.kind;
  }
}

function actionDetail(frame, index) {
  const event = frame.event;
  let detail = "#" + index + " · " + playerName(frame.actor);
  if (event?.attack_roll) {
    detail += " · Rolls " + event.attack_roll.join(",") + " vs " + event.defense_roll.join(",");
    detail += " · Losses " + event.attack_losses + " / " + event.defense_losses;
  }
  if (event?.eliminated != null) detail += " · " + playerName(event.eliminated) + " eliminated";
  return detail;
}

function actionItem(frame, index, active, onClick) {
  const item = document.createElement("li");
  item.className = active ? "action-item active" : "action-item";
  const title = document.createElement("strong");
  title.textContent = actionLabel(frame);
  const detail = document.createElement("span");
  detail.textContent = actionDetail(frame, index);
  if (onClick) {
    const button = document.createElement("button");
    button.type = "button";
    button.append(title, detail);
    if (active) button.setAttribute("aria-current", "step");
    button.addEventListener("click", onClick);
    item.append(button);
  } else {
    item.append(title, detail);
  }
  return item;
}

function positionLabel(state) {
  if (state.done) return state.winner == null ? "Match drawn" : playerName(state.winner) + " wins";
  if (state.turn === 0) return playerName(state.player) + " to move";
  return "Turn " + state.turn + " · " + playerName(state.player) + " to move";
}

function resultLabel(result) {
  if (result.truncated) return "Action limit reached";
  if (!result.state.done) return "Position advanced";
  if (result.winner == null) return "Draw";
  if (result.outcome === "turn_limit") return playerName(result.winner) + " wins on the turn limit";
  return playerName(result.winner) + " wins by conquest";
}

function showArenaFrame() {
  const frame = replay?.frames[frameIndex];
  const state = frame?.state || opening;
  if (!state) return;
  setMap("arena-map", state, frame?.event || frame?.action);
  updateLegend("arena-legend", state, replay?.agents);
  updateTerritories("arena-territories", state);
  byId("match-position").textContent = replay ? positionLabel(state) : "Opening position";
  byId("match-phase").textContent = replay ? PHASE_LABELS[state.phase] : "Ready";
  byId("replay-position").value = frameIndex;
  byId("replay-position").setAttribute("aria-valuetext", "Action " + frameIndex + " of " + (replay?.actions || 0));
  byId("replay-back").disabled = !replay || frameIndex === 0;
  byId("replay-next").disabled = !replay || frameIndex >= replay.actions;
  const actions = byId("moves-list");
  if (replay) {
    byId("moves-count").textContent = "Action " + amount(frameIndex) + " of " + amount(replay.actions);
    const first = Math.max(1, frameIndex - 8);
    const last = Math.min(replay.actions, Math.max(10, frameIndex + 2));
    const nodes = [];
    for (let index = first; index <= last; index++) {
      nodes.push(actionItem(replay.frames[index], index, index === frameIndex, () => {
        stopPlayback();
        chooseArenaFrame(index);
        actions.querySelector('[aria-current="step"]')?.focus();
      }));
    }
    const oldScroll = actions.scrollTop;
    actions.replaceChildren(...nodes);
    actions.scrollTop = oldScroll;
  }
}

function chooseArenaFrame(index) {
  if (!replay) return;
  frameIndex = Math.max(0, Math.min(replay.actions, index));
  showArenaFrame();
  if (frameIndex === replay.actions) stopPlayback();
}

function stopPlayback() {
  clearInterval(playbackTimer);
  playbackTimer = undefined;
  byId("replay-play").textContent = "Play";
}

function startPlayback() {
  if (!replay?.actions) return;
  if (frameIndex === replay.actions) chooseArenaFrame(0);
  byId("replay-play").textContent = "Pause";
  playbackTimer = setInterval(() => {
    const speed = Number(byId("replay-speed").value);
    chooseArenaFrame(frameIndex + (speed >= 12 ? 3 : 1));
  }, 420 / Math.min(Number(byId("replay-speed").value), 4));
}

async function runArena(event) {
  event.preventDefault();
  if (arenaBusy) return;
  const payload = {
    first: byId("arena-first").value,
    second: byId("arena-second").value,
    players: Number(byId("arena-players").value),
    seed: Number(byId("arena-seed").value),
  };
  stopPlayback();
  arenaBusy = true;
  byId("arena-run").disabled = true;
  status("arena-status", "Playing the match…");
  try {
    replay = await request("/api/replay", payload);
    byId("replay-position").max = replay.actions;
    byId("replay-position").disabled = replay.actions === 0;
    byId("replay-play").disabled = replay.actions === 0;
    chooseArenaFrame(0);
    const pairing = policyName(payload.first) + " vs. " + policyName(payload.second);
    status("arena-status", pairing + " · " + resultLabel(replay) + " · " + amount(replay.actions) + " actions");
  } catch (error) {
    status("arena-status", error.message, true);
  } finally {
    arenaBusy = false;
    byId("arena-run").disabled = false;
  }
}

function currentStatePayload() {
  const raw = byId("state-json").value.trim();
  try {
    return JSON.parse(raw);
  } catch {
    throw new Error("Enter a valid JSON game state.");
  }
}

function showState(state, frames = [], replaceInput = false) {
  statePosition = state;
  const action = frames.at(-1);
  setMap("state-map", state, action?.event || action?.action);
  updateLegend("state-legend", state);
  updateTerritories("state-territories", state);
  byId("state-position").textContent = positionLabel(state);
  byId("state-phase").textContent = PHASE_LABELS[state.phase];
  byId("state-download").disabled = false;
  if (replaceInput) {
    const input = byId("state-json");
    input.value = displayJson(state);
    input.scrollTop = 0;
  }
  const list = byId("state-moves");
  const first = Math.max(1, frames.length - 40);
  list.replaceChildren(...frames.slice(first).map((frame, index) => actionItem(frame, index + first)));
}

function displayJson(state) {
  const properties = Object.entries(state).map(([key, value]) => "  " + JSON.stringify(key) + ": " + JSON.stringify(value));
  return "{\n" + properties.join(",\n") + "\n}";
}

async function stateRequest(url, payload, completion, replaceInput = true) {
  if (stateBusy) return;
  stateBusy = true;
  const buttons = ["load-example", "state-preview", "state-run"].map(byId);
  buttons.forEach((button) => { button.disabled = true; });
  status("state-status", "Working…");
  try {
    const result = await request(url, payload());
    showState(result.state, result.frames, replaceInput);
    status("state-status", completion(result));
  } catch (error) {
    status("state-status", error.message, true);
  } finally {
    stateBusy = false;
    buttons.forEach((button) => { button.disabled = false; });
  }
}

function exportState() {
  if (!statePosition) return;
  const data = new Blob([displayJson(statePosition) + "\n"], { type: "application/json" });
  const url = URL.createObjectURL(data);
  const link = document.createElement("a");
  link.href = url;
  link.download = "atlas-position.json";
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

async function loadBoard() {
  try {
    const data = await request("/api/board");
    board = data.board;
    cells = makeCells();
    opening = data.opening;
    byId("board-summary").textContent = board.territories.length + " territories · " + board.regions.length + " regions";
    setMap("preview-map", opening);
    updateLegend("preview-legend", opening);
    if (!replay) showArenaFrame();
    drawMap("state-map");
    updateTerritories("state-territories", statePosition);
  } catch (error) {
    byId("board-summary").textContent = "Map unavailable. Reload to retry.";
  }
}

function init() {
  window.addEventListener("hashchange", () => changeView(true));
  window.addEventListener("resize", renderCanvases);
  byId("chart-metric").addEventListener("change", drawChart);
  byId("arena-players").addEventListener("change", (event) => {
    const count = Number(event.target.value);
    const order = Array.from({ length: count }, (_, index) => index % 2 === 0 ? "A" : "B");
    byId("seat-order").textContent = "Seat order: " + order.join(" · ");
  });
  byId("arena-form").addEventListener("submit", runArena);
  byId("replay-back").addEventListener("click", () => { stopPlayback(); chooseArenaFrame(frameIndex - 1); });
  byId("replay-next").addEventListener("click", () => { stopPlayback(); chooseArenaFrame(frameIndex + 1); });
  byId("replay-play").addEventListener("click", () => { if (playbackTimer) stopPlayback(); else startPlayback(); });
  byId("replay-speed").addEventListener("change", () => {
    if (playbackTimer) { stopPlayback(); startPlayback(); }
  });
  byId("replay-position").addEventListener("input", (event) => {
    stopPlayback();
    chooseArenaFrame(Number(event.target.value));
  });
  byId("load-example").addEventListener("click", () => {
    stateRequest("/api/state/example", () => ({}), () => "Example position loaded.");
  });
  byId("state-preview").addEventListener("click", () => {
    stateRequest("/api/state/validate", () => ({ state: currentStatePayload() }), () => "Position loaded.", false);
  });
  byId("state-form").addEventListener("submit", (event) => {
    event.preventDefault();
    stateRequest("/api/state/step", () => ({
      state: currentStatePayload(),
      agent: byId("state-agent").value,
      until: byId("state-until").value,
    }), (result) => resultLabel(result) + " · " + amount(result.actions) + (result.actions === 1 ? " action" : " actions"));
  });
  byId("state-file").addEventListener("change", async (event) => {
    const file = event.target.files[0];
    if (!file) return;
    try {
      if (file.size > 950_000) throw new Error("Choose a JSON file smaller than 950 KB.");
      byId("state-json").value = await file.text();
      await stateRequest("/api/state/validate", () => ({ state: currentStatePayload() }), () => "Position loaded.", false);
    } catch (error) {
      status("state-status", error.message, true);
    } finally {
      event.target.value = "";
    }
  });
  byId("state-download").addEventListener("click", exportState);
  byId("arena-territories").addEventListener("toggle", () => {
    updateTerritories("arena-territories", replay?.frames[frameIndex]?.state || opening);
  });
  byId("state-territories").addEventListener("toggle", () => updateTerritories("state-territories", statePosition));
  for (const [name, tooltip] of [["arena-map", "arena-tooltip"], ["state-map", "state-tooltip"]]) {
    byId(name).addEventListener("pointermove", (event) => updateMapTooltip(name, tooltip, event));
    byId(name).addEventListener("pointerleave", () => { byId(tooltip).hidden = true; });
  }
  changeView();
  loadBoard();
  updateOverview();
  setInterval(updateOverview, 4000);
}

init();
