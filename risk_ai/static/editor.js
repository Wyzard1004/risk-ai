"use strict";

let editorState;
let editorBoard;
let editorNeighbors;
let editorTerritory = 0;
let editorFrames = [];
let editorBusy = false;
let editorVacated;

function editorOptions(id, entries, selected) {
  const control = byId(id);
  const key = JSON.stringify(entries);
  if (control.dataset.options !== key) {
    control.replaceChildren(...entries.map(([value, label]) => new Option(label, value)));
    control.dataset.options = key;
  }
  control.value = selected;
}

function editorTerritoryEntries(ids) {
  return ids.map((id) => [id, board.territories[id].name]);
}

function editorSeatEntries() {
  return Array.from({ length: editorState.players }, (_, seat) => [seat, playerName(seat)]);
}

function editorTargetIds(source) {
  return (editorNeighbors[source] || []).filter((target) => {
    const owner = editorState.owners[target];
    return owner >= 0 && owner !== editorState.turn_player;
  });
}

function editorSourceIds(phase) {
  return board.territories.map(({ id }) => id).filter((id) => {
    if (editorState.owners[id] !== editorState.turn_player || editorState.troops[id] < 2) return false;
    return phase === "fortify_move"
      ? editorNeighbors[id].some((target) => editorState.owners[target] === editorState.turn_player)
      : editorTargetIds(id).length > 0;
  });
}

function restoreEditorGarrison() {
  const target = editorState.pending_target;
  if (target >= 0 && editorState.owners[target] >= 0 && editorState.troops[target] === 0) {
    editorState.troops[target] = editorVacated?.target === target ? editorVacated.troops : 1;
  }
  editorVacated = undefined;
}

function refreshEditorBattle(source = editorState.pending_source, target = editorState.pending_target) {
  const state = editorState;
  const conflict = state.phase === "defend" || state.phase === "occupy";
  if (!conflict && state.phase !== "fortify_move") return;
  const usableSources = editorSourceIds(state.phase);
  state.pending_source = usableSources.includes(source) ? source : (usableSources[0] ?? -1);
  const usableTargets = conflict ? editorTargetIds(state.pending_source) : [];
  const nextTarget = usableTargets.includes(target) ? target : (usableTargets[0] ?? -1);
  if (state.phase === "occupy" && nextTarget !== state.pending_target) restoreEditorGarrison();
  state.pending_target = nextTarget;
  state.pending_dice = conflict && state.pending_source >= 0
    ? Math.min(state.pending_dice || 1, 3, state.troops[state.pending_source] - 1) : 0;
  state.minimum_move = state.phase === "occupy" ? state.pending_dice : 0;
  state.player = state.phase === "defend" && nextTarget >= 0 ? state.owners[nextTarget] : state.turn_player;
  if (state.phase === "occupy" && nextTarget >= 0 && state.troops[nextTarget] > 0) {
    editorVacated = { target: nextTarget, troops: state.troops[nextTarget] };
    state.troops[nextTarget] = 0;
  }
}

function refreshEditorClaim() {
  const claimed = editorState.owners.filter((owner) => owner >= 0).length;
  editorState.player = editorState.turn_player = claimed % editorState.players;
}

function refreshEditorReserves() {
  const state = editorState;
  state.setup_reserves = state.setup_reserves.map((reserve, index) => {
    if (index < state.turn_player) return 0;
    if (reserve > 0) return reserve;
    const budget = 4 + Math.ceil(state.owners.length / state.players);
    const placed = state.troops.reduce((sum, troops, id) => sum + (state.owners[id] === index ? troops : 0), 0);
    return Math.max(1, budget - placed);
  });
  state.remaining = state.setup_reserves[state.turn_player];
}

function changeEditorPhase(phase) {
  const state = editorState;
  if (state.phase === "occupy" && phase !== "occupy") restoreEditorGarrison();
  state.phase = phase;
  state.done = false;
  state.winner = null;
  state.outcome = null;
  state.player = state.turn_player;
  const setup = phase === "claim" || phase === "setup";
  state.turn = setup ? 0 : Math.max(1, state.turn);
  if (phase === "claim") refreshEditorClaim();
  if (phase === "setup") refreshEditorReserves();
  if (phase === "reinforce" && state.remaining < 1) state.remaining = 3;
  if (["claim", "attack", "defend", "occupy", "fortify", "fortify_move"].includes(phase)) state.remaining = 0;
  if (["defend", "occupy", "fortify_move"].includes(phase)) {
    refreshEditorBattle();
  } else {
    state.pending_source = state.pending_target = -1;
    state.pending_dice = state.minimum_move = 0;
  }
}

function openEditorPopup(id, focusOwner = false) {
  if (!editorState || editorBusy || !board.territories[id]) return;
  editorTerritory = id;
  byId("state-tile-popup").hidden = false;
  byId("state-tooltip").hidden = true;
  byId("state-edit-territory").setAttribute("aria-expanded", "true");
  renderEditor();
  if (focusOwner) byId("state-owner").focus({ preventScroll: true });
}

function closeEditorPopup(restoreFocus = false) {
  const popup = byId("state-tile-popup");
  if (popup.hidden) return;
  if (document.activeElement === byId("state-troops")) document.activeElement.blur();
  popup.hidden = true;
  const trigger = byId("state-edit-territory");
  trigger.setAttribute("aria-expanded", "false");
  if (restoreFocus) trigger.focus({ preventScroll: true });
}

function positionEditorPopup() {
  const popup = byId("state-tile-popup");
  const marker = board?.territories[editorTerritory];
  if (popup.hidden || !marker) return;
  const map = byId("state-map-wrap");
  const width = map.clientWidth;
  const height = map.clientHeight;
  if (!width || !height) return;
  const scale = Math.min(width / BOARD_W, height / BOARD_H);
  const margin = 8;
  const gap = Math.max(16, 17 * scale);
  const x = (width - BOARD_W * scale) / 2 + marker.x * scale;
  const y = (height - BOARD_H * scale) / 2 + marker.y * scale;
  const popupWidth = popup.offsetWidth;
  const popupHeight = popup.offsetHeight;
  let left = x - popupWidth / 2;
  let top = y + gap + popupHeight <= height - margin ? y + gap : y - gap - popupHeight;
  const fitsRight = x + gap + popupWidth <= width - margin;
  const fitsLeft = x - gap - popupWidth >= margin;
  if (fitsRight || fitsLeft) {
    left = fitsRight ? x + gap : x - gap - popupWidth;
    top = y - popupHeight / 2;
  }
  popup.style.left = Math.max(margin, Math.min(left, width - popupWidth - margin)) + "px";
  popup.style.top = Math.max(margin, Math.min(top, height - popupHeight - margin)) + "px";
}

function adjustEditorTroops(direction) {
  const input = byId("state-troops");
  if (input.disabled) return;
  const current = Number.isSafeInteger(input.valueAsNumber) ? input.valueAsNumber : editorState.troops[editorTerritory];
  input.value = editorNumber(current + direction, Number(input.min), Number(input.max));
  input.dispatchEvent(new Event("change"));
}

function editorNumber(value, min, max) {
  if (!Number.isSafeInteger(value)) return min;
  return Math.min(max, Math.max(min, value));
}

function editorNumberInput(labelText, value, min, max, onChange) {
  const label = document.createElement("label");
  label.textContent = labelText;
  const input = document.createElement("input");
  input.type = "number";
  input.min = min;
  input.max = max;
  input.step = 1;
  input.value = value;
  input.required = true;
  input.addEventListener("change", () => {
    const next = editorNumber(input.valueAsNumber, min, max);
    input.value = next;
    onChange(next);
    clearEditorResult();
  });
  label.append(input);
  return label;
}

function renderEditorReserves() {
  const container = byId("state-reserves");
  container.hidden = editorState.phase !== "setup";
  if (container.hidden) return;
  container.replaceChildren(...editorState.setup_reserves.map((value, seat) => {
    const finished = seat < editorState.turn_player;
    return editorNumberInput(playerName(seat) + " reserves", value, finished ? 0 : 1, finished ? 0 : 9999, (next) => {
      editorState.setup_reserves[seat] = next;
      editorState.remaining = editorState.setup_reserves[editorState.turn_player];
    });
  }));
}

function renderEditorHands() {
  const groups = editorState.hands.map((hand, seat) => {
    const group = document.createElement("fieldset");
    group.className = "editor-hand";
    const legend = document.createElement("legend");
    legend.textContent = playerName(seat) + " cards";
    const inputs = ["Circle", "Triangle", "Square"].map((symbol, index) => editorNumberInput(symbol, hand[index], 0, 9999, (next) => {
      editorState.hands[seat][index] = next;
    }));
    group.append(legend, ...inputs);
    return group;
  });
  byId("state-hands").replaceChildren(...groups);
}

function renderEditorBattle() {
  const { phase, pending_source: source, pending_target: target, pending_dice: dice } = editorState;
  const conflict = phase === "defend" || phase === "occupy";
  byId("state-battle").hidden = !conflict && phase !== "fortify_move";
  byId("state-target-field").hidden = !conflict;
  byId("state-dice-field").hidden = !conflict;
  if (byId("state-battle").hidden) return;
  const sources = editorTerritoryEntries(editorSourceIds(phase));
  const targets = conflict ? editorTerritoryEntries(editorTargetIds(source)) : [];
  const diceOptions = Array.from({ length: Math.max(0, Math.min(3, editorState.troops[source] - 1)) || 0 }, (_, index) => [index + 1, index + 1]);
  editorOptions("state-source", sources.length ? sources : [[-1, "No valid source"]], source);
  editorOptions("state-target", targets.length ? targets : [[-1, "No valid target"]], target);
  editorOptions("state-dice", diceOptions, dice);
}

function initEditorBoard() {
  editorBoard = board;
  editorNeighbors = board.territories.map(() => []);
  for (const [source, target] of board.edges) {
    editorNeighbors[source].push(target);
    editorNeighbors[target].push(source);
  }
  const groups = board.regions.map((region) => {
    const group = document.createElement("optgroup");
    group.label = region.name;
    group.append(...board.territories.filter((tile) => tile.region === region.id).map((tile) => new Option(tile.name, tile.id)));
    return group;
  });
  byId("state-territory").replaceChildren(...groups);
  editorState = structuredClone(opening);
}

function renderEditor() {
  if (!board || !opening) return;
  if (editorBoard !== board) initEditorBoard();
  const state = editorState;
  const actorOptions = editorSeatEntries();
  const owner = state.owners[editorTerritory];
  const territory = byId("state-territory");
  territory.value = editorTerritory;
  territory.disabled = editorBusy;
  byId("state-edit-territory").disabled = editorBusy;
  byId("state-tile-title").textContent = board.territories[editorTerritory].name;
  const ownerOptions = state.phase === "claim" || owner === -1 ? [[-1, "Unclaimed"], ...actorOptions] : actorOptions;
  editorOptions("state-owner", ownerOptions, owner);
  byId("state-owner").disabled = editorBusy;
  const troops = byId("state-troops");
  const vacated = state.phase === "occupy" && state.pending_target === editorTerritory;
  troops.min = owner < 0 || vacated ? 0 : 1;
  troops.value = state.troops[editorTerritory];
  troops.disabled = editorBusy || owner < 0 || vacated;
  byId("state-troops-minus").disabled = troops.disabled || Number(troops.value) <= Number(troops.min);
  byId("state-troops-plus").disabled = troops.disabled || Number(troops.value) >= Number(troops.max);
  editorOptions("state-edit-phase", Object.entries(PHASE_LABELS).filter(([phase]) => phase !== "finished" || state.done), state.phase);
  editorOptions("state-player", actorOptions, state.turn_player);
  byId("state-player").disabled = state.phase === "claim";
  byId("state-turn").value = state.turn;
  byId("state-turn").max = state.max_turns;
  byId("state-turn").disabled = state.turn === 0;
  byId("state-remaining-field").hidden = !["reinforce", "trade"].includes(state.phase);
  byId("state-remaining").disabled = byId("state-remaining-field").hidden;
  byId("state-remaining").min = state.phase === "trade" ? 0 : 1;
  byId("state-remaining").value = state.remaining;
  byId("state-trades").value = state.trade_count;
  byId("state-limit").value = state.max_turns;
  byId("state-limit").min = Math.max(1, state.turn);
  byId("state-captured").checked = state.captured;
  const notes = {
    claim: "Leave unclaimed territories empty and assign claimed territories in seat order.",
    trade: "Set the turn player's card counts under Cards and turn options.",
    defend: "The owner of the target territory rolls the defending dice.",
    occupy: "The captured territory stays empty until troops move in.",
  };
  const note = byId("state-phase-note");
  note.textContent = notes[state.phase] || "";
  note.hidden = !note.textContent;
  renderEditorReserves();
  renderEditorBattle();
  renderEditorHands();
  const last = editorFrames.at(-1);
  const battle = state.pending_source >= 0 && state.pending_target >= 0
    ? { source: state.pending_source, target: state.pending_target } : null;
  setMap("state-map", state, last?.event || battle, editorTerritory);
  positionEditorPopup();
  updateLegend("state-legend", state);
  byId("state-position").textContent = positionLabel(state);
  byId("state-phase").textContent = PHASE_LABELS[state.phase];
  byId("state-properties").disabled = editorBusy;
  byId("load-example").disabled = editorBusy;
  byId("state-run").disabled = state.done;
  byId("state-actions").hidden = editorFrames.length <= 1;
  renderMoves("state-moves", editorFrames);
}

function clearEditorResult() {
  editorFrames = [];
  byId("state-actions").hidden = true;
  status("state-status", "");
}

function editEditorControl(id, update) {
  byId(id).addEventListener("change", (event) => {
    if (!editorState || editorBusy) return;
    update(event.target);
    clearEditorResult();
    renderEditor();
  });
}

async function editorRequest(url, payload) {
  if (editorBusy) return;
  closeEditorPopup();
  editorBusy = true;
  renderEditor();
  status("state-status", "Working…");
  try {
    const result = await request(url, payload);
    editorState = result.state;
    editorVacated = undefined;
    editorFrames = result.frames || [];
    const message = result.frames
      ? resultLabel(result) + " · " + amount(result.actions) + (result.actions === 1 ? " action" : " actions")
      : "Example position loaded.";
    status("state-status", message);
  } catch (error) {
    status("state-status", error.message, true);
  } finally {
    editorBusy = false;
    renderEditor();
  }
}

function setupEditor() {
  byId("state-map").addEventListener("click", (event) => {
    const territory = territoryAt("state-map", event);
    if (territory) openEditorPopup(territory.id, true);
    else closeEditorPopup();
  });
  const popup = byId("state-tile-popup");
  const picker = byId("state-territory-picker");
  byId("state-territory").addEventListener("change", (event) => openEditorPopup(Number(event.target.value)));
  byId("state-edit-territory").addEventListener("click", () => openEditorPopup(editorTerritory, true));
  byId("state-close-tile-popup").addEventListener("click", () => closeEditorPopup(true));
  byId("state-troops-minus").addEventListener("click", () => adjustEditorTroops(-1));
  byId("state-troops-plus").addEventListener("click", () => adjustEditorTroops(1));
  byId("state-troop-stepper").addEventListener("wheel", (event) => {
    if (event.ctrlKey || event.deltaY === 0 || byId("state-troops").disabled) return;
    event.preventDefault();
    adjustEditorTroops(-Math.sign(event.deltaY));
  }, { passive: false });
  byId("state-troops").addEventListener("keydown", (event) => {
    if (event.key === "Enter") event.currentTarget.blur();
  });
  document.addEventListener("click", (event) => {
    if (event.target !== byId("state-map") && !popup.contains(event.target) && !picker.contains(event.target)) closeEditorPopup();
  });
  document.addEventListener("keydown", (event) => {
    if (event.key !== "Escape" || popup.hidden) return;
    event.preventDefault();
    closeEditorPopup(true);
  });
  window.addEventListener("hashchange", () => closeEditorPopup());
  const resize = new ResizeObserver(positionEditorPopup);
  resize.observe(byId("state-map-wrap"));
  editEditorControl("state-owner", (input) => {
    const owner = Number(input.value);
    editorState.owners[editorTerritory] = owner;
    editorState.troops[editorTerritory] = owner < 0 ? 0 : Math.max(1, editorState.troops[editorTerritory]);
    if (editorState.phase === "claim") refreshEditorClaim();
    refreshEditorBattle();
  });
  editEditorControl("state-troops", (input) => {
    editorState.troops[editorTerritory] = editorNumber(input.valueAsNumber, Number(input.min), 9999);
    refreshEditorBattle();
  });
  editEditorControl("state-edit-phase", (input) => changeEditorPhase(input.value));
  editEditorControl("state-player", (input) => {
    editorState.player = editorState.turn_player = Number(input.value);
    if (editorState.phase === "setup") refreshEditorReserves();
    refreshEditorBattle();
  });
  editEditorControl("state-turn", (input) => { editorState.turn = editorNumber(input.valueAsNumber, 1, editorState.max_turns); });
  editEditorControl("state-remaining", (input) => { editorState.remaining = editorNumber(input.valueAsNumber, Number(input.min), 9999); });
  editEditorControl("state-trades", (input) => { editorState.trade_count = editorNumber(input.valueAsNumber, 0, 9999); });
  editEditorControl("state-limit", (input) => { editorState.max_turns = editorNumber(input.valueAsNumber, Math.max(1, editorState.turn), 9999); });
  editEditorControl("state-captured", (input) => { editorState.captured = input.checked; });
  editEditorControl("state-source", (input) => refreshEditorBattle(Number(input.value), -1));
  editEditorControl("state-target", (input) => refreshEditorBattle(editorState.pending_source, Number(input.value)));
  editEditorControl("state-dice", (input) => {
    editorState.pending_dice = Number(input.value);
    refreshEditorBattle();
  });
  byId("load-example").addEventListener("click", () => {
    editorRequest("/api/state/example", { players: Number(byId("state-example-players").value) });
  });
  byId("state-form").addEventListener("submit", (event) => {
    event.preventDefault();
    if (!editorState || editorState.done) return;
    const active = document.activeElement;
    if (active?.matches('input[type="number"]')) active.blur();
    editorRequest("/api/state/step", {
      state: editorState,
      agent: byId("state-agent").value,
      until: byId("state-until").value,
    });
  });
}
