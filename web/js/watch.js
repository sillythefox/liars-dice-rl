// Watch page: two agents play each other one move at a time.

import { LIAR, actionName, isBluff, liarPayoff, rollDie, toMove } from "./game.js";
import { fillSelect, loadAgent } from "./agents.js";
import { logLine, renderClaims, renderProbs, rollAnimation, setDieBox } from "./table.js";

const $ = (id) => document.getElementById(id);
const st = { A: null, B: null, hand: 0, seats: null, dice: [1, 1], mask: 0, over: true, score: { A: 0, B: 0 }, busy: false };

const names = () => st.seats.map((s) => `${st[s].label} (${s})`);
const cupState = () => (st.over || $("peek").checked ? "open" : "closed");

function refresh() {
  $("stepBtn").disabled = st.over || st.busy;
  $("finishBtn").disabled = st.over || st.busy;
  $("dealBtn").disabled = !st.over || st.busy;
  $("manyBtn").disabled = !st.over || st.busy;
  $("score").textContent = `A ${st.score.A} – ${st.score.B} B   (${st.hand} hands)`;
}

function drawDice() {
  setDieBox($("die0"), st.dice[0], cupState());
  setDieBox($("die1"), st.dice[1], cupState());
}

async function deal() {
  st.busy = true;
  st.seats = st.hand % 2 === 0 ? ["A", "B"] : ["B", "A"];
  st.dice = [rollDie(), rollDie()];
  st.mask = 0;
  st.over = false;
  const n = names();
  $("name0").textContent = n[0];
  $("name1").textContent = n[1];
  $("result").textContent = "";
  $("log").innerHTML = "";
  $("probs").innerHTML = "";
  $("note").textContent = "";
  $("thinkTitle").textContent = "Thinking";
  renderClaims($("claims"), 0, n, null, false);
  refresh();
  await Promise.all([rollAnimation($("die0"), st.dice[0], cupState()), rollAnimation($("die1"), st.dice[1], cupState())]);
  st.busy = false;
  refresh();
}

function step() {
  if (st.over) return;
  const p = toMove(st.mask);
  const agent = st[st.seats[p]];
  const die = st.dice[p];
  const { dist, note } = agent.think(die, st.mask);
  const a = agent.choose(die, st.mask);
  const n = names();
  $("thinkTitle").textContent = `${n[p]} holding a ${die}`;
  renderProbs($("probs"), dist, a);
  $("note").textContent = note;
  const tag = a !== LIAR && $("peek").checked ? (isBluff(a, die) ? " (bluff)" : " (honest)") : "";
  logLine($("log"), `${n[p]}: ${actionName(a)}${tag}`);
  if (a === LIAR) return finishHand();
  st.mask |= 1 << a;
  renderClaims($("claims"), st.mask, n, $("peek").checked ? st.dice : null, false);
}

function finishHand() {
  st.over = true;
  const p0 = liarPayoff(st.mask, st.dice[0], st.dice[1]);
  const winner = st.seats[p0 > 0 ? 0 : 1];
  st.score[winner] += 1;
  st.hand += 1;
  const n = names();
  renderClaims($("claims"), st.mask, n, st.dice, true);
  drawDice();
  $("result").textContent = `${st[winner].label} (${winner}) wins. Dice: ${st.dice[0]} and ${st.dice[1]}.`;
  refresh();
}

async function playOut() {
  st.busy = true;
  refresh();
  while (!st.over) {
    step();
    await new Promise((r) => setTimeout(r, 450));
  }
  st.busy = false;
  refresh();
}

function playMany(k) {
  // No animation: just play k hands and add them to the score.
  const before = { ...st.score };
  for (let i = 0; i < k; i++) {
    const seats = st.hand % 2 === 0 ? ["A", "B"] : ["B", "A"];
    const dice = [rollDie(), rollDie()];
    let mask = 0;
    for (;;) {
      const p = toMove(mask);
      const a = st[seats[p]].choose(dice[p], mask);
      if (a === LIAR) {
        st.score[seats[liarPayoff(mask, dice[0], dice[1]) > 0 ? 0 : 1]] += 1;
        break;
      }
      mask |= 1 << a;
    }
    st.hand += 1;
  }
  const a = st.score.A - before.A, b = st.score.B - before.B;
  $("result").textContent = `Last ${k} hands: A won ${a}, B won ${b} (A averages ${((a - b) / k).toFixed(2)} per hand).`;
  refresh();
}

async function setAgents() {
  st.busy = true;
  refresh();
  [st.A, st.B] = await Promise.all([loadAgent($("selA").value), loadAgent($("selB").value)]);
  st.hand = 0;
  st.score = { A: 0, B: 0 };
  st.busy = false;
  await deal();
}

fillSelect($("selA"), "pg_self");
fillSelect($("selB"), "mcts_model");
$("selA").addEventListener("change", setAgents);
$("selB").addEventListener("change", setAgents);
$("dealBtn").addEventListener("click", deal);
$("stepBtn").addEventListener("click", () => { step(); refresh(); });
$("finishBtn").addEventListener("click", playOut);
$("manyBtn").addEventListener("click", () => playMany(100));
$("peek").addEventListener("change", () => {
  drawDice();
  if (st.seats) renderClaims($("claims"), st.mask, names(), st.over || $("peek").checked ? st.dice : null, st.over);
});
setAgents().catch((err) => { $("result").textContent = err.message; });
