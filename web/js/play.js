// Play page: you against one agent. Seats swap every hand.

import { LEGAL, LIAR, actionName, face, liarPayoff, qty, rollDie, toMove } from "./game.js";
import { fillSelect, loadAgent } from "./agents.js";
import { dieSVG, logLine, renderClaims, renderProbs, rollAnimation, setDieBox } from "./table.js";
import { HINTS } from "./hints.js";

const $ = (id) => document.getElementById(id);
const st = { agent: null, you: 1, dice: [1, 1], mask: 0, over: true, score: [0, 0], busy: false };

function names() {
  const n = ["", ""];
  n[st.you] = "You";
  n[1 - st.you] = st.agent ? st.agent.label : "Agent";
  return n;
}

function buildGrid() {
  const g = $("bidgrid");
  for (const q of [1, 2]) {
    const lab = document.createElement("span");
    lab.className = "rowlabel";
    lab.textContent = q === 1 ? "one" : "two";
    g.append(lab);
    for (let f = 1; f <= 6; f++) {
      const b = (q - 1) * 6 + f - 1;
      const btn = document.createElement("button");
      btn.dataset.bid = b;
      btn.title = `Claim ${actionName(b)}`;
      btn.innerHTML = dieSVG(f);
      btn.addEventListener("click", () => humanAct(b));
      g.append(btn);
    }
  }
}

function refreshControls() {
  const mine = !st.over && !st.busy && toMove(st.mask) === st.you;
  const legal = new Set(LEGAL[st.mask]);
  for (const btn of $("bidgrid").querySelectorAll("button")) btn.disabled = !(mine && legal.has(+btn.dataset.bid));
  $("liarBtn").disabled = !(mine && legal.has(LIAR));
  $("nextBtn").disabled = !st.over || st.busy;
}

function refreshScore() {
  $("score").textContent = `You ${st.score[0]} – ${st.score[1]} ${st.agent ? st.agent.label : ""}`;
}

async function newHand() {
  st.over = false;
  st.busy = true;
  st.mask = 0;
  st.you = 1 - st.you;
  st.dice = [rollDie(), rollDie()];
  const n = names();
  $("oppName").textContent = n[1 - st.you];
  $("mySeat").textContent = st.you === 0 ? "open this hand" : "reply this hand";
  $("oppSeat").textContent = st.you === 1 ? "opens this hand" : "replies this hand";
  $("result").textContent = "";
  $("log").innerHTML = "";
  $("probs").innerHTML = "";
  $("note").textContent = "";
  renderClaims($("claims"), 0, n, null, false);
  refreshControls();
  setDieBox($("oppDie"), st.dice[1 - st.you], "closed");
  await rollAnimation($("myDie"), st.dice[st.you], "open");
  st.busy = false;
  logLine($("log"), `You rolled a ${st.dice[st.you]}.`);
  refreshControls();
  if (toMove(0) !== st.you) agentMove();
}

function apply(player, a) {
  const n = names();
  logLine($("log"), `${n[player]}: ${actionName(a)}`);
  if (a === LIAR) return reveal();
  st.mask |= 1 << a;
  renderClaims($("claims"), st.mask, n, null, false);
  refreshControls();
  if (toMove(st.mask) !== st.you) agentMove();
}

function humanAct(a) {
  if (st.over || st.busy || toMove(st.mask) !== st.you) return;
  apply(st.you, a);
}

function agentMove() {
  st.busy = true;
  refreshControls();
  const me = 1 - st.you;
  setTimeout(() => {
    const die = st.dice[me];
    const { dist, note } = st.agent.think(die, st.mask);
    const a = st.agent.choose(die, st.mask);
    if ($("showThinking").checked) {
      renderProbs($("probs"), dist, a);
      $("note").textContent = note;
    }
    st.busy = false;
    apply(me, a);
  }, 550);
}

function reveal() {
  st.over = true;
  const [d0, d1] = st.dice;
  const caller = toMove(st.mask);
  const p0 = liarPayoff(st.mask, d0, d1);
  const winner = p0 > 0 ? 0 : 1;
  const n = names();
  const lb = 31 - Math.clz32(st.mask);
  const count = (d0 === face(lb)) + (d1 === face(lb));
  setDieBox($("oppDie"), st.dice[1 - st.you], "open");
  renderClaims($("claims"), st.mask, n, st.dice, true);
  const claimText = `"${actionName(lb)}" needed ${qty(lb)}, there ${count === 1 ? "was" : "were"} ${count}.`;
  $("result").textContent = `${winner === st.you ? "You win" : "You lose"} this hand. ${claimText}`;
  logLine($("log"), `Dice: ${n[0]} ${d0}, ${n[1]} ${d1}. ${n[caller]} called Liar. ${winner === st.you ? "You win." : n[winner] + " wins."}`);
  st.score[winner === st.you ? 0 : 1] += 1;
  refreshScore();
  refreshControls();
}

async function chooseAgent(id) {
  $("agentHint").textContent = "Loading…";
  st.agent = await loadAgent(id);
  $("agentHint").textContent = HINTS[id] || "";
  st.score = [0, 0];
  st.you = 1;   // newHand flips this, so you open the first hand
  refreshScore();
  newHand();
}

buildGrid();
fillSelect($("agentSelect"), "pg_self");
$("agentSelect").addEventListener("change", (e) => chooseAgent(e.target.value));
$("liarBtn").addEventListener("click", () => humanAct(LIAR));
$("nextBtn").addEventListener("click", newHand);
$("showThinking").addEventListener("change", (e) => {
  if (!e.target.checked) { $("probs").innerHTML = ""; $("note").textContent = ""; }
});
chooseAgent("pg_self").catch((err) => { $("agentHint").textContent = err.message; });
