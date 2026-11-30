// Every opponent the site can use, behind one interface:
//   agent.think(die, mask) -> { dist: probability per action (length 13), note: extra text or "" }
//   agent.choose(die, mask) -> the action it plays
// Trained agents come from exports/<id>.json (written by scripts/train.py).

import { FACES, LEGAL, LIAR, scriptedDist } from "./game.js";
import { MCTS } from "./mcts.js";

export const AGENTS = [
  { id: "pg_self", label: "REINFORCE, self-play", kind: "table" },
  { id: "q_self", label: "Q-learning, self-play", kind: "table" },
  { id: "q_mixed", label: "Q-learning, trained vs all three bots", kind: "table" },
  { id: "q_bluffer", label: "Q-learning, trained vs the bluffer", kind: "table" },
  { id: "pg_bluffer", label: "REINFORCE, trained vs the bluffer", kind: "table" },
  { id: "mcts_model", label: "MCTS, reads the bids", kind: "mcts", belief: "model" },
  { id: "mcts_uniform", label: "MCTS, uniform guesses", kind: "mcts", belief: "uniform" },
  { id: "bot_bluffer", label: "Bot: bluffer", kind: "bot", bluff: 0.6, call: 0.3 },
  { id: "bot_honest", label: "Bot: honest", kind: "bot", bluff: 0.05, call: 0.8 },
  { id: "bot_caller", label: "Bot: caller", kind: "bot", bluff: 0.2, call: 0.95 },
  { id: "random", label: "Random", kind: "random" },
];

const tables = new Map();   // id -> promise of the JSON policy

function sample(dist) {
  let r = Math.random();
  let last = -1;
  for (let a = 0; a < dist.length; a++) {
    if (dist[a] <= 0) continue;
    last = a;
    r -= dist[a];
    if (r < 0) return a;
  }
  return last;
}

export function fillSelect(select, chosen) {
  for (const a of AGENTS) {
    const o = document.createElement("option");
    o.value = a.id;
    o.textContent = a.label;
    if (a.id === chosen) o.selected = true;
    select.append(o);
  }
}

export async function loadAgent(id) {
  const spec = AGENTS.find((a) => a.id === id);
  if (!spec) throw new Error(`unknown agent ${id}`);
  const base = { id, label: spec.label, kind: spec.kind };

  if (spec.kind === "table") {
    if (!tables.has(id)) {
      tables.set(id, fetch(`../exports/${id}.json`).then((r) => {
        if (!r.ok) throw new Error(`could not load exports/${id}.json`);
        return r.json();
      }));
    }
    const data = await tables.get(id);
    const think = (die, mask) => {
      const dist = new Array(13).fill(0);
      for (const [a, p] of data.policy[die - 1][mask]) dist[a] = p;
      return { dist, note: "" };
    };
    return { ...base, think, choose: (d, m) => sample(think(d, m).dist) };
  }

  if (spec.kind === "mcts") {
    const m = new MCTS({ belief: spec.belief, seed: Math.floor(Math.random() * 1e9) });
    const think = (die, mask) => {
      const { dist, weights } = m.think(die, mask);
      const note = spec.belief === "model" && mask
        ? "Its guess of the other die: " + weights.map((w, i) => `${i + 1}: ${Math.round(w * 100)}%`).join(", ")
        : `${m.dets} guesses x ${m.iters} iterations; bars are shares of visits`;
      return { dist, note };
    };
    const choose = (die, mask) => {
      const { dist } = m.think(die, mask);
      return dist.indexOf(Math.max(...dist));
    };
    return { ...base, think, choose };
  }

  if (spec.kind === "bot") {
    const think = (die, mask) => ({ dist: scriptedDist(die, mask, spec.bluff, spec.call), note: `bluffs ${spec.bluff * 100}% of the time, calls ${spec.call * 100}% of uncertain claims` });
    return { ...base, think, choose: (d, m) => sample(think(d, m).dist) };
  }

  const think = (die, mask) => {
    const dist = new Array(13).fill(0);
    for (const a of LEGAL[mask]) dist[a] = 1 / LEGAL[mask].length;
    return { dist, note: "" };
  };
  return { ...base, think, choose: (d, m) => sample(think(d, m).dist) };
}

export { FACES, LIAR };
