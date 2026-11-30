// Determinized MCTS, ported from liarsdice/mcts.py.
// Guess the opponent's die, run UCT on the now fully visible game, repeat and add up visits.
// belief "uniform": every guess equally likely. belief "model": weight each guess by how
// likely the opponent's bids would be if it held that die (a scripted bot as the guessed model).

import { FACES, LEGAL, LIAR, NUM_BIDS, liarPayoff, scriptedDist, seededRandom, toMove } from "./game.js";

export class MCTS {
  constructor({ dets = 8, iters = 200, c = 1.4, seed = 0, belief = "uniform", modelBluff = 0.3, modelCall = 0.5 } = {}) {
    Object.assign(this, { dets, iters, c, belief, modelBluff, modelCall });
    this.rand = seededRandom(seed);
    this.cache = new Map();
  }

  pick(list) { return list[Math.floor(this.rand() * list.length)]; }

  rollout(mask, d0, d1) {
    for (;;) {
      const a = this.pick(LEGAL[mask]);
      if (a === LIAR) return liarPayoff(mask, d0, d1);
      mask |= 1 << a;
    }
  }

  uct(root, d0, d1) {
    const N = new Map(), Na = new Map(), Wa = new Map();   // keys: mask, mask*16+action
    for (let i = 0; i < this.iters; i++) {
      let mask = root, value;
      const path = [];
      for (;;) {
        const acts = LEGAL[mask];
        const untried = acts.filter((a) => !Na.has(mask * 16 + a));
        if (untried.length) {
          const a = this.pick(untried);
          path.push([mask, a]);
          value = a === LIAR ? liarPayoff(mask, d0, d1) : this.rollout(mask | (1 << a), d0, d1);
          break;
        }
        const logn = Math.log(N.get(mask));
        let best = -Infinity, bestA = -1;
        for (const a of acts) {
          const k = mask * 16 + a, na = Na.get(k);
          const s = Wa.get(k) / na + this.c * Math.sqrt(logn / na);
          if (s > best) { best = s; bestA = a; }
        }
        path.push([mask, bestA]);
        if (bestA === LIAR) { value = liarPayoff(mask, d0, d1); break; }
        mask |= 1 << bestA;
      }
      for (const [m, a] of path) {
        const sign = toMove(m) === 0 ? 1 : -1, k = m * 16 + a;
        N.set(m, (N.get(m) || 0) + 1);
        Na.set(k, (Na.get(k) || 0) + 1);
        Wa.set(k, (Wa.get(k) || 0) + sign * value);
      }
    }
    const visits = new Array(13).fill(0);
    for (const a of LEGAL[root]) visits[a] = Na.get(root * 16 + a) || 0;
    return visits;
  }

  guessWeights(mask) {
    const w = new Array(FACES).fill(1);
    if (this.belief === "uniform") return w;
    const opp = 1 - toMove(mask);
    let before = 0, k = 0;
    for (let b = 0; b < NUM_BIDS; b++) {
      if (!(mask & (1 << b))) continue;
      if (k % 2 === opp) for (let g = 1; g <= FACES; g++) w[g - 1] *= scriptedDist(g, before, this.modelBluff, this.modelCall)[b];
      before |= 1 << b;
      k++;
    }
    return w.reduce((s, x) => s + x, 0) > 0 ? w : new Array(FACES).fill(1);
  }

  sampleGuess(w) {
    let r = this.rand() * w.reduce((s, x) => s + x, 0);
    for (let g = 0; g < FACES; g++) { r -= w[g]; if (r < 0) return g + 1; }
    return FACES;
  }

  // Returns { dist, weights }: share of root visits per action, and the guess weights used.
  think(die, mask) {
    const key = die * 4096 + mask;
    if (this.cache.has(key)) return this.cache.get(key);
    const me = toMove(mask), weights = this.guessWeights(mask);
    const total = new Array(13).fill(0);
    for (let i = 0; i < this.dets; i++) {
      const g = this.sampleGuess(weights);
      const v = me === 0 ? this.uct(mask, die, g) : this.uct(mask, g, die);
      v.forEach((x, a) => (total[a] += x));
    }
    const sum = total.reduce((s, x) => s + x, 0);
    const wsum = weights.reduce((s, x) => s + x, 0);
    const out = { dist: total.map((x) => x / sum), weights: weights.map((x) => x / wsum) };
    this.cache.set(key, out);
    return out;
  }
}
