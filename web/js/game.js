// Rules of one-die-each Liar's Dice, ported from liarsdice/game.py and bots.py.
// Bid b (0..11) = quantity floor(b/6)+1 of face b%6+1. Action 12 = "Liar!".
// The bid history is a 12-bit mask; bids only go up, so the mask also gives the order.

export const FACES = 6;
export const NUM_BIDS = 12;
export const LIAR = 12;

export const qty = (b) => Math.floor(b / FACES) + 1;
export const face = (b) => (b % FACES) + 1;

export function actionName(a) {
  if (a === LIAR) return "Liar!";
  return qty(a) === 1 ? `one ${face(a)}` : `two ${face(a)}s`;
}

export const lastBid = (mask) => (mask ? 31 - Math.clz32(mask) : -1);

export function bidsInOrder(mask) {
  const out = [];
  for (let b = 0; b < NUM_BIDS; b++) if (mask & (1 << b)) out.push(b);
  return out;
}

export const toMove = (mask) => bidsInOrder(mask).length % 2;

export function legalActions(mask) {
  const acts = [];
  for (let b = lastBid(mask) + 1; b < NUM_BIDS; b++) acts.push(b);
  if (mask !== 0) acts.push(LIAR);
  return acts;
}
export const LEGAL = Array.from({ length: 1 << NUM_BIDS }, (_, m) => legalActions(m));

export function claimTrue(b, d0, d1) {
  const f = face(b);
  return (d0 === f) + (d1 === f) >= qty(b);
}

// Payoff to player 0 when the player to move at `mask` calls Liar.
export function liarPayoff(mask, d0, d1) {
  const callerWins = !claimTrue(lastBid(mask), d0, d1);
  return (toMove(mask) === 0) === callerWins ? 1 : -1;
}

// Chance bid b is true, seen by someone holding `die` (other die unknown).
export function pTrueOwn(b, die) {
  const need = qty(b) - (die === face(b) ? 1 : 0);
  if (need <= 0) return 1;
  return need === 1 ? 1 / FACES : 0;
}

export const isBluff = (b, die) => b !== LIAR && pTrueOwn(b, die) < 1;

// The scripted opponents: bluff rate and call rate (same as bots.scripted_dist).
export function scriptedDist(die, mask, bluff, call) {
  const out = new Array(13).fill(0);
  const L = lastBid(mask);
  let pContinue = 1;
  if (L >= 0) {
    const pt = pTrueOwn(L, die);
    if (pt === 0) { out[LIAR] = 1; return out; }
    if (pt < 1) { out[LIAR] = call; pContinue = 1 - call; }
  }
  const bids = [];
  for (let b = L + 1; b < NUM_BIDS; b++) bids.push(b);
  if (!bids.length) { out[LIAR] = 1; return out; }
  const honest = bids.filter((b) => pTrueOwn(b, die) === 1);
  const bluffs = bids.filter((b) => pTrueOwn(b, die) < 1).slice(0, 3);
  if (honest.length && bluffs.length) {
    for (const b of honest) out[b] += (pContinue * (1 - bluff)) / honest.length;
    for (const b of bluffs) out[b] += (pContinue * bluff) / bluffs.length;
  } else if (honest.length || bluffs.length) {
    const pool = honest.length ? honest : bluffs;
    for (const b of pool) out[b] += pContinue / pool.length;
  } else {
    out[LIAR] += pContinue;
  }
  return out;
}

// Small seeded random generator (mulberry32) so MCTS runs are repeatable.
export function seededRandom(seed) {
  let a = seed >>> 0;
  return function () {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export const rollDie = () => 1 + Math.floor(Math.random() * FACES);
