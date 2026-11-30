// Drawing helpers shared by the Play and Watch pages: dice, cups, the claim list,
// probability bars and the hand log.

import { LIAR, actionName, bidsInOrder, isBluff, toMove } from "./game.js";

const PIPS = {
  1: [[50, 50]],
  2: [[28, 28], [72, 72]],
  3: [[26, 26], [50, 50], [74, 74]],
  4: [[28, 28], [72, 28], [28, 72], [72, 72]],
  5: [[27, 27], [73, 27], [50, 50], [27, 73], [73, 73]],
  6: [[29, 25], [71, 25], [29, 50], [71, 50], [29, 75], [71, 75]],
};

export function dieSVG(n, cls = "die") {
  const pips = (PIPS[n] || []).map(([x, y]) => `<circle cx="${x}" cy="${y}" r="9"/>`).join("");
  return `<svg class="${cls}" viewBox="0 0 100 100"><rect x="5" y="5" width="90" height="90" rx="14"/>${pips}</svg>`;
}

const CUP = `<svg class="cup" viewBox="0 0 86 96">
  <path d="M10 94 L18 8 Q43 0 68 8 L76 94 Z" fill="#8c5a2f" stroke="#000" stroke-width="2"/>
  <path d="M22 20 L18 84" stroke="#f2ead8" stroke-opacity="0.35" stroke-width="3"/>
  <path d="M7 94 L79 94" stroke="#000" stroke-width="4"/>
</svg>`;

// A die with a cup over it. state: "closed" (cup down), "open" (cup lifted).
export function setDieBox(el, value, state) {
  if (!el.querySelector(".cup")) el.innerHTML = dieSVG(value || 1) + CUP;
  el.querySelector(".die").outerHTML = dieSVG(value || 1);
  el.classList.toggle("open", state === "open");
  el.classList.toggle("hidden-die", !value);
}

// Show random faces for a moment, then settle on the real value.
export function rollAnimation(el, value, state) {
  return new Promise((resolve) => {
    let ticks = 0;
    const t = setInterval(() => {
      setDieBox(el, 1 + Math.floor(Math.random() * 6), state);
      el.querySelector(".die").classList.add("rolling");
      if (++ticks >= 8) {
        clearInterval(t);
        setDieBox(el, value, state);
        resolve();
      }
    }, 70);
  });
}

// The claims made so far. If dice are given, tag each claim as bluff or honest.
export function renderClaims(el, mask, names, dice, called) {
  const bids = bidsInOrder(mask);
  const last = bids[bids.length - 1];
  const cur = bids.length
    ? `${actionName(last)} <small>claimed by ${names[(bids.length - 1) % 2]}</small>`
    : `<small>No claim yet. ${names[0] === "You" ? "You open." : names[0] + " opens."}</small>`;
  const items = bids.map((b, i) => {
    const p = i % 2;
    let tag = "";
    if (dice) tag = isBluff(b, dice[p]) ? `<span class="tag bluff">bluff</span>` : `<span class="tag honest">honest</span>`;
    return `<li>${names[p]}: ${actionName(b)}${tag}</li>`;
  });
  if (called) items.push(`<li>${names[toMove(mask)]}: Liar!</li>`);
  el.innerHTML = `<div class="current">${cur}</div><ol>${items.join("")}</ol>`;
}

// Probability bars for an agent's options; `chosen` is highlighted.
export function renderProbs(el, dist, chosen) {
  const rows = dist
    .map((p, a) => [a, p])
    .filter(([a, p]) => p >= 0.005 || a === chosen)
    .sort((x, y) => y[1] - x[1])
    .slice(0, 8);
  el.innerHTML = rows
    .map(([a, p]) => `<li class="${a === chosen ? "chosen" : ""}">${actionName(a)}<div class="bar" style="width:${Math.max(1, p * 100)}%"></div><span>${p.toFixed(2)}</span></li>`)
    .join("");
}

export function logLine(el, html) {
  const li = document.createElement("li");
  li.innerHTML = html;
  el.append(li);
  el.scrollTop = el.scrollHeight;
}

export { LIAR };
