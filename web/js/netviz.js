const BID_NAMES = ["one 1", "one 2", "one 3", "one 4", "one 5", "one 6", "two 1s", "two 2s", "two 3s", "two 4s", "two 5s", "two 6s"];
const MOVE_NAMES = [...BID_NAMES, "Liar!"];
const $ = (id) => document.getElementById(id);
let net = null;
let die = 2;
let made = new Set([3]);

function legal(mask) {
  const last = mask ? 31 - Math.clz32(mask) : -1;
  const out = [];
  for (let b = last + 1; b < 12; b++) out.push(b);
  if (mask) out.push(12);
  return out;
}

function forward(x, mask) {
  const h = net.W1.map((row, i) => Math.max(0, row.reduce((s, w, j) => s + w * x[j], net.b1[i])));
  const z = net.W2.map((row, k) => row.reduce((s, w, i) => s + w * h[i], net.b2[k]));
  const ok = legal(mask);
  const m = Math.max(...ok.map((k) => z[k]));
  const e = z.map((v, k) => (ok.includes(k) ? Math.exp(v - m) : 0));
  const sum = e.reduce((a, b) => a + b, 0);
  return { h, p: e.map((v) => v / sum), ok };
}

function draw() {
  if (!net) return;
  const mask = [...made].reduce((m, b) => m | (1 << b), 0);
  const x = [...Array(6)].map((_, i) => (i === die - 1 ? 1 : 0)).concat(BID_NAMES.map((_, b) => (made.has(b) ? 1 : 0)));
  const { h, p, ok } = forward(x, mask);

  $("nnInputs").innerHTML = x.map((v, i) => {
    const label = i < 6 ? `I hold a ${i + 1}` : `"${BID_NAMES[i - 6]}" was said`;
    return `<span class="nn-in${v ? " on" : ""}" title="${label}">${i < 6 ? i + 1 : BID_NAMES[i - 6]}</span>`;
  }).join("");

  const top = Math.max(1e-9, ...h);
  $("nnHidden").innerHTML = h.map((v, i) => `<span class="nn-h" title="hidden unit ${i + 1}: ${v.toFixed(2)}" style="opacity:${(0.08 + 0.92 * v / top).toFixed(2)}"></span>`).join("");
  const firing = h.filter((v) => v > 0).length;
  $("nnFiring").textContent = `${firing} of ${h.length} hidden units are active`;

  $("nnOut").innerHTML = ok.map((k) => ({ k, v: p[k] })).sort((a, b) => b.v - a.v).filter((o, i) => i === 0 || o.v >= 0.01).slice(0, 6).map(({ k, v }) =>
    `<li><span>${MOVE_NAMES[k]}</span><span class="bar" style="width:${(v * 100).toFixed(1)}%"></span><span class="num">${Math.round(v * 100)}%</span></li>`).join("");
}

function controls() {
  $("nnDie").innerHTML = [1, 2, 3, 4, 5, 6].map((d) => `<button data-d="${d}" class="${d === die ? "picked" : ""}">${d}</button>`).join("");
  $("nnBids").innerHTML = BID_NAMES.map((n, b) => `<button data-b="${b}" class="${made.has(b) ? "picked" : ""}">${n}</button>`).join("");
  $("nnDie").querySelectorAll("button").forEach((btn) => btn.onclick = () => { die = +btn.dataset.d; controls(); draw(); });
  $("nnBids").querySelectorAll("button").forEach((btn) => btn.onclick = () => {
    const b = +btn.dataset.b;
    made.has(b) ? made.delete(b) : made.add(b);
    controls(); draw();
  });
}

fetch("../exports/nn_self_network.json").then((r) => r.json()).then((w) => { net = w; controls(); draw(); })
  .catch(() => { $("nnFiring").textContent = "Could not load the network. Open the site through a web server, not as a file."; });
