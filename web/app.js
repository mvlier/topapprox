/* topapprox interactive demo: controls, plots and linked views.
 *
 * All computation happens in worker.js, which runs the topapprox package in
 * Pyodide; this file only draws. Each tab keeps its own Python session.
 */
"use strict";

/* ================================================================ utilities */

const $ = (selector, root = document) => root.querySelector(selector);

function el(tag, attrs = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs)) {
    if (value === undefined || value === null || value === false) continue;
    if (key === "class") node.className = value;
    else if (key === "text") node.textContent = value;
    else if (key === "html") node.innerHTML = value;
    else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else node.setAttribute(key, value === true ? "" : value);
  }
  for (const child of children.flat()) if (child != null) node.append(child);
  return node;
}

const clamp = (x, lo, hi) => Math.min(hi, Math.max(lo, x));

function fmt(x, digits = 3) {
  if (x === Infinity) return "∞";
  if (x === -Infinity) return "−∞";
  if (!Number.isFinite(x)) return "—";
  if (x === 0) return "0";
  const a = Math.abs(x);
  if (a >= 1e4 || a < 1e-3) return x.toExponential(2);
  return String(Number(x.toPrecision(digits)));
}

const code3 = (x) => String(Number(Number(x).toPrecision(3)));

let toastTimer = null;
function toast(text) {
  const box = $("#toast");
  box.textContent = text;
  box.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { box.hidden = true; }, 7000);
}

const status = {
  base: null,
  busy: 0,
  set(state, text) {
    $("#status").dataset.state = state;
    $("#status-text").textContent = text;
  },
  change(delta) {
    this.busy += delta;
    if (!this.base) return;
    if (this.busy > 0) this.set("busy", "Computing…");
    else this.set("ready", this.base);
  },
};

/* Run `task` with the latest arguments only: calls made while it runs are
 * collapsed into one, so dragging a slider never queues stale work. */
function latest(task) {
  let running = false;
  let queued = null;
  async function pump() {
    running = true;
    while (queued) {
      const args = queued;
      queued = null;
      status.change(1);
      try {
        await task(...args);
      } catch (error) {
        console.error(error);
        toast(error.message || String(error));
      } finally {
        status.change(-1);
      }
    }
    running = false;
  }
  return (...args) => {
    queued = args;
    if (!running) pump();
  };
}

/* ================================================================ Python */

const py = (() => {
  const worker = new Worker("worker.js", { type: "module" });
  const pending = new Map();
  let next = 1;
  worker.onmessage = ({ data }) => {
    if (data.type === "status") {
      status.set("loading", data.text);
    } else if (data.type === "ready") {
      const v = data.version;
      status.base = `topapprox ${v.topapprox} · NumPy ${v.numpy} · running in your browser`;
      if (!status.busy) status.set("ready", status.base);
      $("#about-version").textContent =
        `This page runs topapprox ${v.topapprox} with NumPy ${v.numpy}, using the ${v.backend} backend.`;
    } else if (data.type === "failed") {
      status.set("error", "Python failed to start");
      toast(data.text);
    } else {
      const job = pending.get(data.id);
      pending.delete(data.id);
      if (data.error) job.reject(new Error(data.error));
      else job.resolve(data.result);
    }
  };
  worker.onerror = (event) => {
    status.set("error", "Python failed to start");
    toast(event.message || "The Python worker could not start.");
  };
  return {
    call(session, name, ...args) {
      return new Promise((resolve, reject) => {
        const id = next++;
        pending.set(id, { resolve, reject });
        worker.postMessage({ id, session, name, args });
      });
    },
  };
})();

/* ================================================================ colour */

const TAB10 = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
  "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf"];
const SIDE_COLOUR = { minima: "#2f6fb3", maxima: "#d0661f" };
const BAND_COLOUR = ["#9aa3ad", "#d0661f", "#2f6fb3"];
const INK = "#1d232b";

function rgb(hex) {
  const n = parseInt(hex.slice(1), 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}
const css = ([r, g, b], a = 1) => `rgba(${r | 0},${g | 0},${b | 0},${a})`;

function lut(stops) {
  const colours = stops.map(rgb);
  const table = new Uint8ClampedArray(256 * 3);
  for (let i = 0; i < 256; i++) {
    const t = (i / 255) * (colours.length - 1);
    const k = Math.min(Math.floor(t), colours.length - 2);
    const f = t - k;
    for (let c = 0; c < 3; c++) table[3 * i + c] = colours[k][c] + (colours[k + 1][c] - colours[k][c]) * f;
  }
  return table;
}

const CMAP = {
  viridis: lut(["#440154", "#482878", "#3e4989", "#31688e", "#26828e",
    "#1f9e89", "#35b779", "#6ece58", "#b5de2b", "#fde725"]),
  grey: lut(["#3a3f46", "#f2f3f5"]),
  diverging: lut(["#2166ac", "#67a9cf", "#d1e5f0", "#f7f7f7", "#fddbc7", "#ef8a62", "#b2182b"]),
};

/* ================================================================ canvas */

function fit(canvas, width, height) {
  const dpr = window.devicePixelRatio || 1;
  canvas.style.height = `${height}px`;
  canvas.width = Math.max(1, Math.round(width * dpr));
  canvas.height = Math.max(1, Math.round(height * dpr));
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, width, height);
  return ctx;
}

function ticks(lo, hi, count) {
  const span = hi - lo;
  if (!(span > 0) || !Number.isFinite(span)) return [lo];
  const raw = span / Math.max(1, count);
  const mag = 10 ** Math.floor(Math.log10(raw));
  const err = raw / mag;
  const step = mag * (err >= 7.5 ? 10 : err >= 3.5 ? 5 : err >= 1.5 ? 2 : 1);
  const out = [];
  for (let t = Math.ceil(lo / step) * step; t <= hi + step * 1e-9; t += step) {
    out.push(Math.abs(t) < step * 1e-9 ? 0 : Number(t.toPrecision(12)));
  }
  return out;
}

class Axes {
  constructor(ctx, box, x, y) {
    Object.assign(this, { ctx, box, x, y });
  }
  px(v) { return this.box.left + ((v - this.x[0]) / (this.x[1] - this.x[0])) * this.box.width; }
  py(v) { return this.box.top + (1 - (v - this.y[0]) / (this.y[1] - this.y[0])) * this.box.height; }
  vx(p) { return this.x[0] + ((p - this.box.left) / this.box.width) * (this.x[1] - this.x[0]); }
  vy(p) { return this.y[0] + (1 - (p - this.box.top) / this.box.height) * (this.y[1] - this.y[0]); }

  frame({ xticks = true, yticks = true, xlabel = "", ylabel = "" } = {}) {
    const { ctx, box } = this;
    ctx.save();
    ctx.font = "11px system-ui, -apple-system, sans-serif";
    ctx.fillStyle = "#6b7480";
    ctx.lineWidth = 1;
    if (yticks) {
      ctx.textAlign = "right";
      ctx.textBaseline = "middle";
      for (const t of ticks(this.y[0], this.y[1], Math.max(2, Math.round(box.height / 48)))) {
        const y = Math.round(this.py(t)) + 0.5;
        ctx.strokeStyle = "#eef0f3";
        ctx.beginPath(); ctx.moveTo(box.left, y); ctx.lineTo(box.left + box.width, y); ctx.stroke();
        ctx.fillText(fmt(t), box.left - 5, y);
      }
    }
    if (xticks) {
      ctx.textAlign = "center";
      ctx.textBaseline = "top";
      for (const t of ticks(this.x[0], this.x[1], Math.max(2, Math.round(box.width / 80)))) {
        const x = Math.round(this.px(t)) + 0.5;
        ctx.strokeStyle = "#eef0f3";
        ctx.beginPath(); ctx.moveTo(x, box.top); ctx.lineTo(x, box.top + box.height); ctx.stroke();
        ctx.fillText(fmt(t), x, box.top + box.height + 4);
      }
    }
    ctx.strokeStyle = "#c9ced5";
    ctx.strokeRect(box.left + 0.5, box.top + 0.5, box.width - 1, box.height - 1);
    if (xlabel) {
      ctx.textAlign = "center";
      ctx.textBaseline = "bottom";
      ctx.fillText(xlabel, box.left + box.width / 2, ctx.canvas.height / (window.devicePixelRatio || 1) - 1);
    }
    if (ylabel) {
      ctx.translate(11, box.top + box.height / 2);
      ctx.rotate(-Math.PI / 2);
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(ylabel, 0, 0);
    }
    ctx.restore();
  }

  clip() {
    const { ctx, box } = this;
    ctx.save();
    ctx.beginPath();
    ctx.rect(box.left, box.top, box.width, box.height);
    ctx.clip();
  }
}

function polyline(ax, ys, colour, width) {
  const { ctx } = ax;
  ctx.beginPath();
  for (let i = 0; i < ys.length; i++) {
    const x = ax.px(i), y = ax.py(ys[i]);
    if (i) ctx.lineTo(x, y); else ctx.moveTo(x, y);
  }
  ctx.strokeStyle = colour;
  ctx.lineWidth = width;
  ctx.lineJoin = "round";
  ctx.stroke();
}

function fillBetween(ax, a, b, colour) {
  const { ctx } = ax;
  ctx.beginPath();
  for (let i = 0; i < a.length; i++) ctx.lineTo(ax.px(i), ax.py(a[i]));
  for (let i = b.length - 1; i >= 0; i--) ctx.lineTo(ax.px(i), ax.py(b[i]));
  ctx.closePath();
  ctx.fillStyle = colour;
  ctx.fill();
}

function extent(...arrays) {
  let lo = Infinity, hi = -Infinity;
  for (const a of arrays) for (let i = 0; i < a.length; i++) {
    const v = a[i];
    if (v < lo) lo = v;
    if (v > hi) hi = v;
  }
  if (!(hi > lo)) { lo -= 0.5; hi += 0.5; }
  const pad = 0.06 * (hi - lo);
  return [lo - pad, hi + pad];
}

function linePanel(canvas, series, { height = 150, range = null, xlabel = "" } = {}) {
  const width = canvas.clientWidth;
  const ctx = fit(canvas, width, height);
  const n = series[0].y.length;
  const y = range || extent(...series.map((s) => s.y));
  const ax = new Axes(ctx, { left: 44, top: 6, width: width - 52, height: height - (xlabel ? 34 : 24) }, [0, n - 1], y);
  ax.frame({ xlabel });
  ax.clip();
  for (const s of series) {
    if (s.fill) fillBetween(ax, s.y, s.fill, s.fillColour);
  }
  for (const s of series) if (!s.fillOnly) polyline(ax, s.y, s.colour, s.width || 1.4);
  ctx.restore();
  return ax;
}

/* A persistence diagram: `groups` of pairs, drawn as dots, or rings where
 * `hollow[i]` is set; `lines` are offsets of dashed lines death = birth + t. */
function diagramPanel(canvas, groups, { lines = [], range = [0, 1] } = {}) {
  const width = canvas.clientWidth;
  const height = Math.min(width, 340);
  const ctx = fit(canvas, width, height);
  const pad = 0.04 * (range[1] - range[0]);
  const lim = [range[0] - pad, range[1] + pad];
  const size = Math.min(width - 50, height - 40);
  const ax = new Axes(ctx, { left: 44, top: 6, width: size, height: size }, lim, lim);
  ax.frame({ xlabel: "", ylabel: "death" });
  ctx.save();
  ctx.font = "11px system-ui, sans-serif";
  ctx.fillStyle = "#6b7480";
  ctx.textAlign = "center";
  ctx.fillText("birth", ax.box.left + size / 2, ax.box.top + size + 26);
  ctx.restore();
  ax.clip();
  ctx.strokeStyle = "#9aa3ad";
  ctx.lineWidth = 1;
  ctx.beginPath(); ctx.moveTo(ax.px(lim[0]), ax.py(lim[0])); ctx.lineTo(ax.px(lim[1]), ax.py(lim[1])); ctx.stroke();
  for (const { offset, colour, label } of lines) {
    ctx.setLineDash([4, 3]);
    ctx.strokeStyle = colour || "#8a939e";
    ctx.beginPath(); ctx.moveTo(ax.px(lim[0]), ax.py(lim[0] + offset)); ctx.lineTo(ax.px(lim[1]), ax.py(lim[1] + offset)); ctx.stroke();
    ctx.setLineDash([]);
    if (label) {
      ctx.fillStyle = colour || "#8a939e";
      ctx.font = "11px system-ui, sans-serif";
      ctx.fillText(label, ax.px(lim[0]) + 4, ax.py(lim[0] + offset) - 3);
    }
  }
  // Squares first, so a dot on the same pair stays visible inside its square.
  for (const g of [...groups].sort((a, b) => Number(!!b.square) - Number(!!a.square))) {
    const r = (g.radius || (g.birth.length > 3000 ? 1.6 : 2.6)) + (g.square ? 0.9 : 0);
    const solid = new Path2D(), ring = new Path2D();
    for (let i = 0; i < g.birth.length; i++) {
      if (g.select && !g.select(i)) continue;
      const x = ax.px(g.birth[i]), y = ax.py(g.death[i]);
      const path = g.hollow && g.hollow[i] ? ring : solid;
      if (g.square) {
        path.rect(x - r, y - r, 2 * r, 2 * r);
      } else {
        path.moveTo(x + r, y);
        path.arc(x, y, r, 0, 2 * Math.PI);
      }
    }
    ctx.fillStyle = g.colour;
    ctx.fill(solid);
    ctx.strokeStyle = g.colour;
    ctx.lineWidth = 1;
    ctx.globalAlpha = 0.75;
    ctx.stroke(ring);
    ctx.globalAlpha = 1;
  }
  ctx.restore();
  return ax;
}

const scratch = document.createElement("canvas");

function fieldPanel(canvas, data, rows, cols, cmap, lo, hi, maxHeight = 420) {
  let width = canvas.clientWidth;
  let height = Math.round((width * rows) / cols);
  if (height > maxHeight) { height = maxHeight; }
  const ctx = fit(canvas, width, height);
  const drawW = Math.min(width, (height * cols) / rows);
  const left = (width - drawW) / 2;
  const image = new ImageData(cols, rows);
  const table = CMAP[cmap];
  const scale = 255 / (hi - lo || 1);
  for (let i = 0; i < rows * cols; i++) {
    const k = 3 * clamp(Math.round((data[i] - lo) * scale), 0, 255);
    image.data[4 * i] = table[k];
    image.data[4 * i + 1] = table[k + 1];
    image.data[4 * i + 2] = table[k + 2];
    image.data[4 * i + 3] = 255;
  }
  scratch.width = cols;
  scratch.height = rows;
  scratch.getContext("2d").putImageData(image, 0, 0);
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(scratch, left, 0, drawW, height);
  return { ctx, left, top: 0, width: drawW, height, sx: drawW / cols, sy: height / rows, rows, cols };
}

function pixelAt(view, event) {
  const rect = event.currentTarget.getBoundingClientRect();
  const c = Math.floor((event.clientX - rect.left - view.left) / view.sx);
  const r = Math.floor((event.clientY - rect.top - view.top) / view.sy);
  return r >= 0 && r < view.rows && c >= 0 && c < view.cols ? [r, c] : null;
}

/* ================================================================ arrays and sections */

/* Indices of the samples shown for an array of shape `shape`: the whole of a
 * 2-D array, or the section of a 3-D one at `index` along `axis`. */
function section(shape, axis = 0, index = 0) {
  if (shape.length === 2) return { rows: shape[0], cols: shape[1], idx: null };
  const [n0, n1, n2] = shape;
  const dims = [[n1, n2], [n0, n2], [n0, n1]][axis];
  const [rows, cols] = dims;
  const idx = new Int32Array(rows * cols);
  for (let r = 0; r < rows; r++) for (let c = 0; c < cols; c++) {
    idx[r * cols + c] = axis === 0 ? index * n1 * n2 + r * n2 + c
      : axis === 1 ? r * n1 * n2 + index * n2 + c
        : r * n1 * n2 + c * n2 + index;
  }
  return { rows, cols, idx };
}

function gather(values, sec) {
  if (!sec.idx) return values;
  const out = new Float64Array(sec.idx.length);
  for (let i = 0; i < out.length; i++) out[i] = values[sec.idx[i]];
  return out;
}

function unravel(p, shape) {
  const out = new Array(shape.length);
  for (let d = shape.length - 1; d >= 0; d--) { out[d] = p % shape[d]; p = Math.floor(p / shape[d]); }
  return out;
}

/* Position of sample `p` in the section, or null when the section misses it. */
function place(p, shape, axis, index) {
  const at = unravel(p, shape);
  if (shape.length === 2) return at;
  if (at[axis] !== index) return null;
  return at.filter((_, d) => d !== axis);
}

function sectionLabel(axis, index) {
  const parts = [":", ":", ":"];
  parts[axis] = String(index);
  return `[${parts.join(", ")}]`;
}

/* The same section as a NumPy index, as plot_basin_hierarchy takes it. */
function sectionCode(axis, index) {
  return [`np.s_[${index}]`, `np.s_[:, ${index}]`, `np.s_[..., ${index}]`][axis];
}

/* Colour range for a signal: its 0.5 and 99.5 percentiles, so that a few
 * extreme samples do not wash out the rest. */
function robustRange(values) {
  const n = values.length;
  const step = Math.max(1, Math.floor(n / 20000));
  const sample = new Float64Array(Math.ceil(n / step));
  for (let i = 0, k = 0; i < n; i += step, k++) sample[k] = values[i];
  sample.sort();
  const lo = sample[Math.floor(0.005 * (sample.length - 1))];
  const hi = sample[Math.ceil(0.995 * (sample.length - 1))];
  return hi > lo ? [lo, hi] : [0, 1];
}

function maxAbs(a) {
  let m = 0;
  for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i]));
  return m;
}

/* ================================================================ controls */

function buildControls(root, state, items, onChange) {
  const rows = [];
  for (const item of items) {
    const cls = item.type === "heading" ? "control heading" : item.type === "note" ? "control note" : "control";
    const row = el("div", { class: cls });
    const value = el("span", { class: "value" });
    if (item.type === "heading") {
      row.append(el("span", { text: item.label }));
    } else if (item.type === "note") {
      row.innerHTML = item.html;
    } else if (item.label) {
      row.append(el("div", { class: "label" }, el("span", { html: item.label }), value));
    }
    if (item.type === "select") {
      const select = el("select", {}, item.options.map(([v, t]) => el("option", { value: v, text: t })));
      select.addEventListener("change", () => { state[item.key] = select.value; onChange(item.key); refresh(); });
      item.sync = () => { select.value = state[item.key]; };
      row.append(select);
    } else if (item.type === "segment") {
      const buttons = item.options.map(([v, t]) => el("button", {
        type: "button", text: t,
        onclick: () => { state[item.key] = v; onChange(item.key); refresh(); },
      }));
      item.sync = () => buttons.forEach((b, i) => b.setAttribute("aria-pressed", String(item.options[i][0] === state[item.key])));
      row.append(el("div", { class: "segment" }, buttons));
    } else if (item.type === "slider") {
      const limits = () => (item.range ? item.range(state) : [item.min, item.max]);
      const toPos = (v) => {
        const [lo, hi] = limits();
        return item.log ? (Math.log(v) - Math.log(lo)) / (Math.log(hi) - Math.log(lo)) : (v - lo) / (hi - lo || 1);
      };
      const fromPos = (p) => {
        const [lo, hi] = limits();
        const v = item.log ? Math.exp(Math.log(lo) + p * (Math.log(hi) - Math.log(lo))) : lo + p * (hi - lo);
        return item.integer ? Math.round(v) : Number(v.toPrecision(3));
      };
      const input = el("input", { type: "range", min: 0, max: 1000, step: 1, "aria-label": item.key });
      input.addEventListener("input", () => {
        state[item.key] = fromPos(input.value / 1000);
        value.textContent = (item.show_value || fmt)(state[item.key]);
        onChange(item.key);
      });
      item.sync = () => {
        input.value = String(Math.round(clamp(toPos(state[item.key]), 0, 1) * 1000));
        value.textContent = (item.show_value || fmt)(state[item.key]);
      };
      row.append(input);
    } else if (item.type === "buttons") {
      row.append(el("div", { class: "buttons" }, item.buttons.map(([text, action]) =>
        el("button", { type: "button", class: "btn", text, onclick: action }))));
    } else if (item.type === "file") {
      const input = el("input", { type: "file", accept: "image/*", hidden: true });
      input.addEventListener("change", () => { if (input.files[0]) item.open(input.files[0]); input.value = ""; });
      row.append(input, el("button", { type: "button", class: "btn", text: item.text, onclick: () => input.click() }));
    }
    rows.push([row, item]);
    root.append(row);
  }
  function refresh() {
    for (const [row, item] of rows) {
      row.hidden = item.show ? !item.show(state) : false;
      if (item.sync) item.sync();
    }
  }
  refresh();
  return { refresh };
}

/* Shared controls of the filter and band views. */
function filterItems({ maxArea = 500 } = {}) {
  const isFilter = (s) => s.mode === "filter";
  const isBands = (s) => s.mode === "bands";
  return [
    { type: "segment", key: "mode", label: "View", options: [["filter", "Filter"], ["bands", "Bands"]] },
    { type: "segment", key: "side", label: "Remove", options: [["minima", "Minima"], ["maxima", "Maxima"], ["both", "Both"]], show: isFilter },
    {
      type: "select", key: "kind", label: "Basins to remove", show: isFilter,
      options: [["persistence", "persistence < ε"], ["area", "area < A"], ["and", "persistence < ε and area < A"],
        ["or", "persistence < ε or area < A"], ["rank", "all but the k most persistent"]],
    },
    { type: "slider", key: "eps", label: "ε, persistence", min: 0.001, max: 1, log: true, show: (s) => isFilter(s) && ["persistence", "and", "or"].includes(s.kind) },
    { type: "slider", key: "size", label: "A, area in samples", min: 1, max: maxArea, log: true, integer: true, show: (s) => isFilter(s) && ["area", "and", "or"].includes(s.kind) },
    { type: "slider", key: "keep", label: "k, basins kept", min: 0, max: 30, integer: true, show: (s) => isFilter(s) && s.kind === "rank" },
    { type: "segment", key: "rule", label: "Rule", options: [["min", "min"], ["max", "max"]], show: isFilter },
    { type: "segment", key: "bandSide", label: "Side", options: [["minima", "Minima"], ["maxima", "Maxima"]], show: isBands },
    { type: "slider", key: "low", label: "a, low | middle", min: 0.001, max: 1, log: true, show: isBands },
    { type: "slider", key: "high", label: "b, middle | high", min: 0.001, max: 1, log: true, show: isBands },
  ];
}

function orderBands(state, key) {
  if (key === "low" && state.low >= state.high) state.high = Math.min(1, Number((state.low * 1.5).toPrecision(3)));
  if (key === "high" && state.high <= state.low) state.low = Math.max(0.001, Number((state.high / 1.5).toPrecision(3)));
}

/* ================================================================ code snippets */

function criterionCode(s) {
  const eps = code3(s.eps);
  switch (s.kind) {
    case "persistence": return `persistence < ${eps}`;
    case "area": return `area < ${s.size}`;
    case "and": return `(persistence < ${eps}) & (area < ${s.size})`;
    case "or": return `(persistence < ${eps}) | (area < ${s.size})`;
    default: return `persistence.rank() > ${s.keep}`;
  }
}

/* The criteria a snippet uses, imported by name. */
function criteriaImport(...snippets) {
  const used = ["area", "persistence"].filter((name) => snippets.some((c) => new RegExp(`\\b${name}\\b`).test(c)));
  return used.length ? [`from topapprox.criteria import ${used.join(", ")}`] : [];
}

function filterCode(s, name) {
  const c = s.mode === "filter" ? criterionCode(s) : "";
  const lines = ["import topapprox as ta", ...criteriaImport(c), ""];
  if (s.mode === "filter") {
    const rule = s.rule === "max" ? ', rule="max"' : "";
    if (s.side === "both") {
      lines.push(`g = ta.filter(${name}, ${c}${rule})  # minima, then maxima`);
    } else {
      lines.push(`g = ta.filter(${name}, ${c}, order="${s.side}"${rule})`);
      lines.push(`kept, removed = ta.ImageFilter(${name}${s.side === "maxima" ? ", dual=True" : ""}).split(${c}${rule})`);
    }
  } else {
    const dual = s.bandSide === "maxima" ? ", dual=True" : "";
    lines.push(`low, mid, high = ta.bands(${name}, [${code3(s.low)}, ${code3(s.high)}]${dual})`);
  }
  return lines.join("\n");
}

function highlight(source) {
  const esc = (t) => t.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  return source.split("\n").map((line) => {
    const hash = line.indexOf("#");
    const body = hash >= 0 ? line.slice(0, hash) : line;
    const comment = hash >= 0 ? line.slice(hash) : "";
    const coloured = esc(body).replace(/("[^"]*")|\b(import|from|as)\b|\b(\d+(?:\.\d+)?(?:e-?\d+)?)\b/g,
      (m, s, k, n) => (s ? `<span class="s">${s}</span>` : k ? `<span class="k">${k}</span>` : `<span class="n">${n}</span>`));
    return coloured + (comment ? `<span class="c">${esc(comment)}</span>` : "");
  }).join("\n");
}

function facts(list) {
  return list.map(([label, value]) => `<li><span>${label}</span><b>${value}</b></li>`).join("");
}

function panel(title, ...body) {
  const sub = el("span", { class: "sub" });
  const node = el("div", { class: "panel" }, el("h3", {}, el("span", { html: title }), sub), ...body);
  node.sub = sub;
  return node;
}

/* Decode a picture into grey values in [0, 1], at most `maxSide` samples a side. */
async function readImage(file, maxSide = 200) {
  const bitmap = await createImageBitmap(file);
  const scale = Math.min(1, maxSide / Math.max(bitmap.width, bitmap.height));
  const w = Math.max(2, Math.round(bitmap.width * scale)), h = Math.max(2, Math.round(bitmap.height * scale));
  const canvas = document.createElement("canvas");
  canvas.width = w; canvas.height = h;
  const ctx = canvas.getContext("2d");
  ctx.drawImage(bitmap, 0, 0, w, h);
  const { data } = ctx.getImageData(0, 0, w, h);
  const values = new Float64Array(w * h);
  for (let i = 0; i < w * h; i++) values[i] = (0.2126 * data[4 * i] + 0.7152 * data[4 * i + 1] + 0.0722 * data[4 * i + 2]) / 255;
  return { values, shape: [h, w] };
}

/* Diagram groups for the pairs of a filter step: removed ones hollow, maxima
 * as squares (in one dimension they nearly coincide with the minima). */
function stepGroups(steps) {
  return steps.map((s) => ({
    birth: s.birth, death: s.death, hollow: s.removed, colour: SIDE_COLOUR[s.side], square: s.side === "maxima",
  }));
}

function sideLegend(side, name) {
  const shape = side === "maxima" ? ' style="border-radius:1px;' : ' style="';
  return `<span><i${shape}background:${SIDE_COLOUR[side]}"></i>${name}, kept</span>` +
    `<span><i class="hollow"${shape}color:${SIDE_COLOUR[side]}"></i>removed</span>`;
}

function criterionLines(s) {
  return s.mode === "filter" && ["persistence", "and", "or"].includes(s.kind)
    ? [{ offset: s.eps, label: "ε" }] : [];
}

function filterFacts(s, r) {
  const list = [
    ["pairs removed", `${r.n_removed} of ${r.n_pairs}`],
    ["‖g − f‖<sub>∞</sub>", fmt(r.sup)],
    ["largest persistence removed", fmt(r.bound)],
    ["‖g − f‖<sub>∞</sub> ≤ that", r.sup <= r.bound + 1e-12 ? '<span class="ok">✓</span>' : "✗"],
  ];
  if (s.kind === "persistence") list.push(["and below ε", r.bound < s.eps ? '<span class="ok">✓</span>' : "✗"]);
  list.push(["kept pairs", "unchanged (exactly)"]);
  return list;
}

/* ================================================================ 1-D signals */

const Signals = {
  session: "signals",
  state: { sample: "waves", seed: 1, mode: "filter", side: "both", kind: "persistence", eps: 0.1, size: 20, keep: 6, rule: "min", low: 0.03, high: 0.2, bandSide: "minima" },
  data: null,
  result: null,

  init() {
    const s = this.state;
    this.controls = buildControls($("#signals-controls"), s, [
      { type: "heading", label: "Signal" },
      { type: "select", key: "sample", label: "Example", options: [["waves", "Waves and noise"], ["walk", "Random walk"], ["spectrum", "Spectrum (lines as minima)"]] },
      { type: "buttons", buttons: [["New noise", () => { s.seed += 1; this.load(); }], ["Flatten", () => this.flatten()]] },
      { type: "heading", label: "Topology" },
      ...filterItems({ maxArea: 300 }),
    ], (key) => {
      orderBands(s, key);
      if (key === "sample") this.load();
      else this.compute();
    });
    const views = $("#signals-views");
    this.main = el("canvas", { class: "draw" });
    this.removed = el("canvas");
    this.bands = [el("canvas"), el("canvas"), el("canvas")];
    this.diagram = el("canvas");
    this.code = el("pre", { class: "code" });
    this.facts = el("ul", { class: "facts" });
    this.legend = el("div", { class: "legend" });
    this.mainPanel = panel("Signal <var>f</var> and result <var>g</var>", this.main,
      el("div", { class: "caption", text: "Drag across the plot to draw a new signal." }));
    this.removedPanel = panel("What was removed, <var>f</var> − <var>g</var>", this.removed);
    this.bandPanels = [
      panel("Low band <var>L</var>: persistence below <var>a</var>", this.bands[0]),
      panel("Middle band <var>M</var>: persistence in [<var>a</var>, <var>b</var>)", this.bands[1]),
      panel("High band <var>H</var>: persistence at least <var>b</var>", this.bands[2]),
    ];
    views.append(el("div", { class: "row" },
      el("div", { class: "stack" }, this.mainPanel, this.removedPanel, ...this.bandPanels),
      el("div", { class: "stack" },
        panel("Persistence diagram", this.diagram, this.legend),
        panel("Guarantees", this.facts),
        panel("In Python", this.code))));
    this.bandPanels.forEach((p) => { p.hidden = true; });
    this.attachDrawing();
    this.run = latest(async () => {
      if (this.dirty) {
        this.dirty = false;
        await py.call(this.session, "load", this.data.values, this.data.shape, false);
      }
      const st = { ...this.state };  // as requested, whatever changes meanwhile
      const result = st.mode === "filter"
        ? await py.call(this.session, "filter", { kind: st.kind, eps: st.eps, size: st.size, keep: st.keep }, st.side, st.rule)
        : await py.call(this.session, "bands", st.low, st.high, st.bandSide);
      result.mode = st.mode;
      this.result = result;
      this.render();
    });
  },

  async load() {
    this.data = await py.call(this.session, "sample", this.state.sample, this.state.seed);
    this.compute();
  },

  flatten() {
    if (!this.data) return;
    this.data.values.fill(0.5);
    this.dirty = true;
    this.compute();
  },

  compute() { if (this.data) this.run(); },

  attachDrawing() {
    let last = null;
    const point = (event) => {
      if (!this.axes || !this.data) return null;
      const rect = this.main.getBoundingClientRect();
      const i = Math.round(this.axes.vx(event.clientX - rect.left));
      const v = clamp(this.axes.vy(event.clientY - rect.top), 0, 1);
      return [clamp(i, 0, this.data.values.length - 1), v];
    };
    const paint = (event) => {
      const p = point(event);
      if (!p) return;
      const [i, v] = p;
      const [i0, v0] = last || p;
      const step = i >= i0 ? 1 : -1;
      for (let k = i0; k !== i + step; k += step) {
        const t = i === i0 ? 1 : (k - i0) / (i - i0);
        this.data.values[k] = v0 + (v - v0) * t;
      }
      last = p;
      this.dirty = true;
      this.drawMain();
      this.compute();
    };
    this.main.addEventListener("pointerdown", (event) => {
      this.main.setPointerCapture(event.pointerId);
      last = null;
      paint(event);
    });
    this.main.addEventListener("pointermove", (event) => { if (this.main.hasPointerCapture(event.pointerId)) paint(event); });
    this.main.addEventListener("pointerup", () => { last = null; });
  },

  drawMain() {
    const f = this.data.values;
    const r = this.result;
    const series = [];
    if (r && r.mode === "filter" && r.filtered.length === f.length) {
      series.push({ y: f, fill: r.filtered, fillColour: "rgba(47,111,179,0.16)", fillOnly: true });
      series.push({ y: f, colour: "#9aa3ad", width: 1.2 });
      series.push({ y: r.filtered, colour: "#2f6fb3", width: 1.8 });
    } else if (r && r.mode === "bands" && r.parts[2].length === f.length) {
      series.push({ y: f, colour: "#9aa3ad", width: 1.2 });
      series.push({ y: r.parts[2], colour: "#2f6fb3", width: 1.8 });
    } else {
      series.push({ y: f, colour: INK, width: 1.4 });
    }
    this.axes = linePanel(this.main, series, { height: 250, range: [-0.05, 1.05] });
  },

  render() {
    if (!this.data || $("#tab-signals").hidden) return;
    const s = this.state, r = this.result;
    const filtering = r ? r.mode === "filter" : s.mode === "filter";
    this.removedPanel.hidden = !filtering;
    this.bandPanels.forEach((p) => { p.hidden = filtering; });
    this.mainPanel.querySelector("h3 span").innerHTML = filtering
      ? "Signal <var>f</var> (grey) and result <var>g</var> (blue)"
      : "Signal <var>f</var> (grey) and its high band <var>H</var> (blue)";
    this.drawMain();
    if (!r) return;
    if (filtering) {
      const diff = r.removed;
      const m = Math.max(maxAbs(diff), 1e-9);
      linePanel(this.removed, [{ y: diff, colour: "#d0661f", width: 1.3 }], { height: 130, range: [-1.1 * m, 1.1 * m] });
      diagramPanel(this.diagram, stepGroups(r.steps), { lines: criterionLines(s) });
      this.legend.innerHTML = r.steps.map((st) => sideLegend(st.side, st.side)).join("");
      this.facts.innerHTML = facts(filterFacts(s, r));
    } else {
      r.parts.forEach((part, k) => {
        const m = Math.max(maxAbs(part), 1e-9);
        const range = k === 2 ? [-0.05, 1.05] : [-1.1 * m, 1.1 * m];
        linePanel(this.bands[k], [{ y: part, colour: BAND_COLOUR[k], width: 1.4 }], { height: 120, range });
      });
      diagramPanel(this.diagram, [0, 1, 2].map((k) => ({
        birth: r.birth, death: r.death, colour: BAND_COLOUR[k], select: (i) => r.band[i] === k,
      })), { lines: [{ offset: s.low, label: "a" }, { offset: s.high, label: "b" }] });
      const counts = [0, 0, 0];
      r.band.forEach((b) => { counts[b] += 1; });
      this.legend.innerHTML = ["low", "middle", "high"].map((name, k) =>
        `<span><i style="background:${BAND_COLOUR[k]}"></i>${name} (${counts[k]})</span>`).join("");
      this.facts.innerHTML = facts([
        ["max |<var>L</var>|", `${fmt(r.max_abs[0])} &lt; a = ${fmt(s.low)}`],
        ["max |<var>M</var>|", `${fmt(r.max_abs[1])} &lt; b = ${fmt(s.high)}`],
        ["max |<var>L</var> + <var>M</var> + <var>H</var> − <var>f</var>|", fmt(r.residual)],
        ["pairs of each band", "exactly those of its basins"],
      ]);
    }
    this.code.innerHTML = highlight(filterCode(s, "signal"));
  },

  show() {
    if (!this.data) this.load();
    else this.render();
  },
};

/* ================================================================ images and volumes */

const Images = {
  session: "images",
  state: { sample: "terrain", seed: 1, mode: "filter", side: "both", kind: "and", eps: 0.08, size: 25, keep: 6, rule: "min", low: 0.03, high: 0.15, bandSide: "minima", axis: "0", slice: 20 },
  data: null,
  result: null,

  init() {
    const s = this.state;
    const isVolume = () => this.data && this.data.shape.length === 3;
    this.controls = buildControls($("#images-controls"), s, [
      { type: "heading", label: "Data" },
      { type: "select", key: "sample", label: "Example", options: [["terrain", "Terrain"], ["craters", "Bumps and pits"], ["noise", "Uniform noise"], ["volume", "Volume, 40³"]] },
      { type: "buttons", buttons: [["New noise", () => { s.seed += 1; this.load(); }]] },
      { type: "file", text: "Open an image…", open: (file) => this.open(file) },
      { type: "segment", key: "axis", label: "Section across axis", options: [["0", "0"], ["1", "1"], ["2", "2"]], show: isVolume },
      { type: "slider", key: "slice", label: "Section index", integer: true, range: () => [0, isVolume() ? this.data.shape[Number(s.axis)] - 1 : 1], show: isVolume },
      { type: "heading", label: "Topology" },
      ...filterItems({ maxArea: 2000 }),
    ], (key) => {
      orderBands(s, key);
      if (key === "sample") this.load();
      else if (key === "axis" || key === "slice") {
        if (key === "axis") s.slice = Math.floor(this.data.shape[Number(s.axis)] / 2);
        this.controls.refresh();
        this.render();
      } else this.compute();
    });
    this.canvases = [el("canvas"), el("canvas"), el("canvas"), el("canvas")];
    this.panels = this.canvases.map((c) => panel("", c));
    this.caption = el("div", { class: "caption" });
    this.diagram = el("canvas");
    this.legend = el("div", { class: "legend" });
    this.facts = el("ul", { class: "facts" });
    this.code = el("pre", { class: "code" });
    $("#images-views").append(
      el("div", { class: "row images" }, ...this.panels),
      this.caption,
      el("div", { class: "row" },
        el("div", { class: "readout" }, panel("Guarantees", this.facts), panel("In Python", this.code)),
        panel("Persistence diagram", this.diagram, this.legend)));
    this.canvases.forEach((canvas, k) => {
      canvas.addEventListener("pointermove", (event) => this.hover(k, event));
      canvas.addEventListener("pointerleave", () => { this.caption.textContent = ""; });
    });
    this.run = latest(async () => {
      const st = { ...this.state };  // as requested, whatever changes meanwhile
      const result = st.mode === "filter"
        ? await py.call(this.session, "filter", { kind: st.kind, eps: st.eps, size: st.size, keep: st.keep }, st.side, st.rule)
        : await py.call(this.session, "bands", st.low, st.high, st.bandSide);
      result.mode = st.mode;
      this.result = result;
      this.render();
    });
  },

  adopt(data) {
    this.data = data;
    data.range = robustRange(data.values);
    if (data.shape.length === 3) this.state.slice = Math.floor(data.shape[Number(this.state.axis)] / 2);
    this.result = null;
    this.controls.refresh();
    this.compute();
  },

  async load() { this.adopt(await py.call(this.session, "sample", this.state.sample, this.state.seed)); },

  async open(file) {
    try {
      const image = await readImage(file);
      this.adopt(await py.call(this.session, "load", image.values, image.shape, true));
    } catch (error) { toast(`Could not read the image: ${error.message}`); }
  },

  compute() { if (this.data) this.run(); },

  sectionOf() {
    return section(this.data.shape, Number(this.state.axis), Number(this.state.slice));
  },

  layers() {
    const r = this.result, f = this.data.values, range = this.data.range;
    if (!r) return [["Signal <var>f</var>", f, "viridis", range]];
    if (r.mode === "filter") {
      const m = Math.max(maxAbs(r.removed), 1e-9);
      return [
        ["Signal <var>f</var>", f, "viridis", range],
        ["Result <var>g</var>", r.filtered, "viridis", range],
        ["Removed, <var>f</var> − <var>g</var>", r.removed, "diverging", [-m, m]],
      ];
    }
    const sym = (a) => { const m = Math.max(maxAbs(a), 1e-9); return [-m, m]; };
    return [
      ["Signal <var>f</var>", f, "viridis", range],
      ["Low band <var>L</var>", r.parts[0], "diverging", sym(r.parts[0])],
      ["Middle band <var>M</var>", r.parts[1], "diverging", sym(r.parts[1])],
      ["High band <var>H</var>", r.parts[2], "viridis", range],
    ];
  },

  render() {
    if (!this.data || $("#tab-images").hidden) return;
    const s = this.state, r = this.result;
    const sec = this.sectionOf();
    const layers = this.layers();
    const volume = this.data.shape.length === 3;
    this.views = [];
    this.panels.forEach((p, k) => {
      p.hidden = k >= layers.length;
      if (p.hidden) return;
      const [title, values, cmap, [lo, hi]] = layers[k];
      p.querySelector("h3 span").innerHTML = title;
      p.sub.textContent = cmap === "diverging" ? `±${fmt(hi)}` : (volume ? `section ${sectionLabel(Number(s.axis), s.slice)}` : `${sec.rows} × ${sec.cols}`);
      this.views[k] = fieldPanel(this.canvases[k], gather(values, sec), sec.rows, sec.cols, cmap, lo, hi, 360);
      this.views[k].values = values;
    });
    if (!r) return;
    const dim = this.data.shape.length;
    const top = `H<sub>${dim - 1}</sub>`;
    if (r.mode === "filter") {
      diagramPanel(this.diagram, stepGroups(r.steps), { lines: criterionLines(s) });
      this.legend.innerHTML = r.steps.map((st) =>
        sideLegend(st.side, st.side === "minima" ? "H<sub>0</sub> (minima)" : `${top} (maxima)`)).join("");
      this.facts.innerHTML = facts(filterFacts(s, r));
    } else {
      diagramPanel(this.diagram, [0, 1, 2].map((k) => ({
        birth: r.birth, death: r.death, colour: BAND_COLOUR[k], select: (i) => r.band[i] === k,
      })), { lines: [{ offset: s.low, label: "a" }, { offset: s.high, label: "b" }] });
      const counts = [0, 0, 0];
      r.band.forEach((b) => { counts[b] += 1; });
      const degree = s.bandSide === "minima" ? "H<sub>0</sub>" : top;
      this.legend.innerHTML = `<span>${degree}:</span>` + ["low", "middle", "high"].map((name, k) =>
        `<span><i style="background:${BAND_COLOUR[k]}"></i>${name} (${counts[k]})</span>`).join("");
      this.facts.innerHTML = facts([
        ["max |<var>L</var>|", `${fmt(r.max_abs[0])} &lt; a = ${fmt(s.low)}`],
        ["max |<var>M</var>|", `${fmt(r.max_abs[1])} &lt; b = ${fmt(s.high)}`],
        ["max |<var>L</var> + <var>M</var> + <var>H</var> − <var>f</var>|", fmt(r.residual)],
        ["pairs of each band", "exactly those of its basins"],
      ]);
    }
    this.code.innerHTML = highlight(filterCode(s, volume ? "volume" : "image"));
  },

  hover(k, event) {
    const view = this.views && this.views[k];
    if (!view) return;
    const at = pixelAt(view, event);
    if (!at) { this.caption.textContent = ""; return; }
    const sec = this.sectionOf();
    const p = sec.idx ? sec.idx[at[0] * sec.cols + at[1]] : at[0] * sec.cols + at[1];
    const where = unravel(p, this.data.shape).join(", ");
    const layers = this.layers();
    const values = layers.map(([title, v]) => `${title.replace(/<[^>]+>/g, "")} = ${fmt(v[p], 4)}`);
    this.caption.textContent = `at (${where}):  ${values.join(" · ")}`;
  },

  show() {
    if (!this.data) this.load();
    else this.render();
  },
};

/* ================================================================ basin hierarchy */

const Hierarchy = {
  session: "hierarchy",
  state: { sample: "terrain", seed: 1, side: "minima", eps: 0.02, hidePers: 0.08, hideArea: 30, axis: "0", slice: 20 },
  data: null,
  H: null,
  hovered: null,
  pinned: null,

  init() {
    const s = this.state;
    const isVolume = () => this.data && this.data.shape.length === 3;
    this.controls = buildControls($("#hierarchy-controls"), s, [
      { type: "heading", label: "Data" },
      { type: "select", key: "sample", label: "Example", options: [["terrain", "Terrain"], ["craters", "Bumps and pits"], ["noise", "Uniform noise"], ["volume", "Volume, 40³"]] },
      { type: "buttons", buttons: [["New noise", () => { s.seed += 1; this.load(); }]] },
      { type: "file", text: "Open an image…", open: (file) => this.open(file) },
      { type: "segment", key: "axis", label: "Section across axis", options: [["0", "0"], ["1", "1"], ["2", "2"]], show: isVolume },
      { type: "slider", key: "slice", label: "Section index", integer: true, range: () => [0, isVolume() ? this.data.shape[Number(s.axis)] - 1 : 1], show: isVolume },
      { type: "heading", label: "Hierarchy" },
      { type: "segment", key: "side", label: "Basins of", options: [["minima", "Minima"], ["maxima", "Maxima"]] },
      { type: "slider", key: "eps", label: "merge basins with persistence below", min: 0.001, max: 0.5, log: true },
      { type: "heading", label: "Readability" },
      { type: "slider", key: "hidePers", label: "hide persistence below", min: 0.001, max: 1, log: true },
      { type: "slider", key: "hideArea", label: "hide area below", min: 1, max: 3000, log: true, integer: true },
      { type: "note", html: "Hidden basins stay in the hierarchy, and so do their numbers; a basin hidden takes the basins inside it with it." },
    ], (key) => {
      if (key === "sample") this.load();
      else if (key === "axis" || key === "slice") {
        if (key === "axis") s.slice = Math.floor(this.data.shape[Number(s.axis)] / 2);
        this.controls.refresh();
        this.render();
      } else this.compute();
    });
    this.overlay = el("canvas");
    this.tree = el("canvas");
    this.info = el("div", { class: "info" });
    this.code = el("pre", { class: "code" });
    this.overlayPanel = panel("Basins over the signal", this.overlay);
    this.treePanel = panel("Merge tree", this.tree);
    $("#hierarchy-views").append(
      el("div", { class: "row hierarchy" }, this.overlayPanel, this.treePanel),
      el("div", { class: "readout" }, panel("Selected basin", this.info), panel("In Python", this.code)));
    for (const canvas of [this.overlay, this.tree]) {
      canvas.addEventListener("pointermove", (event) => this.pointer(canvas, event));
      canvas.addEventListener("pointerleave", () => { this.hovered = null; this.render(); });
      canvas.addEventListener("click", (event) => this.click(canvas, event));
    }
    this.run = latest(async () => {
      const st = { ...this.state };
      const H = await py.call(this.session, "hierarchy", st.eps, st.hidePers, st.hideArea, st.side);
      this.prepare(H);
      this.render();
    });
  },

  adopt(data) {
    this.data = data;
    data.range = robustRange(data.values);
    if (data.shape.length === 3) this.state.slice = Math.floor(data.shape[Number(this.state.axis)] / 2);
    this.H = null;
    this.pinned = this.hovered = null;
    this.controls.refresh();
    this.compute();
  },

  async load() { this.adopt(await py.call(this.session, "sample", this.state.sample, this.state.seed)); },

  async open(file) {
    try {
      const image = await readImage(file);
      this.adopt(await py.call(this.session, "load", image.values, image.shape, true));
    } catch (error) { toast(`Could not read the image: ${error.message}`); }
  },

  compute() { if (this.data) this.run(); },

  prepare(H) {
    const n = H.n_nodes;
    H.shownDepth = new Int32Array(n);
    H.rgb = new Array(n);
    let columns = 0;
    let pmax = 0;
    for (let v = 0; v < n; v++) {
      if (v > 0) H.shownDepth[v] = H.shownDepth[H.parent[v]] + (H.shown[v] ? 1 : 0);
      const c = H.colour[v];
      const base = v === 0 ? [20, 22, 26] : c >= 0 && c < 10 ? rgb(TAB10[c]) : [150, 150, 150];
      const paler = v === 0 ? 0 : Math.min(0.18 * Math.max(H.depth[v] - 1, 0), 0.55);
      H.rgb[v] = base.map((x) => x * (1 - paler) + 255 * paler);
      if (H.shown[v]) columns = Math.max(columns, H.column[v] + 1);
      if (v > 0 && H.shown[v] && Number.isFinite(H.persistence[v])) pmax = Math.max(pmax, H.persistence[v]);
    }
    H.columns = Math.max(1, columns);
    H.pmax = pmax || 1;
    if (this.pinned !== null && (this.pinned >= n || !H.shown[this.pinned])) this.pinned = null;
    this.hovered = null;
    this.H = H;
  },

  inside(v, u) { const H = this.H; return H.start[v] <= H.start[u] && H.start[u] < H.stop[v]; },

  focus() { return this.pinned !== null ? this.pinned : this.hovered; },

  render() {
    if (!this.data || $("#tab-hierarchy").hidden) return;
    this.drawOverlay();
    this.drawTree();
    this.describe();
    const s = this.state;
    const dual = s.side === "maxima" ? ", dual=True" : "";
    const volume = this.data.shape.length === 3;
    const name = volume ? "volume" : "image";
    const sectionArg = volume ? `, section=${sectionCode(Number(s.axis), s.slice)}` : "";
    this.code.innerHTML = highlight([
      ...(volume ? ["import numpy as np"] : []),
      "import topapprox as ta",
      "from topapprox.criteria import area, persistence",
      "",
      `h = ta.ImageFilter(${name}${dual}).basin_hierarchy(persistence < ${code3(s.eps)})`,
      `hide = (persistence < ${code3(s.hidePers)}) | (area < ${s.hideArea})`,
      `ta.plot_basin_hierarchy(h, hide=hide${sectionArg})`,
      "ta.plot_merge_tree(h, hide=hide)",
      `ta.explore_basin_hierarchy(h, hide=hide${sectionArg})  # linked, as here`,
    ].join("\n"));
  },

  drawOverlay() {
    const H = this.H, shape = this.data.shape;
    const axis = Number(this.state.axis), index = Number(this.state.slice);
    const sec = section(shape, axis, index);
    const values = gather(this.data.values, sec);
    const view = fieldPanel(this.overlay, values, sec.rows, sec.cols, "grey", ...this.data.range, 520);
    this.view = view;
    this.overlayPanel.sub.textContent = shape.length === 3 ? `section ${sectionLabel(axis, index)}` : `${sec.rows} × ${sec.cols}`;
    if (!H || H.atom.length !== this.data.values.length) return;
    const { ctx } = view;
    const n = sec.rows * sec.cols;
    const node = new Int32Array(n);
    for (let i = 0; i < n; i++) node[i] = H.shown_as[H.atom[sec.idx ? sec.idx[i] : i]];
    const focus = this.focus();
    const inFocus = new Uint8Array(n);
    if (focus !== null) for (let i = 0; i < n; i++) inFocus[i] = this.inside(focus, node[i]) ? 1 : 0;
    // Fills, paler the shallower, at the samples' own resolution.
    const image = new ImageData(sec.cols, sec.rows);
    for (let i = 0; i < n; i++) {
      const u = node[i];
      if (u === 0) continue;
      const [r, g, b] = H.rgb[u];
      let alpha = Math.min(0.14 + 0.1 * H.shownDepth[u], 0.5);
      if (focus !== null) alpha = inFocus[i] ? Math.min(alpha + 0.2, 0.65) : alpha * 0.3;
      image.data.set([r, g, b, Math.round(alpha * 255)], 4 * i);
    }
    scratch.width = sec.cols;
    scratch.height = sec.rows;
    scratch.getContext("2d").putImageData(image, 0, 0);
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(scratch, view.left, view.top, view.width, view.height);
    // Outlines along pixel edges where the deepest shown basin changes.
    const paths = new Map();
    const focusPath = new Path2D();
    const edge = (u, w, x0, y0, x1, y1, fi, fj) => {
      const owner = H.shownDepth[u] >= H.shownDepth[w] ? u : w;
      if (owner !== 0) {
        if (!paths.has(owner)) paths.set(owner, new Path2D());
        const path = paths.get(owner);
        path.moveTo(x0, y0); path.lineTo(x1, y1);
      }
      if (focus !== null && inFocus[fi] !== inFocus[fj]) { focusPath.moveTo(x0, y0); focusPath.lineTo(x1, y1); }
    };
    const X = (c) => view.left + c * view.sx, Y = (r) => view.top + r * view.sy;
    for (let r = 0; r < sec.rows; r++) for (let c = 0; c < sec.cols; c++) {
      const i = r * sec.cols + c;
      if (c + 1 < sec.cols && (node[i] !== node[i + 1] || inFocus[i] !== inFocus[i + 1])) edge(node[i], node[i + 1], X(c + 1), Y(r), X(c + 1), Y(r + 1), i, i + 1);
      if (r + 1 < sec.rows && (node[i] !== node[i + sec.cols] || inFocus[i] !== inFocus[i + sec.cols])) edge(node[i], node[i + sec.cols], X(c), Y(r + 1), X(c + 1), Y(r + 1), i, i + sec.cols);
    }
    ctx.lineCap = "round";
    for (const [u, path] of paths) {
      const dim = focus !== null && !this.inside(focus, u);
      ctx.strokeStyle = css(H.rgb[u], dim ? 0.25 : 0.95);
      ctx.lineWidth = 1.3;
      ctx.stroke(path);
    }
    if (focus !== null) {
      ctx.strokeStyle = "rgba(255,255,255,0.9)";
      ctx.lineWidth = 4;
      ctx.stroke(focusPath);
      ctx.strokeStyle = css(H.rgb[focus] || [0, 0, 0], 1);
      ctx.lineWidth = 2.2;
      ctx.stroke(focusPath);
    }
    // Births lying in the section.
    const labels = H.n_shown <= 60;
    ctx.font = "600 10.5px system-ui, sans-serif";
    for (let v = 1; v < H.n_nodes; v++) {
      if (!H.shown[v] || H.birth_sample[v] < 0) continue;
      const at = place(H.birth_sample[v], shape, axis, index);
      if (!at) continue;
      const x = view.left + (at[1] + 0.5) * view.sx, y = view.top + (at[0] + 0.5) * view.sy;
      const dim = focus !== null && !this.inside(focus, v);
      ctx.globalAlpha = dim ? 0.3 : 1;
      ctx.beginPath(); ctx.arc(x, y, 3.6, 0, 2 * Math.PI);
      ctx.fillStyle = css(H.rgb[v]); ctx.fill();
      ctx.strokeStyle = "#fff"; ctx.lineWidth = 1.2; ctx.stroke();
      if (labels || v === focus) {
        ctx.lineWidth = 3; ctx.strokeStyle = "rgba(255,255,255,0.9)";
        ctx.strokeText(String(v), x + 5, y - 5);
        ctx.fillStyle = INK; ctx.fillText(String(v), x + 5, y - 5);
      }
      ctx.globalAlpha = 1;
    }
  },

  treeGeometry() {
    const H = this.H;
    const width = this.tree.clientWidth;
    const height = Math.max(260, this.view ? this.view.height : 400);
    let lo = Infinity, hi = -Infinity;
    for (let v = 0; v < H.n_nodes; v++) {
      if (!H.shown[v]) continue;
      for (const value of [H.birth[v], H.death[v]]) if (Number.isFinite(value)) { lo = Math.min(lo, value); hi = Math.max(hi, value); }
    }
    if (!(hi > lo)) { lo = 0; hi = 1; }
    const pad = 0.06 * (hi - lo);
    return { width, height, lo: lo - pad, hi: hi + pad };
  },

  drawTree() {
    const H = this.H;
    if (!H) { fit(this.tree, this.tree.clientWidth, 300); return; }
    const g = this.treeGeometry();
    const ctx = fit(this.tree, g.width, g.height);
    const ax = new Axes(ctx, { left: 46, top: 8, width: g.width - 56, height: g.height - 20 }, [0, H.columns], [g.lo, g.hi]);
    ax.frame({ xticks: false, ylabel: "signal value" });
    this.treeAxes = ax;
    this.treeSide = H.dual ? "maxima" : "minima";
    const focus = this.focus();
    const X = (v) => ax.px(H.column[v] + 0.5);
    const Y = (value, open) => (Number.isFinite(value) ? ax.py(value) : open);
    const top = ax.box.top, bottom = ax.box.top + ax.box.height;
    ax.clip();
    for (let v = 0; v < H.n_nodes; v++) {
      if (!H.shown[v]) continue;
      const strong = focus === null || this.inside(focus, v);
      const ancestor = focus !== null && this.inside(v, focus);
      ctx.globalAlpha = strong ? 1 : ancestor ? 0.55 : 0.15;
      const x = X(v);
      const open = H.dual ? bottom : top;
      const y0 = Y(H.birth[v], H.dual ? top : bottom);
      const y1 = Y(H.death[v], open);
      const width = v === 0 ? 3 : 0.8 + 3.2 * Math.sqrt(Math.min(1, (Number.isFinite(H.persistence[v]) ? H.persistence[v] : H.pmax) / H.pmax));
      ctx.strokeStyle = css(H.rgb[v]);
      ctx.lineWidth = v === focus ? width + 1.5 : width;
      ctx.lineCap = "butt";
      ctx.beginPath(); ctx.moveTo(x, y0); ctx.lineTo(x, y1); ctx.stroke();
      if (v > 0 && Number.isFinite(H.death[v])) {
        ctx.lineWidth = 1;
        ctx.beginPath(); ctx.moveTo(X(H.parent[v]), y1 + 0.5); ctx.lineTo(x, y1 + 0.5); ctx.stroke();
      }
      if (Number.isFinite(H.birth[v])) {
        ctx.fillStyle = css(H.rgb[v]);
        ctx.beginPath(); ctx.arc(x, y0, v === focus ? 4.2 : 2.8, 0, 2 * Math.PI); ctx.fill();
      }
      if (H.n_shown <= 60 || v === focus) {
        ctx.font = "600 10px system-ui, sans-serif";
        ctx.textAlign = "center";
        ctx.fillStyle = INK;
        ctx.fillText(String(v), x, H.dual ? y0 - 6 : y0 + 13);
      }
    }
    ctx.globalAlpha = 1;
    ctx.restore();
    this.treePanel.sub.textContent = `${H.n_shown - 1} of ${H.n_nodes - 1} basins shown`;
  },

  nodeAtTree(event) {
    const H = this.H, ax = this.treeAxes;
    if (!H || !ax) return null;
    const rect = this.tree.getBoundingClientRect();
    const mx = event.clientX - rect.left, my = event.clientY - rect.top;
    const reach = Math.max(4, ax.box.width / H.columns / 2);
    const top = ax.box.top, bottom = ax.box.top + ax.box.height;
    let best = null, bestDist = Infinity;
    for (let v = 0; v < H.n_nodes; v++) {
      if (!H.shown[v]) continue;
      const x = ax.px(H.column[v] + 0.5);
      const d = Math.abs(mx - x);
      if (d > reach || d >= bestDist) continue;
      const a = Number.isFinite(H.birth[v]) ? ax.py(H.birth[v]) : (H.dual ? top : bottom);
      const b = Number.isFinite(H.death[v]) ? ax.py(H.death[v]) : (H.dual ? bottom : top);
      if (my < Math.min(a, b) - 6 || my > Math.max(a, b) + 6) continue;
      best = v; bestDist = d;
    }
    return best;
  },

  nodeAtOverlay(event) {
    const H = this.H;
    if (!H || !this.view) return null;
    const at = pixelAt(this.view, event);
    if (!at) return null;
    const sec = section(this.data.shape, Number(this.state.axis), Number(this.state.slice));
    const i = at[0] * sec.cols + at[1];
    return H.shown_as[H.atom[sec.idx ? sec.idx[i] : i]];
  },

  pointer(canvas, event) {
    const v = canvas === this.tree ? this.nodeAtTree(event) : this.nodeAtOverlay(event);
    if (v !== this.hovered) { this.hovered = v; this.render(); }
  },

  click(canvas, event) {
    const v = canvas === this.tree ? this.nodeAtTree(event) : this.nodeAtOverlay(event);
    this.pinned = v === null || v === this.pinned ? null : v;
    // In a volume, move the section to a basin born outside it.
    const H = this.H, shape = this.data.shape;
    if (this.pinned !== null && shape.length === 3 && H.birth_sample[this.pinned] >= 0) {
      const at = unravel(H.birth_sample[this.pinned], shape);
      const axis = Number(this.state.axis);
      if (at[axis] !== Number(this.state.slice)) { this.state.slice = at[axis]; this.controls.refresh(); }
    }
    this.render();
  },

  describe() {
    const H = this.H, v = this.focus();
    if (!H) { this.info.innerHTML = '<span class="muted">Computing…</span>'; return; }
    if (v === null) {
      this.info.innerHTML = `<div class="title">${H.n_shown - 1} basins shown, ${H.n_nodes - 1} in the hierarchy</div>` +
        '<div class="muted">Point at a region or a bar to see one basin in both views; click to keep it.</div>';
      return;
    }
    let nested = 0, shownNested = 0;
    for (let u = 0; u < H.n_nodes; u++) {
      if (u !== v && this.inside(v, u)) { nested += 1; if (H.shown[u]) shownNested += 1; }
    }
    const shape = this.data.shape;
    const born = H.birth_sample[v] >= 0 ? ` at (${unravel(H.birth_sample[v], shape).join(", ")})` : "";
    const word = H.dual ? "maximum" : "minimum";
    if (v === 0) {
      this.info.innerHTML = `<div class="title">Root ${H.dual ? "(the outside, at infinity)" : `(the global ${word})`}</div>` +
        `<div>born at ${fmt(H.birth[v], 4)}${born}; never dies: the essential class</div>` +
        `<div class="muted">${shownNested} basins shown inside it, ${nested} in all</div>`;
      return;
    }
    const finite = Number.isFinite(H.death[v]);
    this.info.innerHTML =
      `<div class="title">Basin ${v} <span class="muted">· depth ${H.depth[v]} · inside basin ${H.parent[v]}</span></div>` +
      `<div>born at the ${word} ${fmt(H.birth[v], 4)}${born}; ${finite ? `merges at ${fmt(H.death[v], 4)}` : "never merges"}</div>` +
      `<div>persistence <b>${fmt(H.persistence[v], 4)}</b> · area <b>${H.area[v]}</b> samples</div>` +
      `<div class="muted">${shownNested} nested basins shown, ${nested} in all${this.pinned === v ? " · click again to release" : ""}</div>`;
  },

  show() {
    if (!this.data) this.load();
    else this.render();
  },
};

/* ================================================================ tabs */

const TABS = { signals: Signals, images: Images, hierarchy: Hierarchy, about: null };
let current = "signals";

function select(name) {
  current = name;
  for (const button of document.querySelectorAll(".tabs button")) {
    button.setAttribute("aria-selected", String(button.dataset.tab === name));
  }
  for (const key of Object.keys(TABS)) $(`#tab-${key}`).hidden = key !== name;
  if (TABS[name]) TABS[name].show();
}

function fromHash() {
  const name = location.hash.slice(1);
  return TABS[name] !== undefined ? name : "signals";
}

for (const button of document.querySelectorAll(".tabs button")) {
  button.addEventListener("click", () => {
    if (location.hash !== `#${button.dataset.tab}`) history.pushState(null, "", `#${button.dataset.tab}`);
    select(button.dataset.tab);
  });
}
window.addEventListener("hashchange", () => select(fromHash()));
window.addEventListener("popstate", () => select(fromHash()));

let resizeTimer = null;
window.addEventListener("resize", () => {
  clearTimeout(resizeTimer);
  resizeTimer = setTimeout(() => { if (TABS[current]) TABS[current].render(); }, 120);
});

Signals.init();
Images.init();
Hierarchy.init();
select(fromHash());
