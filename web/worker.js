/* Runs topapprox in Pyodide, off the page's main thread (a module worker).
 *
 * Messages in:  {id, session, name, args}
 * Messages out: {type: "status", text} while loading, {type: "ready", version},
 *               {id, result} or {id, error} for each call.
 * Results are plain objects whose arrays are copied typed arrays, so they can
 * be transferred to the page.
 */
const PYODIDE = "https://cdn.jsdelivr.net/pyodide/v314.0.8/full/";

let call = null;
let pyodide = null;
const queue = [];

function copy(value, transfer) {
  if (ArrayBuffer.isView(value)) {
    const out = value.slice();
    transfer.push(out.buffer);
    return out;
  }
  if (Array.isArray(value)) return value.map((v) => copy(v, transfer));
  if (value && typeof value === "object") {
    const out = {};
    for (const [k, v] of Object.entries(value)) out[k] = copy(v, transfer);
    return out;
  }
  return value;
}

function run({ id, session, name, args }) {
  let result = null;
  // Typed arrays go across as they are; objects and lists become dicts and lists.
  const converted = args.map((a) => (a && typeof a === "object" && !ArrayBuffer.isView(a) ? pyodide.toPy(a) : a));
  try {
    result = call(session, name, ...converted);
    const js = result && result.toJs ? result.toJs({ dict_converter: Object.fromEntries }) : result;
    const transfer = [];
    const out = copy(js, transfer);
    postMessage({ id, result: out }, transfer);
  } catch (error) {
    postMessage({ id, error: String(error && error.message ? error.message : error) });
  } finally {
    if (result && result.destroy) result.destroy();
    for (const a of converted) if (a && a.destroy) a.destroy();
  }
}

onmessage = (event) => {
  if (call) run(event.data);
  else queue.push(event.data);
};

(async () => {
  try {
    postMessage({ type: "status", text: "Loading Python…" });
    const { loadPyodide } = await import(PYODIDE + "pyodide.mjs");
    pyodide = await loadPyodide({ indexURL: PYODIDE });
    postMessage({ type: "status", text: "Loading NumPy…" });
    await pyodide.loadPackage("numpy");
    postMessage({ type: "status", text: "Loading topapprox…" });
    const [archive, glue] = await Promise.all([
      fetch("topapprox.zip").then((r) => { if (!r.ok) throw new Error("topapprox.zip: " + r.status); return r.arrayBuffer(); }),
      fetch("demo.py").then((r) => { if (!r.ok) throw new Error("demo.py: " + r.status); return r.text(); }),
    ]);
    pyodide.unpackArchive(archive, "zip", { extractDir: "/home/pyodide" });
    pyodide.FS.writeFile("/home/pyodide/demo.py", glue);
    const demo = pyodide.pyimport("demo");
    call = demo.call;
    const version = demo.version().toJs({ dict_converter: Object.fromEntries });
    postMessage({ type: "ready", version });
    while (queue.length) run(queue.shift());
  } catch (error) {
    postMessage({ type: "failed", text: String(error && error.message ? error.message : error) });
  }
})();
