# The interactive demo

A static web page that runs `topapprox` itself in the browser, through
[Pyodide](https://pyodide.org) (CPython compiled to WebAssembly). It is
published at <https://shizuo-kaji.github.io/topapprox/>.

| File | Role |
| --- | --- |
| `index.html`, `style.css` | The page: four tabs (1-D signals, images and volumes, basin hierarchy, about). |
| `app.js` | Controls, drawing on canvases, linked hover and selection; no framework and no build step. |
| `worker.js` | A module Web Worker that loads Pyodide and NumPy from the jsDelivr CDN, unpacks `topapprox.zip` and runs `demo.py`, so that the page stays responsive while Python works. |
| `demo.py` | The Python side: example data, and one call per view (`filter`, `bands`, `hierarchy`) that returns plain arrays for the page. |
| `build.py` | Assembles the site in `_site/`. |

Without the compiled extension (and without numba), `topapprox` falls back to
its pure-Python backend, which builds the same trees. The page therefore uses
the package's own `.py` files, zipped by `build.py`; nothing is reimplemented
in JavaScript. Pictures that a visitor opens are read in the browser and are
not uploaded anywhere.

## Building and trying it locally

```bash
python web/build.py
python -m http.server 8765 --directory _site
```

and open <http://localhost:8765>. A module worker needs the page to be served
over HTTP, so opening `index.html` as a file does not work. The first visit
downloads Pyodide and NumPy (about 9 MB compressed); the browser caches them.

`build.py` adds a hash of each file's contents to the URLs that load it
(`app.js?v=…`), so that a browser never combines a new page with an old worker
or an old copy of the package.

## Tests

`tests/test_web_demo.py` checks `demo.py` against the package: for every
example, criterion, side and rule, the filtered signal equals `ta.filter`, the
change is within the bound the page reports, the kept pairs are those of the
result, the bands add up to the signal, and each basin region drawn is the
basin's mask.

## Publishing

`.github/workflows/pages.yml` runs those tests with the pure-Python backend,
builds the site and deploys it to GitHub Pages whenever `web/` or `topapprox/`
changes on `main` (or when it is started by hand from the Actions tab).

The site is served from the `shizuo-kaji/topapprox` repository, and the
workflow runs only there. To serve it from another copy, change the `if:`
condition in the workflow and turn Pages on in that repository once (it needs
admin rights): **Settings → Pages → Build and deployment → Source: GitHub
Actions**.
