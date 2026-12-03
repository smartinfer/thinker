# Thinker admin

A local, read-only web page showing what Thinker has registered: providers, models, routes and model metadata
(limits, reasoning efforts, official prices and their conditions, sources, warnings, verification status).
Models with gaps are flagged: no catalog metadata, unknown price, a paid route priced at zero, or a route price
that differs from the catalog.

```sh
admin/thinker-admin                 # starts on http://127.0.0.1:8790/ and opens the browser
admin/thinker-admin --port 8791     # another port
admin/thinker-admin --no-open       # just serve
```

- Kept separate from the `thinker` library. It only *reads*, through Thinker's public loaders:
  - the route catalog `spec/registry.yaml`;
  - the model catalog `~/.cache/thinker/models/catalog.json`.
- Every page load re-reads both, so it always shows the current data.
- No login is needed:
  - it binds to `127.0.0.1` only;
  - it serves GET requests only;
  - it refuses requests whose `Host` is not that loopback address;
  - it never reads credentials or environment variables.
- Standard library only (Python `http.server`), with plain HTML, CSS and JavaScript. Nothing to build.
- Responsive: one column on phones, a grid on wider screens; follows the system light or dark mode.

Tests: `PYTHONPATH=admin .venv/bin/python -m unittest discover -s admin/tests`
