# AVS-AiTD

AVS-AiTD is a Flask security dashboard with two main tools:  website vulnerability checks and historical web-log threat analysis. A separate request-level classifier is also available through an API endpoint.

## Project structure

- `app.py` — the root Flask entry point discovered by Vercel; it exposes `avs_platform.app:app`.
- `avs_platform/` — the dashboard, Flask routes, templates, CSS, detectors, and runtime model files.
- `avs_platform/model_assets/` — trained history and HTTP request classification artifacts required by the dashboard.
- `vulnerability_scanner/` — checks for SQL injection indicators, reflected markup, and selected missing security headers. `test_site/` is a local fixture, not part of the deployed app.
- `testwebsite/` — dataset preparation, model training, analysis scripts, and JSON evaluation reports. These reports document controlled experiments; they are not a guarantee of production accuracy.
- `requirements.txt` — Python runtime dependencies.
- `vercel.json` and `.python-version` — Vercel deployment configuration and Python version.

The dashboard's stylesheet is `avs_platform/static/dashboard.css`; Flask serves it through the template's `url_for('static', ...)` reference. Runtime model files and evaluation reports are committed. Downloaded datasets, local logs, caches, and secrets are excluded by `.gitignore`.

## What the dashboard does

- **Website scanner:** sends a small number of requests to a URL submitted by an authenticated user. SQLi and XSS checks use query parameters already present in the URL; the scanner does not crawl pages or submit forms. Local/private destinations are blocked except for the explicit local fixture test mode. Only scan systems you own or are authorized to assess.
- **Historical log analysis:** accepts Apache combined access logs or AVS pipe-separated activity logs up to 4 MB and groups activity into five-minute windows. 
- **HTTP request classification API:** `POST /api/analyze-requests` accepts supported CSV, JSONL, or JSON request records. See the platform README for format and model details.

See [the platform README](avs_platform/README.md) for model details and evaluation reports, and [the scanner README](vulnerability_scanner/README.md) for check behavior and limitations.
