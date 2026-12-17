# AVS-AiTD

AVS-AiTD is a Flask security dashboard with two main tools: bounded website vulnerability checks and historical web-log threat analysis. A separate request-level classifier is also available through an API endpoint.

## Project structure

- `app.py` — the root Flask entry point discovered by Vercel; it exposes `avs_platform.app:app`.
- `avs_platform/` — the dashboard, Flask routes, templates, CSS, detectors, and runtime model files.
- `avs_platform/model_assets/` — trained history and HTTP request classification artifacts required by the dashboard.
- `vulnerability_scanner/` — checks for SQL injection indicators, reflected markup, and selected missing security headers. `test_site/` is a local fixture, not part of the deployed app.
- `testwebsite/` — dataset preparation, model training, analysis scripts, and JSON evaluation reports. These reports document controlled experiments; they are not a guarantee of production accuracy.
- `requirements.txt` — Python runtime dependencies.
- `vercel.json` and `.python-version` — Vercel deployment configuration and Python version.

The dashboard's stylesheet is `avs_platform/static/dashboard.css`; Flask serves it through the template's `url_for('static', ...)` reference. Runtime model files and evaluation reports are committed. Downloaded datasets, local logs, caches, and secrets are excluded by `.gitignore`.

## Deploy on Vercel

1. Push this repository to GitHub using GitHub Desktop.
2. In Vercel, choose **Add New → Project**, connect GitHub if needed, and import the `AVS-AiTD` repository.
3. Set the **Root Directory** to the repository root (the directory containing this README and `vercel.json`). Leave the framework, build command, and output directory at their detected/default values; do not set a static output directory.
4. Deploy. Vercel detects the Flask `app` in the root `app.py`, installs `requirements.txt`, and runs the dashboard as a Python function.
5. To protect a public demonstration with HTTP Basic Authentication, add `AVS_REQUIRE_DEMO_AUTH=1` and a strong `AVS_DEMO_PASSWORD` in **Project Settings → Environment Variables**, then redeploy. Sign in with username `supervisor` and that password. Keep the password private.

The local-scanner test switch remains off in production by default. Dashboard uploads are limited to 4 MB to stay below Vercel's default function request payload limit. Uploads are processed in the request and are not retained by the server; download reports before leaving the page. Check Vercel's deployment log if a model import or dependency fails.

## Run locally

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python app.py
```

Open `http://127.0.0.1:5001`. For the local scanner fixture only, start `vulnerability_scanner/test_site/app.py` separately and run the dashboard with `AVS_ALLOW_LOCAL_SCANNER_TEST=1`.

## What the dashboard does

- **Website scanner:** sends a small number of requests to a URL submitted by an authenticated user. SQLi and XSS checks use query parameters already present in the URL; the scanner does not crawl pages or submit forms. Local/private destinations are blocked except for the explicit local fixture test mode. Only scan systems you own or are authorized to assess.
- **Historical log analysis:** accepts Apache combined access logs or AVS pipe-separated activity logs up to 4 MB and groups activity into five-minute windows. It does not accept arbitrary public dataset formats. Its controlled holdout results do not establish performance on real production traffic.
- **HTTP request classification API:** `POST /api/analyze-requests` accepts supported CSV, JSONL, or JSON request records. See the platform README for format and model details.

See [the platform README](avs_platform/README.md) for model details and evaluation reports, and [the scanner README](vulnerability_scanner/README.md) for check behavior and limitations.
