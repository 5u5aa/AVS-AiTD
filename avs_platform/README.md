# AVS-AiTD AI integration

This package contains the active Flask dashboard, its HTML template and static stylesheet, and the three analysis paths: legacy activity-log analysis, historical five-minute window analysis, and HTTP request classification. The root-level `app.py` exposes this Flask app to Vercel.

## Vercel deployment

Deploy the repository root on Vercel; see the project [deployment instructions](../README.md#deploy-on-vercel). `app.py` at the repository root imports this package's Flask app, `requirements.txt` supplies runtime dependencies, and `.python-version` selects Python 3.12.5. The template loads `static/dashboard.css` with Flask's static route. Model files under `model_assets/` and the legacy `.pkl` files in this directory are loaded at runtime and must remain available in the deployment bundle. `vercel.json` excludes training scripts, tests, and the scanner's local fixture from the function bundle.

Vercel invokes the Flask application as a Python function, so Gunicorn is not required. Set `AVS_REQUIRE_DEMO_AUTH=1` and `AVS_DEMO_PASSWORD` in Vercel's environment variables to require the dashboard's Basic Auth gate; use username `supervisor`. The gate is disabled unless explicitly enabled. Uploaded files are processed per request and are not persisted by the app.

## Vulnerability scanner: dashboard test mode

The dashboard blocks local and private targets by default. To verify all three scanner checks through the dashboard without using an unreachable public demo, run the bundled fixture and dashboard in two terminals:

1. In terminal one, start the fixture: `cd /Users/khukha/AVS-AiTD/vulnerability_scanner/test_site && python3 app.py`. It listens only on `127.0.0.1:5001`.
2. In terminal two, start the dashboard with the explicit test switch and a separate port: `cd /Users/khukha/AVS-AiTD && AVS_ALLOW_LOCAL_SCANNER_TEST=1 AVS_PLATFORM_PORT=5000 python3 avs_platform/app.py`.
3. Open `http://127.0.0.1:5000` and submit these fixture URLs individually:
   - `http://127.0.0.1:5001/headers` — expected missing-header findings.
   - `http://127.0.0.1:5001/sqli?id=1` — expected SQLi error-indicator finding.
   - `http://127.0.0.1:5001/xss?search=normal` — expected reflected-marker finding.

The test switch defaults off. Even when enabled, it permits only HTTP requests to the exact host and port `127.0.0.1:5001`; other local/private destinations remain blocked. Leave the switch off for normal use. Public targets still need to be reachable from the machine running Flask; a timeout means no vulnerability check was completed.

## Real HTTP request classifier

`POST /api/analyze-requests` accepts a multipart field named `log_file`. It uses the saved SR-BH tuned multi-label model and returns a JSON result for each request. This API expects request records, not the older pipe-separated website activity logs.

Accepted uploads are UTF-8 CSV, JSONL, or a JSON array of objects. Each row or JSON object requires `request_text`; `user_agent_text` is optional. The detector combines those two fields using the same character-level TF-IDF preprocessing used during training. Uploads are limited to 4 MB, 2,000 records, 10,000 characters per request, and 2,000 characters per user agent. The model assets are stored in `model_assets/` and loaded relative to this module.

Example JSONL record:

```json
{"request_text":"GET /search?q=test HTTP/1.1 Host: example.test","user_agent_text":"Mozilla/5.0"}
```

Example response shape:

```json
{"model":"SR-BH tuned multi-label HTTP request classifier","records_analyzed":1,"normal_count":1,"suspicious_count":0,"results":[{"record_number":1,"status":"normal","findings":[]}]}
```

Each finding contains a CAPEC category, model score, and the validation-tuned threshold used for that category. A record is marked suspicious when one or more category scores meet their thresholds. The API does not echo uploaded request text.

## Model evaluation

The saved experiment used a reproducible reservoir sample of 250,000 rows from the prepared SR-BH dataset, with group-aware train, validation, and test splits (149,296 / 49,736 / 50,968). The tuned held-out metrics reproduce from the stored model and test split: micro F1 0.8651, macro F1 0.6012, and Hamming loss 0.0100. The normal-versus-attack confusion matrix (true rows, predicted columns; Normal then Attack) is `[[28325, 1359], [822, 20462]]`, giving 95.72% accuracy, 93.77% precision, 96.14% recall, and 94.94% F1.

Performance varies considerably by attack category. The saved comparison results show weak F1 for several smaller or less separable labels, including Input Data Manipulation, Dictionary-based Password Attack, Protocol Manipulation, HTTP Verb Tampering, and OS Command Injection. Treat each output as a model indicator that needs review; benchmark results do not guarantee performance on different traffic or deployment environments.

## Existing activity-log endpoint

`POST /analyze` remains the earlier binary activity-log analyzer. It accepts the pipe-separated event format used by `testwebsite/logs/` and uses a separate five-feature model in the platform directory. The maintained training script creates a seven-feature model, so these artifacts are not the same training output. As a diagnostic, the platform model scored 32.66% accuracy when applied to the saved 9,707 labeled activity rows using its five available features; this is not a held-out evaluation, but it is not strong evidence for presenting the legacy model as validated. Its two checked log files produced predictions, but those files did not have ground-truth labels. The dashboard now uses `/api/analyze-history` for historical activity analysis. `/api/analyze-requests` remains a separate backend option for request-level classification, and `/analyze` remains the legacy activity detector.

## Historical log threat detector

`POST /api/analyze-history` accepts a multipart `log_file` containing Apache combined access logs or the five-field pipe-separated activity logs generated by `testwebsite/generate_history_dataset_v2.py`. It groups records by source and five-minute time window, then classifies each window. The source address is used only for grouping and is not returned or used as a model feature. Results contain normal/suspicious window counts, model score, provisional Low/Medium/High severity, supporting counts, and recommendations. Upload size follows the Flask 4 MB limit, which stays below Vercel's default function request payload limit.

Severity uses the user-approved provisional bands: Low below 65%, Medium from 65% through 84.9%, and High at 85% or above. The percentage is the Random Forest's averaged suspicious-class score; it is not a calibrated probability of compromise. Recommendations are tied to repeated 401, 403, 404, and 5xx responses and should be reviewed before action.

The model is trained by `testwebsite/train_history_model.py`. It uses the generated labeled activity histories plus only attack windows that match Organization X ground-truth rules. Organization Y is kept out of training for an external check. Unmatched public windows are unlabeled, not assumed normal. The supplied Organization Y rules that identify a WordPress login POST or a CyberPanel login attempt/success are excluded as attack labels because those individual events do not establish malicious behavior.

The baseline saved experiment used a chronological 80/20 split of the generated five-minute windows. On its held-out generated data (438 windows), it scored 99.54% accuracy, 100% suspicious precision, 95.65% suspicious recall, and zero false positives (392 true normal, 44 true suspicious, 2 false negatives). This generated data is controlled and repetitive, so these figures do not establish deployment accuracy.

The active v2 model uses a separate controlled dataset with varied scan paths and normal typo-related 404s; the original generated data and baseline model remain in place. On the v2 chronological holdout (443 windows), it scored 99.77% accuracy, 97.83% suspicious precision, 100% suspicious recall, and one false positive (397 true normal, 45 true suspicious, 1 false positive). It detected all 16 scan windows in that controlled holdout and produced no false alerts across 130 normal windows containing typo-related 404s. This generated data remains controlled and repetitive, so these metrics do not establish deployment accuracy.

On Organization Y, v2 detected 92.49% of 1,505 windows carrying the remaining supplied attack labels. Coverage was 94.12% for file-inclusion labels and 37.21% for directory-scan labels (16 of 43). The baseline had 97.95% file-inclusion coverage and 32.56% directory-scan coverage, so v2 trades some file-inclusion coverage for a modest scan improvement. Directory-scan performance remains limited. The dataset's rule labels are weak labels; the 200,461 other windows are unverified and cannot be counted as true negatives. The 16.08% alert rate across all Organization Y windows is descriptive only, not a false-positive rate. Severity score cutoffs and recommendations are provisional and need calibration against the eventual deployment environment.

The active artifact is `model_assets/history_window_model_v2.joblib`; baseline and v2 reports are in `testwebsite/public_dataset_pipeline/models/history_model_evaluation.json` and `history_model_evaluation_v2.json`. Keep this historical detector separate from `/api/analyze-requests`: that endpoint classifies individual HTTP request text with the SR-BH model, while `/api/analyze-history` analyzes activity over time.

To regenerate the separate v2 controlled data, run `python3 testwebsite/generate_history_dataset_v2.py` from the project root. To retrain v2 with the extracted public data, run `python3 testwebsite/train_history_model.py --generated-data testwebsite/dataset/generated_web_activity_dataset_v2.csv --output-suffix v2`. The script streams public access logs and writes a separate model and evaluation report. To verify the upload API with controlled examples, run `python3 -m unittest discover -s avs_platform -p 'test_history_detector.py' -v` from the project root.
