# AVS-AiTD

AVS-AiTD combines low-impact website checks with log-based threat analysis in a Flask dashboard.

## Run online for a supervisor demonstration

GitHub stores the source code; it does not run this Flask application. This project is prepared for a Render web service using the root `render.yaml` Blueprint. Connect the GitHub repository to Render and create the Blueprint. During setup, provide a strong value for `AVS_DEMO_PASSWORD`. The dashboard asks for username `supervisor` and that password. Share it with the intended reviewer over a separate channel.

The Render configuration installs the pinned packages in `requirements.txt`, starts the app with Gunicorn, uses `/healthz` for its health check, disables the localhost scanner test switch, and requires demo authentication. Uploaded logs are processed for the request and are not saved to the server. Reports can be downloaded from the browser.

The model artifacts in `avs_platform/model_assets/` and the legacy artifacts in `avs_platform/` are required at runtime and must remain in the repository. `.gitignore` excludes the downloaded dataset collection, local logs, caches, and secrets; the project currently contains roughly 808 MB of downloaded datasets that are not needed for deploying the trained models.

The historical-analysis form accepts Apache combined access logs or AVS pipe-separated activity logs up to 8 MB. It does not accept arbitrary public dataset formats. A real Apache access log from a website you are authorized to administer can be uploaded from any device, but evaluation performance on real production traffic has not been established by the controlled holdout metrics.

The scanner sends a small number of requests to a URL submitted by an authenticated user. Scan only sites you own or have permission to assess. SQLi and XSS checks require a query parameter already present in the URL; these checks do not crawl pages or submit forms. The scanner blocks local/private destinations and follows at most three redirects after revalidating each destination.

Free Render services may sleep after inactivity and take about a minute to wake. Uploaded files and generated reports are not retained on the server after the request; download reports before leaving the page.

See [the platform README](avs_platform/README.md) for model evaluation details and [the scanner README](vulnerability_scanner/README.md) for scanner behavior and the local fixture test.
