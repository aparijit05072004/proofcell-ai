# Deployment

| Option | Use it for | What runs |
|---|---|---|
| GitHub Pages | [public project site](https://aparijit05072004.github.io/proofcell-ai/), no server | static files from `site/` |
| Local | development | `proofcell serve` and `proofcell ui` |
| Docker Compose | one machine, real data | API and dashboard containers, optional Ollama |
| Hugging Face Spaces | public portfolio demo (free CPU tier) | one self-contained container with generated data |

CI builds the application image on every push and smoke-tests the Compose stack: health, sign-in, a protected route with
and without a token, and the dashboard.

## Project site

`site/` is plain HTML, CSS and JavaScript without a build step. The rules, the trained model, its explanations and keyword search run
in the visitor's browser. Scans and written answers are recorded results.

- A push that changes `site/` publishes it (workflow **pages**), after `node site/engine.test.mjs` has passed.
- After a change to the rules, the model or a report, run `proofcell site` (about 3 minutes) and commit the new files.
- `proofcell site --parity data/interim/site_parity.json` followed by `node site/engine.test.mjs data/interim/site_parity.json`
  compares the browser engine with Python on all 500 cases.
- `tests/unit/test_site.py` fails if a number on the site differs from the committed reports.

## Docker Compose

```bash
cp .env.example .env        # set PROOFCELL_API__JWT_SECRET; API keys are optional
docker compose up --build   # API on http://localhost:8000/docs, dashboard on http://localhost:8501
docker compose exec api proofcell user add you@example.com --role auditor
docker compose exec api proofcell user add colleague@example.com --role reviewer
```

`data/` and `models/` are mounted from the project folder, so run the pipeline once first (see the README). Without an
API key, start a local model with `docker compose --profile local-llm up` and
`docker compose exec ollama ollama pull qwen2.5:1.5b`. To use an Ollama that already runs on the host, set
`OLLAMA_URL=http://host.docker.internal:11434`.

On a machine with 16 GB of memory or more, pull `qwen2.5:7b` instead and set
`PROOFCELL_LLM__ROLES__REASON='["ollama:qwen2.5:7b"]'`. On development questions it was right almost twice as often as the
1.5B model, and it is the only measured local writer whose answers can pass the release threshold.

Both ports are bound to localhost. Put a TLS reverse proxy in front before anyone else connects, and set
`PROOFCELL_APP_ENV=production`, which refuses to start without a proper JWT secret.

## Hugging Face Spaces

These steps need your own accounts, so they are not automated further:

1. Create a Space with the **Docker** SDK and the free CPU hardware.
2. In the Space settings add these secrets: `DEMO_PASSWORD` (10 or more characters) and `PROOFCELL_API__JWT_SECRET`; optionally
   `PROOFCELL_GEMINI_API_KEY` or `PROOFCELL_GROQ_API_KEY`. Without a key, case audits work fully and free questions abstain.
3. In the GitHub repository add the secret `HF_TOKEN` (a token with write access to that Space only) and the variable
   `HF_SPACE` (`owner/space-name`).
4. Run the workflow **demo-image**. It builds the demo image, audits the anchor case inside it, and only then uploads.

Sign in as `auditor@demo.example` or `reviewer@demo.example` with your `DEMO_PASSWORD`. Two accounts are needed because the
person who ran an audit cannot approve it. Storage on the free tier is temporary: accounts are recreated at start, uploads
and audits are lost.

## Oracle Cloud Always Free or any VM

Use the Compose setup. For PostgreSQL set `PROOFCELL_SQLITE_URL` to a `postgresql+psycopg://` URL, install `psycopg`, and run
`alembic upgrade head`. The triggers that make the audit log append-only are written for SQLite; on PostgreSQL revoke `UPDATE` and
`DELETE` on `audit_events` from the application role instead. The hash chain works on both. This variant is documented but has
not been tested.

## Backup and rollback

- **State:** `data/proofcell.db` (users, audits, event log), `data/uploads/` (originals) and `data/vector_db/` (can be rebuilt).
- **Code and prompts:** check out an earlier Git tag. Prompts are versioned in `configs/prompts.yaml`, and each answer records its version.
- **Data and models:** `dvc checkout` after the Git checkout.
- **Drift:** `/api/v1/monitoring/summary` reports `ALERT` when the average top-1 similarity of the last 50 audits falls more than 15%
  below the 50 before them.
