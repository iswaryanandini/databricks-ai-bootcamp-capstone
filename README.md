# Beauty Product Wishlist — Databricks App

A one-page Databricks App that watches beauty products from sallybeauty.com:

- **Watchlist** — paste a Sally Beauty product URL to add it (one BrightData scrape per add); a nightly job re-scrapes every watched product's price and availability
- **Semantic news search** — type a question; the prompt is embedded and matched (pgvector cosine) against GNews article chunks stored in Lakebase
- **Similar products** — each watchlist row has a *Similar* button that queries a Databricks AI Search index over the product catalog and recommends related products with a match score
- **Price-change alerting** — a Databricks SQL Alert emails you when a watched product's price changes (serverless compute blocks SMTP egress, so the alert replaces app-sent email)

## The UI (one page, minimal scrolling)

`templates/index.html` renders a single screen:

- **Left column** — the *Add to watchlist* form with the watchlist table directly beneath it. The table scrolls internally (max-height ~480px) with sticky column headers.
- **Right column** — the *Semantic news search* card; its results scroll inside their own ~420px pane.
- Below 1000px window width the two columns stack into one.
- Row actions: **Similar** (recommendation modal — only matches ≥ 50% similarity are shown, each labeled with its match %), **News** (news modal), **Remove**.

## Secrets

`setup_secrets.py` is a one-time helper (run from a notebook: `%sh python setup_secrets.py`) that creates the secret scopes/ACLs and prompts for the scraper key and Lakebase URL. It does **not** register app-level resources — see the next section.

| Secret (scope/key) | Used by | Purpose |
| --- | --- | --- |
| `brightapi/api-key` | app + nightly job | BrightData scraper API key (dataset `gd_mm7v0ydp14dykg553a`) |
| `database/lakebase-url` | app | Lakebase Postgres connection URL (native password role) |
| `gnews/api-key` | news ingestion notebook | GNews API key |
| `gmailuser/api-key` | registered on the app | SMTP username |
| `gmail/api-key` | registered on the app | SMTP password |

Lakebase setup is unchanged from the original boilerplate: create a Lakebase instance, enable native password auth, create a password role, and store its `postgresql://...` URL as `database/lakebase-url`.

## App resources (service principal permissions)

App resources are registered at the **app level**, not in `app.yaml` — `apps deploy` does not apply them. The update **replaces the whole list**, so always send every resource:

```bash
databricks apps create-update beauty-app --json '{"update_mask": "resources", "app": {"resources": [<FULL LIST>]}}'
```

Current resources: the four app secrets (READ) plus `vector-search-index` — a `uc_securable` with SELECT on `ticketing.pricing.textindex` — which is what lets `/similar-products` query the AI Search index as the app's service principal (via the `databricks-ai-search` SDK's `AISearchClient`, using the runtime-provided `DATABRICKS_CLIENT_ID` / `DATABRICKS_CLIENT_SECRET`).

## Deploy

The source lives in a Git-backed workspace folder (branch `main`). After code changes:

```bash
databricks apps deploy beauty-app --source-code-path /Workspace/Users/<you>/databricks-ai-bootcamp-capstone-example --output JSON
```

(or open the app in the **Apps** UI and click **Deploy** after pulling the latest code).

## Local development

```bash
pip install -r requirements.txt
python app.py
```

The app resolves its Lakebase connection from the `database/lakebase-url` secret (scope/key names are set as env vars in `app.yaml`), so local runs need those env vars or a Databricks notebook session.

## Files

- `app.py` - Flask app: all endpoints below, including `/similar-products` (AI Search via `databricks-ai-search`)
- `lakebase.py` - Lakebase connection helper (single `LAKEBASE_URL`, psycopg2 + SQLAlchemy)
- `massive_client.py` - scraper API client for the BrightData dataset (`get_latest_price`, `get_news`)
- `setup_secrets.py` - one-time scope/ACL setup (does not register app-level resources)
- `app.yaml` - Databricks App deployment config (command + env vars)
- `templates/index.html` - the one-page UI
- `static/` - logo + background images
- `notebooks/price_drop_monitor.py` - nightly scrape → `price_history` → `product_catalog` (scheduled by job `beauty-price-drop`)
- `notebooks/ingest_ticker_news_embeddings.py` - GNews → documents + pgvector embeddings (manual)
- `requirements.txt` - app dependencies (includes `databricks-ai-search>=0.83`)
- `databricks.yml` + `resources/` - Declarative Automation Bundle config for scheduling notebooks
- `sql/` - helper SQL

## Endpoints

- `GET /healthz` - health check
- `GET /` - the one-page UI
- `GET /records?limit=100` - read synced scrape records from Lakebase
- `POST /sync?batch_size=500` with optional JSON body `{"path": "/records"}` - pull from the scraper API and upsert into Lakebase
- `POST /news/sync` with optional JSON body `{"tickers": [...], "limit": 50}` - pull recent news and upsert into the news documents table
- `POST /vector-lookup` with JSON body `{"prompt": "...", "top_k": 5}` - embed the prompt (sentence-transformers, loaded lazily) and return the most similar news chunks by pgvector cosine distance
- `GET /similar-products?product=<name>` - AI Search recommendations for a product: self-match excluded, variant-URL duplicates collapsed, matches below `MIN_SIMILARITY_SCORE` (default 0.5) hidden, each result carrying its `similarity` score
- `GET /watchlist` / `POST /watchlist` / `DELETE /watchlist/<path:product>` - manage the current user's product watchlist

## Nightly pipeline

1. **09:00 America/New_York** — Job `beauty-price-drop` runs `notebooks/price_drop_monitor.py`: scrapes every watchlisted product via BrightData, logs prices to Unity Catalog `ticketing.pricing.price_history`, and merges the latest prices into `ticketing.pricing.product_catalog`
2. **09:15 America/New_York** — SQL Alert **Beauty Price Change Alert** evaluates price changes and emails the subscriber

### AI Search index (Similar products)

- `ticketing.pricing.textindex` — DELTA_SYNC index over `ticketing.pricing.product_catalog`, **hybrid** retrieval, primary key `product_url`, managed embeddings on `description_text` (model `databricks-qwen3-embedding-0-6b`), hosted on endpoint `beauty_vs_endpoint`
- The index's pipeline is TRIGGERED — run a sync (AI Search UI or `databricks ai-search sync-index`) after `product_catalog` changes so recommendations pick up new rows

### News ingestion (manual)

`notebooks/ingest_ticker_news_embeddings.py` fetches beauty-brand news from GNews (rate-limited for the free tier), stores documents, and computes `sentence-transformers/all-MiniLM-L6-v2` embeddings in Lakebase pgvector tables (`beauty_ticker_news_documents`, `beauty_ticker_news_embeddings`, and `beauty_ticker_news_chunk_embeddings` with `trafilatura`-extracted article chunks). Run it manually when you want fresh news.

## Lakebase Change Data Feed (optional)

Lakebase CDF can stream row-level changes from the Postgres tables into Unity Catalog Delta tables (paid accounts only): set `REPLICA IDENTITY FULL` on the tables you want (e.g. `beautywatchlist`, `massive_records`), then start CDF from the Lakebase UI. Each tracked table lands as `lb_<table>_history` in Unity Catalog, updated roughly every 15s. Disabling CDF is lossy — re-enabling triggers a full resync.

## Notes & known limitations

- `product_catalog.latest_price` currently keeps the lowest observed price (MIN), not the most recent one
- The catalog behind Similar products is tiny (3 distinct products; one has 8 scraper variant URLs) — the 50% similarity floor hides weak matches, so expect "No similar products found" until more products are watched
- `databricks.yml` still has a placeholder workspace host — `bundle validate` fails until it's set
- Some `sql/` helpers still reference the old `ticker_news_*` table names
