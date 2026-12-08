"""
Databricks App boilerplate:
- Serves a small Flask API
- Reads/writes to Lakebase (Databricks-managed Postgres) via lakebase.py
- Pulls data from the Massive API via massive_client.py and syncs it into Lakebase

Run locally:
    python app.py
Deploy as a Databricks App using app.yaml.
"""

import logging
import os
import re

import requests
from databricks.sdk import WorkspaceClient
from flask import Flask, jsonify, render_template, request

import lakebase
from massive_client import MassiveClient

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("massive-app")

app = Flask(__name__)
_w = WorkspaceClient()

TABLE_NAME = os.environ.get("MASSIVE_TABLE_NAME", "massive_records")
WATCHLIST_TABLE_NAME = os.environ.get("WATCHLIST_TABLE_NAME", "beautywatchlist")
NEWS_TABLE_NAME = os.environ.get("NEWS_TABLE_NAME", "beauty_ticker_news_documents")
# Pre-computed chunk vectors written by notebooks/ingest_ticker_news_embeddings
CHUNK_EMBEDDINGS_TABLE_NAME = os.environ.get(
    "CHUNK_EMBEDDINGS_TABLE_NAME", "beauty_ticker_news_chunk_embeddings"
)
# Must match the model the ingestion notebook used so query vectors are
# comparable with the stored ones (all-MiniLM-L6-v2 -> 384 dims).
EMBEDDING_MODEL_NAME = os.environ.get(
    "EMBEDDING_MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2"
)

# Tickers to fetch news for by default (comma-separated), e.g. "AAPL,MSFT,GOOGL"
DEFAULT_NEWS_TICKERS = [
    t.strip().upper()
    for t in os.environ.get("NEWS_TICKERS", "AAPL,MSFT,GOOGL,AMZN,TSLA").split(",")
    if t.strip()
]

# Basic stock ticker shape check: 1-10 uppercase letters, with an optional
# ".X" or ".XX" share-class suffix (e.g. "BRK.B"). This rejects obviously
# malformed input before we even call the Massive API.
_TICKER_RE = re.compile(r"^[A-Z]{1,10}(\.[A-Z]{1,2})?$")

# Sally Beauty product page URLs, e.g.
# https://www.sallybeauty.com/skin-care/sunscreen/.../SBS-123456.html
# The BrightData scraper only accepts product page URLs from this site.
_PRODUCT_URL_RE = re.compile(r"^https?://(www\.)?sallybeauty\.com/\S+$", re.IGNORECASE)

# Sally Beauty scraper output field names vary per site - try the common ones
# for each piece of data we want to store.
_PRODUCT_FIELD_KEYS = {
    "product": ("title", "name", "product_title", "product_name"),
    "brand": ("brand", "brand_name", "manufacturer"),
    "latest_price": ("initial_price", "price", "regular_price", "list_price"),
    "discounted_price": ("discounted_price", "sale_price", "offer_price", "current_price"),
    "availability": ("availability", "availability_status", "in_stock", "stock"),
}


def _extract_product_field(row: dict, field: str):
    """
    Pull a field out of a scraped Sally Beauty product row, trying the column
    names BrightData scrapers commonly use for it. Returns None when absent.
    """
    if not isinstance(row, dict):
        return None
    for key in _PRODUCT_FIELD_KEYS[field]:
        value = row.get(key)
        if value not in (None, ""):
            return value
    return None


def _to_price(value):
    """Coerce a scraped price ('$12.99', '12.99', 12.99) to float, or None."""
    if value is None:
        return None
    try:
        return float(str(value).replace("$", "").replace(",", ""))
    except (TypeError, ValueError):
        return None


def ensure_table():
    """Create the destination table in Lakebase if it doesn't exist yet."""
    lakebase.run_write(
        f"""
        CREATE TABLE IF NOT EXISTS {TABLE_NAME} (
            id TEXT PRIMARY KEY,
            payload JSONB NOT NULL,
            synced_at TIMESTAMPTZ NOT NULL DEFAULT now()
        )
        """
    )


def ensure_watchlist_table():
    """
    Create the watchlist table in Lakebase if it doesn't exist yet, and
    migrate older tables: added columns are optional so both fresh and
    existing tables end up with the same schema (the app owns this table,
    so it can ALTER it).
    """
    lakebase.run_write(
        f"""
        CREATE TABLE IF NOT EXISTS {WATCHLIST_TABLE_NAME} (
            product VARCHAR(255) NOT NULL,
            brand VARCHAR(255),
            email VARCHAR(255) NOT NULL,
            latest_price NUMERIC(10, 2),
            discounted_price NUMERIC(10, 2),
            availability VARCHAR(100),
            product_url TEXT,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            PRIMARY KEY (product, email)
        )
        """
    )
    # Columns added after the first version of this table shipped - safe to
    # run on every request (no-ops when the column already exists).
    for migration in (
        f"ALTER TABLE {WATCHLIST_TABLE_NAME} ADD COLUMN IF NOT EXISTS brand VARCHAR(255)",
        f"ALTER TABLE {WATCHLIST_TABLE_NAME} ADD COLUMN IF NOT EXISTS discounted_price NUMERIC(10, 2)",
        f"ALTER TABLE {WATCHLIST_TABLE_NAME} ADD COLUMN IF NOT EXISTS availability VARCHAR(100)",
        f"ALTER TABLE {WATCHLIST_TABLE_NAME} ADD COLUMN IF NOT EXISTS product_url TEXT",
    ):
        lakebase.run_write(migration)


def ensure_news_table():
    """
    Create the raw ticker-news documents table in Lakebase if it doesn't
    exist yet. This is the RAW document store the Spark notebook
    (notebooks/ingest_ticker_news_embeddings.py) reads from to compute
    vector embeddings into a separate `<NEWS_TABLE_NAME>_embeddings` table.
    """
    lakebase.run_write(
        f"""
        CREATE TABLE IF NOT EXISTS {NEWS_TABLE_NAME} (
            id TEXT PRIMARY KEY,
            ticker TEXT NOT NULL,
            title TEXT NOT NULL,
            description TEXT,
            author TEXT,
            article_url TEXT,
            publisher_name TEXT,
            keywords JSONB,
            sentiment TEXT,
            sentiment_reasoning TEXT,
            published_utc TIMESTAMPTZ,
            payload JSONB NOT NULL,
            synced_at TIMESTAMPTZ NOT NULL DEFAULT now()
        )
        """
    )
    lakebase.run_write(
        f"CREATE INDEX IF NOT EXISTS idx_{NEWS_TABLE_NAME}_ticker "
        f"ON {NEWS_TABLE_NAME} (ticker)"
    )


def _current_user_email() -> str:
    """
    Resolve the current user's email so the watchlist can be personalized.

    Databricks Apps inject the logged-in user's identity via the
    X-Forwarded-Email header on every request. Fall back to the Databricks
    SDK's current_user API for local development where that header isn't set.
    """
    header_email = request.headers.get("X-Forwarded-Email")
    if header_email:
        return header_email
    return _w.current_user.me().user_name


@app.route("/healthz")
def healthz():
    return jsonify({"status": "ok"})


@app.errorhandler(Exception)
def handle_exception(err):
    """Ensure all unhandled errors return JSON (not an HTML error page),
    so the frontend's resp.json() call never chokes on HTML."""
    logger.exception("Unhandled exception while processing request")
    status_code = getattr(err, "code", 500)
    if not isinstance(status_code, int):
        status_code = 500
    return jsonify({"error": str(err)}), status_code


@app.route("/")
def index():
    """Simple UI to submit a list of stock symbols to sync from Massive."""
    return render_template("index.html")


@app.route("/records")
def list_records():
    """Read records already synced into Lakebase."""
    limit = int(request.args.get("limit", 100))
    rows = lakebase.run_query(
        f"SELECT id, payload, synced_at FROM {TABLE_NAME} ORDER BY synced_at DESC LIMIT %s",
        (limit,),
    )
    return jsonify(rows)


@app.route("/sync", methods=["POST"])
def sync_from_massive():
    """
    Pull data from the Massive API (paginated, potentially huge dataset) and
    upsert it into Lakebase in batches.
    """
    ensure_table()
    client = MassiveClient()

    path = request.json.get("path", "/records") if request.is_json else "/records"
    batch_size = int(request.args.get("batch_size", 500))

    batch = []
    total = 0
    for item in client.paginated_get(path):
        batch.append(item)
        if len(batch) >= batch_size:
            total += _upsert_batch(batch)
            batch = []

    if batch:
        total += _upsert_batch(batch)

    return jsonify({"synced": total})


@app.route("/news/sync", methods=["POST"])
def sync_news_from_massive():
    """
    Pull recent news articles for a set of tickers from Massive (ONE API
    call per ticker, via MassiveClient.get_news) and upsert them into the
    ticker_news_documents table in Lakebase.

    Body (optional JSON): {"tickers": ["AAPL", "MSFT"], "limit": 50}
    Defaults to DEFAULT_NEWS_TICKERS when no tickers are supplied.
    """
    ensure_news_table()
    client = MassiveClient()

    body = request.json if request.is_json else {}
    tickers = body.get("tickers") or DEFAULT_NEWS_TICKERS
    tickers = [t.strip().upper() for t in tickers if isinstance(t, str) and t.strip()]
    limit = int(body.get("limit", 50))

    total = 0
    for ticker in tickers:
        if not _TICKER_RE.match(ticker):
            continue
        articles = client.get_news(ticker, limit=limit)
        total += _upsert_news_batch(ticker, articles)

    return jsonify({"synced": total, "tickers": tickers})


_embedding_model = None


def _get_embedding_model():
    """
    Lazily load the sentence-transformers model, once per app process.

    Importing sentence_transformers pulls in torch, which is slow and
    memory-hungry; deferring it until the first /vector-lookup request keeps
    app startup fast for every other route.
    """
    global _embedding_model
    if _embedding_model is None:
        from sentence_transformers import SentenceTransformer

        logger.info("Loading embedding model %s...", EMBEDDING_MODEL_NAME)
        _embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    return _embedding_model


@app.route("/vector-lookup", methods=["POST"])
def vector_lookup():
    """
    Semantic (vector) search over ingested ticker-news article chunks.

    Takes a natural-language prompt, embeds it with the SAME sentence-
    transformers model the ingestion notebook used, finds the most relevant
    document chunks in the `ticker_news_chunk_embeddings` table via pgvector
    cosine distance, and returns the top chunks joined with their parent
    article metadata (title, publisher, URL, publish date).

    Body (JSON): {"prompt": "latest AI spending news", "top_k": 5}
    """
    body = request.json if request.is_json else {}
    prompt = body.get("prompt", "") if isinstance(body, dict) else ""
    prompt = prompt.strip() if isinstance(prompt, str) else ""
    if not prompt:
        return jsonify({"error": "Request body must include a non-empty 'prompt'."}), 400

    try:
        top_k = int(body.get("top_k", 5))
    except (TypeError, ValueError):
        top_k = 5
    top_k = max(1, min(top_k, 25))

    model = _get_embedding_model()
    embedding = model.encode(prompt).tolist()
    # pgvector accepts a string literal like '[0.1,0.2,...]' cast to ::vector.
    vector_literal = "[" + ",".join(repr(float(x)) for x in embedding) + "]"

    # <=> is pgvector's cosine DISTANCE operator (0 = identical direction),
    # so ordering by it ascending gives the most relevant chunks first, and
    # 1 - distance is the familiar cosine SIMILARITY score.
    rows = lakebase.run_query(
        f"""
        SELECT
            c.article_id,
            c.chunk_index,
            c.chunk_text,
            c.ticker,
            n.title,
            n.publisher_name,
            n.article_url,
            n.published_utc,
            1 - (c.embedding <=> %s::vector) AS similarity
        FROM {CHUNK_EMBEDDINGS_TABLE_NAME} c
        LEFT JOIN {NEWS_TABLE_NAME} n ON n.id = c.article_id
        ORDER BY c.embedding <=> %s::vector ASC
        LIMIT %s
        """,
        (vector_literal, vector_literal, top_k),
    )

    return jsonify({"prompt": prompt, "top_k": top_k, "results": rows})


# ---------------------------------------------------------------------------
# Similar-products recommendations via Databricks AI Search.
# The product-catalog index is declared as an app resource (granted to this
# app's service principal with SELECT), and queries run with the app
# principal's own credentials via the databricks-ai-search SDK.
AI_SEARCH_INDEX_NAME = os.environ.get("VECTOR_SEARCH_INDEX", "ticketing.pricing.textindex")

# Matches scoring below this similarity are hidden as "not similar enough" -
# with a small catalog the best remaining match can be an unrelated product
# (e.g. hair color vs nose strips scored ~0.41), which is more confusing
# than helpful. Tune via the MIN_SIMILARITY_SCORE env var if needed.
MIN_SIMILARITY_SCORE = float(os.environ.get("MIN_SIMILARITY_SCORE", "0.5"))

_catalog_index = None


def _get_catalog_index():
    """
    Lazily create the AI Search client and resolve the product-catalog index.

    Cached in a module global so the client and index object are created once
    per app process; the import stays inside the function to keep app
    startup fast for every other route.
    """
    global _catalog_index
    if _catalog_index is None:
        from databricks.ai_search.client import AISearchClient

        host = os.environ["DATABRICKS_HOST"]
        if not host.startswith(("https://", "http://")):
            host = f"https://{host}"
        client = AISearchClient(
            workspace_url=host,
            service_principal_client_id=os.environ["DATABRICKS_CLIENT_ID"],
            service_principal_client_secret=os.environ["DATABRICKS_CLIENT_SECRET"],
        )
        _catalog_index = client.get_index(index_name=AI_SEARCH_INDEX_NAME)
    return _catalog_index


def get_similar_products(product_name: str, top_k: int = 3):
    """
    Find catalog products semantically similar to product_name.

    The index has Databricks-managed embeddings on description_text, so we
    can query with plain text. We over-fetch slightly, drop the product
    itself, keep only the first row per product name (so scraper variant
    URLs don't produce duplicate recommendations), and require each match
    to score at least MIN_SIMILARITY_SCORE.
    """
    results = _get_catalog_index().similarity_search(
        query_text=product_name,
        columns=["product_name", "latest_price", "product_url"],
        num_results=top_k + 5,
    )
    rows = results.get("result", {}).get("data_array", [])
    recommendations = []
    for row in rows:
        name = str(row[0]) if row[0] is not None else ""
        lowered = name.lower()
        if lowered == product_name.lower():
            continue  # the product itself
        # The SDK appends the similarity score after the requested columns.
        score = float(row[3]) if len(row) > 3 and row[3] is not None else 0.0
        if score < MIN_SIMILARITY_SCORE:
            continue  # too dissimilar to count as a recommendation
        if any(r["product_name"].lower() == lowered for r in recommendations):
            continue  # duplicate name from a variant URL - keep the first only
        recommendations.append(
            {
                "product_name": name,
                "latest_price": row[1],
                "product_url": row[2],
                "similarity": round(score, 3),
            }
        )
        if len(recommendations) >= top_k:
            break
    return recommendations


@app.route("/similar-products")
def similar_products():
    """Recommend catalog products similar to a watchlist product."""
    product = request.args.get("product", "").strip()
    if not product:
        return jsonify({"error": "product query parameter is required"}), 400
    try:
        return jsonify(
            {"product": product, "recommendations": get_similar_products(product)}
        )
    except Exception as err:
        logger.exception("Similar-products lookup failed")
        return jsonify({"error": str(err)}), 500


@app.route("/watchlist", methods=["GET"])
def get_watchlist():
    """Return the current user's watchlist symbols, with their last known price."""
    ensure_watchlist_table()
    email = _current_user_email()
    rows = lakebase.run_query(
        f"SELECT product, brand, email, latest_price, discounted_price, availability, product_url, updated_at "
        f"FROM {WATCHLIST_TABLE_NAME} WHERE email = %s ORDER BY product ASC",
        (email,),
    )
    return jsonify(rows)


@app.route("/watchlist", methods=["POST"])
def add_to_watchlist():
    """
    Scrape a single Sally Beauty product page with exactly ONE BrightData
    scraper API call (see MassiveClient.get_product_data), then add/update
    that product on the watchlist in Lakebase.
    """
    ensure_watchlist_table()

    if request.is_json:
        product_url = request.json.get("url", "")
    else:
        product_url = request.form.get("url", "")

    product_url = product_url.strip() if isinstance(product_url, str) else ""

    if not product_url or not _PRODUCT_URL_RE.match(product_url):
        return jsonify({"error": "Invalid URL - enter a Sally Beauty product page URL (sallybeauty.com)"}), 400

    client = MassiveClient()
    try:
        rows = client.get_product_data(product_url)
    except TimeoutError:
        return jsonify({"error": "The scrape took too long - please try again"}), 504
    except requests.HTTPError:
        # The scraper API returned a 4xx - e.g. rejected URL or auth problem.
        return jsonify({"error": "The BrightData API rejected this product URL"}), 400

    row = rows[0] if rows else None
    if not isinstance(row, dict) or row.get("status") in ("error", "failed"):
        return jsonify({"error": "No product data returned for this URL - is it a Sally Beauty product page?"}), 400

    product = _extract_product_field(row, "product")
    if not product:
        return jsonify({"error": "No product data returned for this URL"}), 400

    brand = _extract_product_field(row, "brand")
    availability = _extract_product_field(row, "availability")
    latest_price = _to_price(_extract_product_field(row, "latest_price"))
    discounted_price = _to_price(_extract_product_field(row, "discounted_price"))

    email = _current_user_email()

    lakebase.run_write(
        f"""
        INSERT INTO {WATCHLIST_TABLE_NAME}
            (product, brand, email, latest_price, discounted_price, availability, product_url, updated_at)
        VALUES (%s, %s, %s, %s, %s, %s, %s, now())
        ON CONFLICT (product, email) DO UPDATE
            SET brand = EXCLUDED.brand,
                latest_price = EXCLUDED.latest_price,
                discounted_price = EXCLUDED.discounted_price,
                availability = EXCLUDED.availability,
                product_url = EXCLUDED.product_url,
                updated_at = EXCLUDED.updated_at
        """,
        (product, brand, email, latest_price, discounted_price, availability, product_url),
    )

    return jsonify({
        "product": product,
        "brand": brand,
        "email": email,
        "latest_price": latest_price,
        "discounted_price": discounted_price,
    })


@app.route("/watchlist/<path:product>", methods=["DELETE"])
def delete_from_watchlist(product: str):
    """Remove a single product from the current user's watchlist."""
    ensure_watchlist_table()

    product = product.strip() if isinstance(product, str) else ""
    if not product or len(product) > 255:
        return jsonify({"error": "Invalid product name"}), 400

    email = _current_user_email()
    deleted = lakebase.run_write(
        f"DELETE FROM {WATCHLIST_TABLE_NAME} WHERE product = %s AND email = %s",
        (product, email),
    )

    if not deleted:
        return jsonify({"error": f"{product} is not on your watchlist"}), 404

    return jsonify({"product": product, "email": email, "deleted": True})


def _extract_latest_price(data: dict) -> float | None:
    """Pull the trade price out of the Massive 'previous close' response shape.

    The /v2/aggs/ticker/{symbol}/prev endpoint returns "results" as a LIST
    containing a single aggregate bar (not a dict), e.g.:
        {"status": "OK", "resultsCount": 1, "results": [{"c": 148.845, ...}]}
    Previously this code treated "results" as a dict, so isinstance(results, dict)
    was always False for this endpoint's real shape and the price silently
    resolved to None. Unwrap the list here, and check "status"/"resultsCount"
    so invalid tickers (empty results) are detected instead of "succeeding"
    with a null price.

    Adjust the key lookup here if the real Massive API returns a different
    field name for the traded/close price.
    """
    if not isinstance(data, dict):
        return None
    if data.get("status") not in (None, "OK") or data.get("resultsCount") == 0:
        return None
    results = data.get("results", data)
    if isinstance(results, list):
        results = results[0] if results else None
    if isinstance(results, dict):
        for key in ("c", "p", "price", "last_price", "vw"):
            if key in results:
                return results[key]
    return None


def _upsert_batch(items: list[dict]) -> int:
    """Upsert a batch of Massive API items into Lakebase, one statement per row.

    For very large batches, consider psycopg2.extras.execute_values for
    higher throughput instead of per-row execute calls.
    """
    import json as _json

    count = 0
    with lakebase.get_connection() as conn:
        with conn.cursor() as cur:
            for item in items:
                cur.execute(
                    f"""
                    INSERT INTO {TABLE_NAME} (id, payload, synced_at)
                    VALUES (%s, %s, now())
                    ON CONFLICT (id) DO UPDATE
                        SET payload = EXCLUDED.payload,
                            synced_at = EXCLUDED.synced_at
                    """,
                    (str(item.get("id")), _json.dumps(item)),
                )
                count += 1
            conn.commit()
    return count


def _upsert_news_batch(ticker: str, articles: list[dict]) -> int:
    """Upsert news articles for a single ticker into the news documents table.

    Flattens the top-level "insights" sentiment entry that matches this
    ticker (if present) into its own columns so the Spark notebook can read
    plain text columns instead of parsing JSONB for the common case.
    """
    import json as _json

    count = 0
    with lakebase.get_connection() as conn:
        with conn.cursor() as cur:
            for article in articles:
                sentiment = None
                sentiment_reasoning = None
                for insight in article.get("insights", []) or []:
                    if insight.get("ticker") == ticker:
                        sentiment = insight.get("sentiment")
                        sentiment_reasoning = insight.get("sentiment_reasoning")
                        break

                publisher = article.get("publisher") or {}
                cur.execute(
                    f"""
                    INSERT INTO {NEWS_TABLE_NAME} (
                        id, ticker, title, description, author, article_url,
                        publisher_name, keywords, sentiment, sentiment_reasoning,
                        published_utc, payload, synced_at
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, now())
                    ON CONFLICT (id) DO UPDATE
                        SET ticker = EXCLUDED.ticker,
                            title = EXCLUDED.title,
                            description = EXCLUDED.description,
                            author = EXCLUDED.author,
                            article_url = EXCLUDED.article_url,
                            publisher_name = EXCLUDED.publisher_name,
                            keywords = EXCLUDED.keywords,
                            sentiment = EXCLUDED.sentiment,
                            sentiment_reasoning = EXCLUDED.sentiment_reasoning,
                            published_utc = EXCLUDED.published_utc,
                            payload = EXCLUDED.payload,
                            synced_at = EXCLUDED.synced_at
                    """,
                    (
                        str(article.get("id")),
                        ticker,
                        article.get("title", ""),
                        article.get("description"),
                        article.get("author"),
                        article.get("article_url"),
                        publisher.get("name"),
                        _json.dumps(article.get("keywords", [])),
                        sentiment,
                        sentiment_reasoning,
                        article.get("published_utc"),
                        _json.dumps(article),
                    ),
                )
                count += 1
            conn.commit()
    return count


if __name__ == '__main__':
    host = os.getenv('FLASK_RUN_HOST', '0.0.0.0')
    port = int(os.getenv('FLASK_RUN_PORT', 8000))
    app.run(debug=True, host=host, port=port)
    print(f"Flask app running on http://{host}:{port}")