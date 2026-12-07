"""
Client for the Massive API.

The API key is stored in a Databricks secret scope (see setup_secrets.py) and
resolved at runtime via the Databricks SDK - it is never stored in code, env
files, or app.yaml.
"""

import base64
import os
import time
from typing import Any

import requests
from databricks.sdk import WorkspaceClient

_w = WorkspaceClient()

_SCOPE = os.environ.get("MASSIVE_SECRET_SCOPE", "brightapi")
_KEY = os.environ.get("MASSIVE_SECRET_KEY", "api-key")
_BASE_URL = os.environ.get("MASSIVE_API_BASE_URL", "https://api.brightdata.com")

_DEFAULT_TIMEOUT = 30

# Sally Beauty PDP (product detail page) Web Scraper API dataset id, from the
# BrightData control panel (brightdata.com/cp/scrapers/api/gd_.../pdp/api).
_SALLY_BEAUTY_DATASET_ID = os.environ.get("SALLY_DATASET_ID", "gd_mm7v0ydp14dykg553a")


def _get_api_key() -> str:
    """Fetch and decode the Massive API key from the Databricks secret scope."""
    secret = _w.secrets.get_secret(scope=_SCOPE, key=_KEY)
    return base64.b64decode(secret.value).decode("utf-8")


class MassiveClient:
    """Thin wrapper around the Massive API with auth + retry-friendly session."""

    def __init__(self, base_url: str | None = None, timeout: int = _DEFAULT_TIMEOUT):
        self.base_url = (base_url or _BASE_URL).rstrip("/")
        self.timeout = timeout
        self._session = requests.Session()
        self._session.headers.update(
            {
                "Authorization": f"Bearer {_get_api_key()}",
                "Content-Type": "application/json",
            }
        )

    def get(self, path: str, params: dict[str, Any] | None = None) -> Any:
        resp = self._session.get(f"{self.base_url}{path}", params=params, timeout=self.timeout)
        resp.raise_for_status()
        return resp.json()

    def post(self, path: str, json: dict[str, Any] | None = None) -> Any:
        resp = self._session.post(f"{self.base_url}{path}", json=json, timeout=self.timeout)
        resp.raise_for_status()
        return resp.json()

    def paginated_get(self, path: str, params: dict[str, Any] | None = None, page_size: int = 200):
        """
        Generator that yields items across all pages of a "massive" (large)
        paginated dataset. Assumes a cursor-based API shape:
        {"items": [...], "next_cursor": "..." | null}
        Adjust to match the real Massive API pagination contract.
        """
        cursor = None
        params = dict(params or {})
        params["page_size"] = page_size

        while True:
            if cursor:
                params["cursor"] = cursor
            data = self.get(path, params=params)
            items = data.get("items", [])
            for item in items:
                yield item

            cursor = data.get("next_cursor")
            if not cursor:
                break

    def get_latest_price(self, symbol: str) -> dict:
        """
        Fetch the latest traded price for a single symbol in a SINGLE API
        call (no pagination). Use this instead of paginated_get() whenever
        the caller needs to stay within tight API rate limits (e.g.
        classroom/student accounts), at the cost of only being able to
        request one symbol per request.
        """
        data = self.get(f"/v2/aggs/ticker/{symbol}/prev")
        return data

    def get_news(
        self,
        ticker: str,
        limit: int = 50,
        published_utc_gte: str | None = None,
    ) -> list[dict]:
        """
        Fetch recent news articles for a single ticker in a SINGLE API call
        (GET /v2/reference/news). Returns just the "results" list - each
        item has: id, title, description, author, article_url, publisher,
        tickers, keywords, insights (sentiment), published_utc.

        published_utc_gte: optional ISO date/datetime string to only fetch
        articles published on/after this date (maps to the API's
        "published_utc.gte" filter).
        """
        params: dict[str, Any] = {
            "ticker": ticker,
            "limit": limit,
            "order": "desc",
            "sort": "published_utc",
        }
        if published_utc_gte:
            params["published_utc.gte"] = published_utc_gte

        data = self.get("/v2/reference/news", params=params)
        return data.get("results", [])

    # ------------------------------------------------------------------
    # Sally Beauty product scraper (Web Scraper API / datasets v3)
    # ------------------------------------------------------------------

    def trigger_product_scrape(self, url: str) -> str:
        """
        Start scraping a single Sally Beauty product page and return the
        snapshot_id to poll. The input MUST be a product page URL - the
        scraper rejects anything else (e.g. {"title": ...} is refused with
        "url: Required field").
        """
        resp = self._session.post(
            f"{self.base_url}/datasets/v3/trigger",
            params={
                "dataset_id": _SALLY_BEAUTY_DATASET_ID,
                "type": "url_collection",
                "include_errors": "true",
            },
            json=[{"url": url}],
            timeout=self.timeout,
        )
        resp.raise_for_status()
        return resp.json()["snapshot_id"]

    def get_product_snapshot_status(self, snapshot_id: str) -> str:
        """Snapshot status: 'running' while collecting, 'ready' when done."""
        data = self.get(f"/datasets/v3/progress/{snapshot_id}")
        return data.get("status", "running")

    def get_product_snapshot_data(self, snapshot_id: str) -> list[dict]:
        """Return the scraped rows for a finished snapshot."""
        return self.get(f"/datasets/v3/snapshot/{snapshot_id}", params={"format": "json"})

    def get_product_data(self, url: str, max_wait_seconds: int = 120, poll_seconds: int = 5) -> list[dict]:
        """
        Scrape ONE Sally Beauty product page (exactly ONE BrightData trigger)
        and return the scraped rows. Polls until the snapshot is ready or
        max_wait_seconds elapses (then raises TimeoutError).
        """
        snapshot_id = self.trigger_product_scrape(url)
        deadline = time.monotonic() + max_wait_seconds
        while time.monotonic() < deadline:
            if self.get_product_snapshot_status(snapshot_id) == "ready":
                return self.get_product_snapshot_data(snapshot_id)
            time.sleep(poll_seconds)
        raise TimeoutError(f"snapshot {snapshot_id} not ready after {max_wait_seconds}s")
