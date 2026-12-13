"""Direct Adzuna API diagnostic; bypasses LangGraph, cache, and LLMs.

Run from the project root:
    uv run python scripts/test_adzuna.py

Optional overrides:
    uv run python scripts/test_adzuna.py --role "Data Analyst" --location Bengaluru \
        --country IN --query "Data Analyst Mid-level SQL Python dashboarding"
"""

from __future__ import annotations

import argparse
import sys
from typing import Any

import httpx

from app.config import get_settings


def _safe_error(response: httpx.Response, secrets: tuple[str, ...]) -> str:
    try:
        data = response.json()
    except ValueError:
        data = {}
    error: Any = data.get("error", data) if isinstance(data, dict) else data
    if isinstance(error, dict):
        message = str(error.get("message") or error.get("description") or error)
    else:
        message = str(error or response.reason_phrase)
    for secret in secrets:
        if secret:
            message = message.replace(secret, "[redacted]")
    return " ".join(message.split())[:300]


def _run_query(
    client: httpx.Client,
    *,
    country: str,
    app_id: str,
    app_key: str,
    query: str,
    location: str,
    results_per_page: int,
) -> bool:
    url = f"https://api.adzuna.com/v1/api/jobs/{country}/search/1"
    params = {
        "app_id": app_id,
        "app_key": app_key,
        "what": query,
        "where": location,
        "results_per_page": results_per_page,
    }
    print(f"\nQuery: {query!r} | location: {location or '(not specified)'} | country: {country.upper()}")
    try:
        response = client.get(url, params=params)
    except httpx.TimeoutException:
        print("Result: request timed out")
        return False
    except httpx.HTTPError as exc:
        print(f"Result: network error ({type(exc).__name__})")
        return False

    print(f"HTTP status: {response.status_code}")
    if response.is_error:
        print("API error:", _safe_error(response, (app_id, app_key)))
        return False

    try:
        payload = response.json()
    except ValueError:
        print("Result: HTTP 200 but response was not valid JSON")
        return False
    if not isinstance(payload, dict):
        print("Result: HTTP 200 but response was not a JSON object")
        return False

    results = payload.get("results")
    if not isinstance(results, list):
        print("Result: HTTP 200 but `results` was missing or not a list")
        return False

    print(f"Jobs on this page: {len(results)} | API total count: {payload.get('count', 'not provided')}")
    for index, job in enumerate(results[:5], start=1):
        if not isinstance(job, dict):
            continue
        company = job.get("company") or {}
        place = job.get("location") or {}
        company_name = company.get("display_name") if isinstance(company, dict) else company
        location_name = place.get("display_name") if isinstance(place, dict) else place
        print(f"  {index}. {job.get('title', 'Untitled role')} | {company_name or 'Unknown employer'} | {location_name or 'Unknown location'}")

    if results:
        print("Result: Adzuna API works and returned jobs for this query.")
    else:
        print("Result: API works, but this query returned no jobs on page 1.")
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description="Test Adzuna credentials and search matching directly.")
    parser.add_argument("--role", default="Data Analyst", help="Role title used for the broader comparison query")
    parser.add_argument("--location", default="Bengaluru", help="Adzuna location filter")
    parser.add_argument("--country", default="IN", help="Two-letter Adzuna country code")
    parser.add_argument(
        "--query",
        default="Data Analyst Mid-level Focus on SQL, Python, and dashboarding",
        help="The detailed query to compare with the role-only search",
    )
    parser.add_argument("--results-per-page", type=int, default=10, choices=range(1, 51))
    args = parser.parse_args()

    settings = get_settings()
    if not settings.adzuna_app_id or not settings.adzuna_app_key:
        print("Missing ADZUNA_APP_ID or ADZUNA_APP_KEY in .env.")
        return 2
    app_id = settings.adzuna_app_id.get_secret_value().strip()
    app_key = settings.adzuna_app_key.get_secret_value().strip()
    if not app_id or not app_key:
        print("ADZUNA_APP_ID or ADZUNA_APP_KEY is empty in .env.")
        return 2

    country = args.country.strip().lower()
    if len(country) != 2 or not country.isalpha():
        print("--country must be a two-letter code, such as IN or US.")
        return 2

    timeout = httpx.Timeout(settings.request_timeout_seconds)
    with httpx.Client(timeout=timeout, follow_redirects=True) as client:
        detailed_ok = _run_query(
            client,
            country=country,
            app_id=app_id,
            app_key=app_key,
            query=args.query.strip(),
            location=args.location.strip(),
            results_per_page=args.results_per_page,
        )
        broad_ok = _run_query(
            client,
            country=country,
            app_id=app_id,
            app_key=app_key,
            query=args.role.strip(),
            location=args.location.strip(),
            results_per_page=args.results_per_page,
        )

    if detailed_ok and broad_ok:
        return 0
    if detailed_ok or broad_ok:
        print("\nDiagnosis: credentials/endpoint work for at least one query; compare the detailed and role-only matches above.")
        return 1
    print("\nDiagnosis: neither query succeeded. Check the HTTP status and API message above for credentials, quota, or network issues.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
