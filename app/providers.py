import hashlib
import html
import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Any
from urllib.parse import urlparse

import httpx

from app.cache import ContentCache
from app.config import Settings
from app.schemas import Posting, ScoutRequest


class ProviderError(RuntimeError):
    """Raised for a job API failure that prevents a usable search result."""


def himalayas_eligible(request: ScoutRequest) -> bool:
    """Use Himalayas except onsite-only or worldwide fallbacks for local scopes."""
    if not request.include_himalayas or request.work_mode == "onsite":
        return False
    if request.location and not request.country_code:
        return False
    return True


def _as_float(value: Any) -> float | None:
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _clean_text(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, dict):
        value = value.get("display_name") or value.get("name") or value.get("label")
    if isinstance(value, list):
        value = ", ".join(str(item) for item in value)
    text = " ".join(str(value).split())
    return text or None


def _clean_description(value: Any) -> str | None:
    text = _clean_text(value)
    if not text:
        return None
    text = html.unescape(re.sub(r"<[^>]+>", " ", text))
    return " ".join(text.split())[:1800]


def _valid_expiry(value: Any) -> bool:
    """Drop expired Himalayas posts when the API includes an expiry timestamp."""
    if value is None:
        return True
    try:
        timestamp = float(value)
        if timestamp > 10_000_000_000:
            timestamp /= 1000
        return timestamp >= datetime.now(timezone.utc).timestamp()
    except (TypeError, ValueError):
        return True


class JobProviders:
    def __init__(self, settings: Settings, cache: ContentCache):
        self.settings = settings
        self.cache = cache

    def search(self, request: ScoutRequest, query: str) -> tuple[list[Posting], list[str], list[str]]:
        errors: list[str] = []
        adzuna_ready = bool(
            self.settings.adzuna_app_id
            and self.settings.adzuna_app_key
            and self.settings.adzuna_app_id.get_secret_value().strip()
            and self.settings.adzuna_app_key.get_secret_value().strip()
        )
        tasks: dict[str, Any] = {}
        if adzuna_ready:
            tasks["Adzuna"] = (self._search_adzuna, request, query)
        else:
            errors.append("Adzuna: set ADZUNA_APP_ID and ADZUNA_APP_KEY to enable this source.")
        if himalayas_eligible(request):
            tasks["Himalayas"] = (self._search_himalayas, request, query)

        provider_results: dict[str, list[Posting]] = {}
        used: list[str] = []
        with ThreadPoolExecutor(max_workers=max(1, len(tasks))) as executor:
            futures = {
                name: executor.submit(function, *args)
                for name, (function, *args) in tasks.items()
            }
            for name, future in futures.items():
                try:
                    provider_results[name] = future.result()
                    used.append(name)
                except Exception as exc:
                    errors.append(f"{name}: {exc}")
        # Interleave sources so the first provider cannot consume the whole combined cap.
        combined: list[Posting] = []
        deduplicated: set[str] = set()
        for index in range(self.settings.max_postings):
            for source in used:
                source_results = provider_results.get(source, [])
                if index < len(source_results):
                    posting = source_results[index]
                    if posting.posting_id not in deduplicated:
                        deduplicated.add(posting.posting_id)
                        combined.append(posting)
                        if len(combined) >= self.settings.max_postings:
                            return combined, used, errors
        return combined, used, errors

    def search_adzuna(self, request: ScoutRequest, query: str) -> list[Posting]:
        """Fetch normalized postings from the Adzuna API."""
        if not (
            self.settings.adzuna_app_id
            and self.settings.adzuna_app_key
            and self.settings.adzuna_app_id.get_secret_value().strip()
            and self.settings.adzuna_app_key.get_secret_value().strip()
        ):
            raise ProviderError("ADZUNA_APP_ID and ADZUNA_APP_KEY are not configured")
        return self._search_adzuna(request, query)

    def search_himalayas(self, request: ScoutRequest, query: str) -> list[Posting]:
        """Fetch normalized remote postings from the Himalayas API."""
        return self._search_himalayas(request, query)

    def _cached(self, source: str, params: dict[str, Any], fetch: Any) -> list[dict[str, Any]]:
        key = self.cache.make_key(source, params)
        cached = self.cache.get(key)
        if cached is not None:
            return cached
        result = fetch()
        self.cache.set(key, result)
        return result

    def _search_adzuna(self, request: ScoutRequest, query: str) -> list[Posting]:
        app_id = self.settings.adzuna_app_id.get_secret_value()  # type: ignore[union-attr]
        app_key = self.settings.adzuna_app_key.get_secret_value()  # type: ignore[union-attr]
        country = request.country_code.lower() if request.country_code else self.settings.adzuna_country
        params = {
            "what": query,
            "where": request.location or "",
            "country": country,
            "page_size": self.settings.adzuna_results_per_page,
        }

        def fetch() -> list[dict[str, Any]]:
            data: list[dict[str, Any]] = []
            per_page = self.settings.adzuna_results_per_page
            max_pages = max(1, (self.settings.max_postings + per_page - 1) // per_page)
            for page in range(1, max_pages + 1):
                url = f"https://api.adzuna.com/v1/api/jobs/{country}/search/{page}"
                response = self._request(
                    "GET",
                    url,
                    params={
                        "app_id": app_id,
                        "app_key": app_key,
                        "what": query,
                        "where": request.location or "",
                        "results_per_page": per_page,
                    },
                )
                page_data = response.json().get("results", [])
                data.extend(page_data)
                if len(page_data) < per_page or len(data) >= self.settings.max_postings:
                    break
            return data[: self.settings.max_postings]

        raw = self._cached("adzuna", params, fetch)
        return [self._normalize_adzuna(item, country) for item in raw]

    def _normalize_adzuna(self, item: dict[str, Any], country: str) -> Posting:
        company = _clean_text(item.get("company"))
        location = _clean_text(item.get("location"))
        category = item.get("category") or {}
        url = item.get("redirect_url")
        stable_id = str(item.get("id") or url or repr(item))
        return Posting(
            posting_id=f"adzuna:{stable_id}",
            source="Adzuna",
            title=_clean_text(item.get("title")) or "Untitled role",
            company=company,
            location=location,
            description=_clean_description(item.get("description")),
            salary_min=_as_float(item.get("salary_min")),
            salary_max=_as_float(item.get("salary_max")),
            salary_currency=_currency_for_country(country),
            # Adzuna's salary_is_predicted describes estimate provenance, not its
            # pay period. Keep the period unknown rather than relabeling it annual.
            salary_period=None,
            created_at=_clean_text(item.get("created")),
            employment_type=_clean_text(item.get("contract_type")),
            url=url,
            skills=[str(category.get("label"))] if category.get("label") else [],
        )

    def _search_himalayas(self, request: ScoutRequest, query: str) -> list[Posting]:
        country = request.country_code.upper() if request.country_code else None
        params: dict[str, Any] = {"q": query, "country": country, "remote": True}

        def fetch() -> list[dict[str, Any]]:
            headers = {}
            if self.settings.himalayas_api_key:
                headers["Authorization"] = f"Bearer {self.settings.himalayas_api_key.get_secret_value()}"
            jobs: list[dict[str, Any]] = []
            max_pages = max(1, (self.settings.max_postings + 19) // 20)
            for page in range(1, max_pages + 1):
                search_params: dict[str, Any] = {"q": query, "sort": "relevant", "page": page}
                if country:
                    search_params["country"] = country
                else:
                    search_params["worldwide"] = "true"
                response = self._request(
                    "GET",
                    "https://himalayas.app/jobs/api/search",
                    params=search_params,
                    headers=headers,
                )
                page_jobs = response.json().get("jobs", [])
                jobs.extend(job for job in page_jobs if _valid_expiry(job.get("expiryDate")))
                if len(page_jobs) < 20 or len(jobs) >= self.settings.max_postings:
                    break
            unique: dict[str, dict[str, Any]] = {}
            for job in jobs:
                unique.setdefault(str(job.get("guid") or job.get("applicationLink") or job.get("title")), job)
            return list(unique.values())[: self.settings.max_postings]

        raw = [job for job in self._cached("himalayas", params, fetch) if _valid_expiry(job.get("expiryDate"))]
        return [self._normalize_himalayas(item) for item in raw]

    def _normalize_himalayas(self, item: dict[str, Any]) -> Posting:
        guid = str(item.get("guid") or item.get("applicationLink") or item.get("slug") or item.get("title"))
        description = _clean_description(item.get("excerpt")) or _clean_description(item.get("description"))
        created = item.get("pubDate")
        if isinstance(created, (int, float)):
            created = datetime.fromtimestamp(created, tz=timezone.utc).isoformat()
        title = _clean_text(item.get("title")) or "Untitled role"
        link = item.get("applicationLink") or item.get("guid")
        if link:
            parsed = urlparse(str(link))
            if parsed.netloc == "himalayas.app" and "/companies/" in parsed.path:
                link = f"https://himalayas.app{parsed.path}?utm_source=api"
        return Posting(
            posting_id=f"himalayas:{hashlib.sha256(guid.encode()).hexdigest()[:20]}",
            source="Himalayas",
            title=title,
            company=_clean_text(item.get("companyName")),
            location=_clean_text(item.get("locationRestrictions")) or "Remote",
            description=description,
            salary_min=_as_float(item.get("minSalary")),
            salary_max=_as_float(item.get("maxSalary")),
            salary_currency=_clean_text(item.get("currency")),
            salary_period=_clean_text(item.get("salaryPeriod")) or "annual",
            created_at=str(created) if created else None,
            employment_type=_clean_text(item.get("employmentType")),
            url=link,
            skills=[str(value) for value in item.get("categories", []) if value],
        )

    def _request(self, method: str, url: str, **kwargs: Any) -> httpx.Response:
        for attempt in range(3):
            try:
                with httpx.Client(timeout=self.settings.request_timeout_seconds) as client:
                    response = client.request(method, url, **kwargs)
                if response.status_code == 429 or response.status_code >= 500:
                    if attempt < 2:
                        retry_after = response.headers.get("Retry-After")
                        delay = min(float(retry_after), 3.0) if retry_after and retry_after.isdigit() else 0.5 * (attempt + 1)
                        time.sleep(delay)
                        continue
                if response.status_code >= 400:
                    raise ProviderError(f"provider returned HTTP {response.status_code}")
                return response
            except httpx.HTTPError:
                if attempt < 2:
                    time.sleep(0.5 * (attempt + 1))
        raise ProviderError("request failed after retries; check provider credentials, quota, and availability")


def _currency_for_country(country: str) -> str | None:
    currencies = {"in": "INR", "us": "USD", "gb": "GBP", "ca": "CAD", "au": "AUD", "de": "EUR"}
    return currencies.get(country.lower())

