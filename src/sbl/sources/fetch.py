"""Polite HTTP GET with a disk cache, robots.txt check and per-host spacing."""

import hashlib
import time
from pathlib import Path
from urllib.parse import urlsplit
from urllib.robotparser import RobotFileParser

import httpx

USER_AGENT = "small-beats-large-research/0.1"

RETRY_STATUSES = {429, 503}
MAX_ATTEMPTS = 6
BACKOFF_START_S = 10.0

_sleep = time.sleep  # replaced in tests
_robots: dict[str, RobotFileParser] = {}
_last_request: dict[str, float] = {}


def _wait(host: str, min_interval_s: float) -> None:
    wait = _last_request.get(host, 0.0) + min_interval_s - time.monotonic()
    if wait > 0:
        _sleep(wait)
    _last_request[host] = time.monotonic()


def _retry_after(r: httpx.Response, attempt: int) -> float:
    try:
        return float(r.headers["retry-after"])
    except (KeyError, ValueError):
        return BACKOFF_START_S * 2**attempt


def _allowed(url: str, min_interval_s: float) -> bool:
    parts = urlsplit(url)
    root = f"{parts.scheme}://{parts.netloc}"
    if root not in _robots:
        rp = RobotFileParser()
        _wait(parts.netloc, min_interval_s)
        r = httpx.get(f"{root}/robots.txt", headers={"User-Agent": USER_AGENT}, timeout=30)
        rp.parse(r.text.splitlines() if r.status_code == 200 else [])
        _robots[root] = rp
    return _robots[root].can_fetch(USER_AGENT, url)


def get(url: str, cache_dir: Path, min_interval_s: float = 2.0) -> str:
    """Return the page text, from the cache if present; refuse URLs robots.txt disallows."""
    cache = cache_dir / f"{hashlib.sha1(url.encode()).hexdigest()}.html"
    if cache.exists():
        return cache.read_text(encoding="utf-8")
    if not _allowed(url, min_interval_s):
        raise PermissionError(f"robots.txt disallows {url}")
    for attempt in range(MAX_ATTEMPTS):
        _wait(urlsplit(url).netloc, min_interval_s)
        r = httpx.get(url, headers={"User-Agent": USER_AGENT}, timeout=60, follow_redirects=True)
        if r.status_code not in RETRY_STATUSES or attempt == MAX_ATTEMPTS - 1:
            break
        _sleep(_retry_after(r, attempt))
    r.raise_for_status()
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache.write_text(r.text, encoding="utf-8", newline="\n")
    return r.text
