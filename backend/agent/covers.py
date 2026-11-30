"""Publishing a cover to the website whose media library holds it.

The site is the admin API of the brand's own website (a Rust service). Publishing is two steps and needs an admin
session:

1. Sign in with an email one-time code. The site emails a six-digit code and the person types it back. The code is
   only ever in that mail, so this step cannot be automated away: ask, then verify what the person received.
2. POST the image bytes to `/api/v1/admin/media/upload?kind=image&name=...` with the session cookie and an `Origin`
   header (the site refuses a session request from another origin). The reply carries the media `id` the site's
   items point their cover at.

The session lives in the client object (`agent.api` keeps one), so one sign-in serves many uploads until it expires
or the site stops accepting it — a 401/403 means "sign in again", which `signed_in()` reports as False from then on.
No password is ever stored or sent.

    site = Site()
    site.request_code("someone@example.com")   # the site mails a code
    site.verify_code("someone@example.com", "123456")
    site.upload_image(Path("cover.png"))       # {"id": "...", ...}
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import httpx

SITE = "https://mehrkarkal.com"
TIMEOUT = 60.0


class SiteError(RuntimeError):
    """A request to the website failed; the message is written for the user to read."""


class Site:
    """One person's session with the website. Reuse it so the code is asked for once for many uploads."""

    def __init__(self, site: str = SITE, *, timeout: float = TIMEOUT, transport: Optional[httpx.BaseTransport] = None):
        self.site = str(site or SITE).rstrip("/")
        self.origin = self.site
        self.timeout = timeout
        self._transport = transport          # tests point this at a local server
        self._client: Optional[httpx.Client] = None
        self._signed_in = False

    # ── the session ───────────────────────────────────────────────────────────────────────────────────
    def client(self) -> httpx.Client:
        """The HTTP client that holds the cookies, made on first use so nothing is opened by importing this module."""
        if self._client is None:
            self._client = httpx.Client(base_url=self.site, timeout=self.timeout, transport=self._transport,
                                        follow_redirects=True,
                                        headers={"Origin": self.origin, "User-Agent": "VideoStudio/Cover"})
        return self._client

    def signed_in(self) -> bool:
        """Whether a code was verified in this session and the site has not refused it since."""
        return self._signed_in

    def forget(self) -> None:
        """Drop the session: the next upload asks for a new code."""
        self._signed_in = False
        if self._client is not None:
            self._client.cookies.clear()

    # ── sign-in ───────────────────────────────────────────────────────────────────────────────────────
    def request_code(self, email: str) -> Dict[str, Any]:
        """Ask the site to email a sign-in code. Returns its reply (it may say how long before another try)."""
        who = str(email or "").strip()
        if "@" not in who:
            raise SiteError("Write the email address the site knows.")
        return self._json("POST", "/api/v1/auth/otp/request", {"email": who})

    def verify_code(self, email: str, code: str) -> Dict[str, Any]:
        """Check the code from the mail; on success the session cookie is kept for the uploads that follow."""
        who, pin = str(email or "").strip(), str(code or "").strip()
        if "@" not in who or not pin:
            raise SiteError("Write the email address and the code from the mail.")
        out = self._json("POST", "/api/v1/auth/otp/verify", {"email": who, "code": pin})
        self._signed_in = True
        return out

    # ── upload ───────────────────────────────────────────────────────────────────────────────────────
    def upload_image(self, path: Path, name: Optional[str] = None) -> Dict[str, Any]:
        """Upload one image file as site media. Returns the site's reply, which carries the new `id`."""
        if not self._signed_in:
            raise SiteError("Sign in to the website first.")
        path = Path(path)
        if not path.is_file() or path.stat().st_size == 0:
            raise SiteError("There is no cover to upload.")
        body = path.read_bytes()
        try:
            r = self.client().post("/api/v1/admin/media/upload", params={"kind": "image", "name": name or path.name},
                                   content=body, headers={"Content-Type": "application/octet-stream"})
        except httpx.HTTPError as exc:
            raise SiteError(f"Could not reach the website: {exc}") from exc
        if r.status_code in (401, 403):
            self.forget()                    # the session expired or was refused: ask for a new code
            raise SiteError(_detail(r) or "The website did not accept the session. Sign in again.")
        if r.status_code >= 400:
            raise SiteError(_detail(r) or f"Upload failed ({r.status_code}).")
        data = _body(r)
        if not data.get("id"):
            raise SiteError("The website did not return a media id.")
        return data

    # ── plumbing ─────────────────────────────────────────────────────────────────────────────────────
    def _json(self, method: str, path: str, body: Dict[str, Any]) -> Dict[str, Any]:
        """One JSON request; every failure becomes a `SiteError` the page can show as it is."""
        try:
            r = self.client().request(method, path, json=body)
        except httpx.HTTPError as exc:
            raise SiteError(f"Could not reach the website: {exc}") from exc
        if r.status_code >= 400:
            raise SiteError(_detail(r) or f"The website refused the request ({r.status_code}).")
        return _body(r)


def _body(r: httpx.Response) -> Dict[str, Any]:
    """The reply as a dict; an empty body is `{}` so a caller can look for the fields it needs."""
    try:
        data = r.json()
    except ValueError:
        return {}
    return data if isinstance(data, dict) else {"data": data}


def _detail(r: httpx.Response) -> str:
    """The site's own error message: `{"error": {"message": ...}}`, `{"detail": ...}` or `{"message": ...}`."""
    data = _body(r)
    err = data.get("error")
    if isinstance(err, dict) and err.get("message"):
        return str(err["message"])
    for key in ("detail", "message", "error"):
        if isinstance(data.get(key), str) and data[key]:
            return str(data[key])
    return ""
