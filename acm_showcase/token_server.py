"""An API and its OAuth 2.0 token endpoint, on one application.

The token endpoint implements the refresh token grant with rotation and reuse
detection (RFC 9700, section 4.14.2): each refresh token works once, and using
one a second time revokes the whole grant. A client that refreshes twice in
parallel, or loses an answer, is therefore locked out rather than merely slow.
"""

import asyncio

import aiohttp
from aiohttp import web
from aiohttp_client_middlewares import BearerToken


class TokenServer:
    """Accepts the newest access token only.

    ``lifetime`` is reported as ``expires_in``, whatever its type, and the
    access token really stops working once that many seconds have passed.
    """

    def __init__(self, *, lifetime: object = 3600, delay: float = 0.0) -> None:
        self.lifetime = lifetime
        self.delay = delay
        self.outage = False
        self.grant_revoked = False
        self.refreshes = 0
        self.rejections = 0
        self.token_requests = 0
        # (path, Authorization header, body length) of each API request.
        self.requests: list[tuple[str, str | None, int]] = []
        self._access_token: str | None = None
        self._expires_at = 0.0
        self._refresh_token = "refresh-0"

    def app(self) -> web.Application:
        app = web.Application(client_max_size=64 * 1024 * 1024)
        app.router.add_post("/token", self._token)
        app.router.add_get("/ws", self._websocket)
        app.router.add_route("*", "/{tail:.*}", self._api)
        return app

    def revoke_access_token(self) -> None:
        """Drop the access token before its expiry, as a key rotation would."""
        self._access_token = None

    async def _token(self, request: web.Request) -> web.Response:
        self.token_requests += 1
        form = await request.post()
        await asyncio.sleep(self.delay)
        if self.outage:
            return web.json_response({"error": "temporarily_unavailable"}, status=503)
        if self.grant_revoked or form.get("refresh_token") != self._refresh_token:
            self.grant_revoked = True
            return web.json_response({"error": "invalid_grant"}, status=400)
        self.refreshes += 1
        self._access_token = f"access-{self.refreshes}"
        self._refresh_token = f"refresh-{self.refreshes}"
        lifetime = float(str(self.lifetime))
        self._expires_at = asyncio.get_running_loop().time() + lifetime
        return web.json_response(
            {
                "access_token": self._access_token,
                "refresh_token": self._refresh_token,
                "expires_in": self.lifetime,
            }
        )

    def _is_authorized(self, request: web.Request) -> bool:
        authorized = (
            self._access_token is not None
            and asyncio.get_running_loop().time() < self._expires_at
            and request.headers.get("Authorization") == f"Bearer {self._access_token}"
        )
        self.rejections += not authorized
        return authorized

    async def _api(self, request: web.Request) -> web.Response:
        authorized = self._is_authorized(request)
        header = request.headers.get("Authorization")
        if not authorized and request.path == "/early":
            # Answer before reading the body, as servers do for a large upload.
            self.requests.append((request.path, header, -1))
            return web.Response(status=401)
        body = await request.read()
        self.requests.append((request.path, header, len(body)))
        return web.Response(status=200 if authorized else 401, text=str(len(body)))

    async def _websocket(self, request: web.Request) -> web.StreamResponse:
        if not self._is_authorized(request):
            return web.Response(status=401)
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        await ws.send_str("hello")
        await ws.close()
        return ws


class RefreshTokenClient:
    """``fetch_token`` as an application would write it for that endpoint."""

    def __init__(self, url: str) -> None:
        self._url = url
        self.refresh_token = "refresh-0"

    async def __call__(self, session: aiohttp.ClientSession) -> BearerToken:
        form = {"grant_type": "refresh_token", "refresh_token": self.refresh_token}
        async with session.post(f"{self._url}/token", data=form) as resp:
            resp.raise_for_status()
            payload = await resp.json()
        self.refresh_token = payload["refresh_token"]
        return BearerToken(
            value=payload["access_token"], expires_in=payload["expires_in"]
        )
