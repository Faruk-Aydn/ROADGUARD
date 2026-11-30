"""Double-submit cookie CSRF protection for cookie-authenticated endpoints."""

import hmac
import secrets
from collections.abc import Awaitable, Callable

from fastapi import Request, Response
from fastapi.responses import JSONResponse

from app.core.config import Settings

_UNSAFE_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})
_CSRF_EXEMPT_PATHS = frozenset({"/api/v1/auth/login"})


def generate_csrf_token() -> str:
    """Return a cryptographically random URL-safe CSRF token."""
    return secrets.token_urlsafe(32)


def build_csrf_middleware(
    settings: Settings,
) -> Callable[[Request, Callable[[Request], Awaitable[Response]]], Awaitable[Response]]:
    """Create middleware enforcing double-submit CSRF validation on unsafe requests."""

    async def verify_csrf_middleware(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        if (
            request.method in _UNSAFE_METHODS
            and request.url.path not in _CSRF_EXEMPT_PATHS
            and settings.auth_cookie_name in request.cookies
        ):
            cookie_token = request.cookies.get(settings.csrf_cookie_name)
            header_token = request.headers.get(settings.csrf_header_name)
            if (
                not cookie_token
                or not header_token
                or not hmac.compare_digest(cookie_token, header_token)
            ):
                return JSONResponse(
                    status_code=403,
                    content={
                        "error": {
                            "code": "CSRF_INVALID",
                            "message": "Güvenlik doğrulaması (CSRF) başarısız oldu.",
                            "details": None,
                        }
                    },
                )

        return await call_next(request)

    return verify_csrf_middleware
