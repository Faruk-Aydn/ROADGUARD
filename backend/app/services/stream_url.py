"""Validation of phone camera stream URLs for in-vehicle live sessions.

The worker opens this URL itself, so only local-network camera addresses are accepted
(phone hotspot / Wi-Fi) or the Tailscale VPN (100.64.0.0/10, phone in the car and laptop
elsewhere): http(s) or rtsp, an IP literal in a private, loopback, link-local or Tailscale
range, no embedded credentials. This keeps the endpoint from being used to make the worker
fetch arbitrary internet hosts.
"""

from __future__ import annotations

import ipaddress
from urllib.parse import urlsplit

from app.core.errors import AppError

STREAM_PREFIX = "stream:"
MAX_STREAM_URL_LENGTH = 240
_SCHEMES = {"http", "https", "rtsp"}
# Tailscale / carrier-grade NAT space: Python does not count it as private.
_TAILSCALE = ipaddress.ip_network("100.64.0.0/10")


def _invalid(message: str) -> AppError:
    return AppError(status_code=422, code="INVALID_STREAM_URL", message=message)


def validate_stream_url(raw: str) -> str:
    url = raw.strip()
    if not url or len(url) > MAX_STREAM_URL_LENGTH:
        raise _invalid("Akış adresi boş veya çok uzun.")
    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError as exc:
        raise _invalid("Akış adresi okunamadı.") from exc
    if parts.scheme.lower() not in _SCHEMES:
        raise _invalid("Akış adresi http://, https:// veya rtsp:// ile başlamalı.")
    if parts.username or parts.password:
        raise _invalid("Akış adresinde kullanıcı adı/şifre olamaz; uygulamada şifreyi kapatın.")
    try:
        host = ipaddress.ip_address(parts.hostname or "")
    except ValueError as exc:
        raise _invalid("Akış adresi telefonun IP adresini içermeli (örn. 192.168.43.1).") from exc
    if not (host.is_private or host.is_loopback or host.is_link_local or host in _TAILSCALE):
        raise _invalid(
            "Yalnızca yerel ağdaki (hotspot / Wi-Fi) veya Tailscale (100.x) kameralara bağlanılır."
        )
    if port is not None and not (1 <= port <= 65535):
        raise _invalid("Geçersiz port.")
    return url


def stream_url_from_source_name(source_name: str) -> str | None:
    if not source_name.startswith(STREAM_PREFIX):
        return None
    return validate_stream_url(source_name[len(STREAM_PREFIX) :])
