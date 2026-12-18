"""Download enrollment images from URLs without opening an SSRF hole.

* http/https only, bounded size, timeout, and redirect count.
* The destination IP is checked when each TCP connection is opened (also after every redirect), so a
  hostname cannot resolve to a public IP during validation and a private one at connect time
  (DNS rebinding). Loopback, private, link-local (cloud metadata 169.254.169.254), multicast and
  reserved ranges are refused unless explicitly allowed.
* TLS still verifies the certificate against the original hostname.
"""

from __future__ import annotations

import ipaddress
import socket
from urllib.parse import urljoin, urlsplit

import httpcore

MAX_REDIRECTS = 3


class ImageFetchError(ValueError):
    pass


def check_ip(ip: str, allow_private: bool) -> None:
    addr = ipaddress.ip_address(ip)
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        addr = addr.ipv4_mapped
    if allow_private:
        return
    if not addr.is_global or addr.is_multicast:
        raise ImageFetchError("URL resolves to a non-public address, which is not allowed")


class _GuardedBackend(httpcore.SyncBackend):
    """Resolves the host itself, vets every address, then connects to the vetted IP."""

    def __init__(self, allow_private: bool):
        self.allow_private = allow_private

    def connect_tcp(self, host, port, timeout=None, local_address=None, socket_options=None):
        try:
            infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
        except socket.gaierror as exc:
            raise ImageFetchError("could not resolve the image URL's host") from exc
        ips = list(dict.fromkeys(info[4][0] for info in infos))
        for ip in ips:                     # every candidate must be acceptable
            check_ip(ip, self.allow_private)
        return super().connect_tcp(ips[0], port, timeout, local_address, socket_options)


def _check_url(url: str, allowed_hosts: list[str]) -> None:
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https"):
        raise ImageFetchError("only http and https image URLs are allowed")
    if not parts.hostname:
        raise ImageFetchError("image URL has no host")
    if parts.username or parts.password:
        raise ImageFetchError("credentials in image URLs are not allowed")
    host = parts.hostname.lower()
    if allowed_hosts and not any(host == h or host.endswith("." + h) for h in allowed_hosts):
        raise ImageFetchError(f"host {host!r} is not in the allowed image hosts")


class ImageFetcher:
    def __init__(self, max_bytes: int, timeout: float = 5.0, allowed_hosts: list[str] | None = None,
                 allow_private: bool = False):
        self.max_bytes = max_bytes
        self.timeout = timeout
        self.allowed_hosts = [h.lower().lstrip(".") for h in (allowed_hosts or [])]
        self._pool = httpcore.ConnectionPool(network_backend=_GuardedBackend(allow_private),
                                             max_connections=10, retries=0)

    def fetch(self, url: str) -> bytes:
        timeouts = {k: self.timeout for k in ("connect", "read", "write", "pool")}
        for _ in range(MAX_REDIRECTS + 1):
            _check_url(url, self.allowed_hosts)
            try:
                with self._pool.stream("GET", url, headers={"User-Agent": "facerec-enroll/1.0",
                                                            "Accept": "image/*"},
                                       extensions={"timeout": timeouts}) as resp:
                    if resp.status in (301, 302, 303, 307, 308):
                        location = dict((k.lower(), v) for k, v in resp.headers).get(b"location")
                        if not location:
                            raise ImageFetchError("redirect without a Location header")
                        url = urljoin(url, location.decode("latin-1"))
                        continue
                    if resp.status != 200:
                        raise ImageFetchError(f"image URL returned HTTP {resp.status}")
                    body = bytearray()
                    for chunk in resp.iter_stream():
                        body += chunk
                        if len(body) > self.max_bytes:
                            raise ImageFetchError(f"image at URL exceeds {self.max_bytes} bytes")
                    return bytes(body)
            except ImageFetchError:
                raise
            except httpcore.TimeoutException as exc:
                raise ImageFetchError("timed out downloading the image URL") from exc
            except (httpcore.NetworkError, httpcore.ProtocolError, httpcore.UnsupportedProtocol) as exc:
                raise ImageFetchError(f"could not download the image URL ({type(exc).__name__})") from exc
        raise ImageFetchError(f"more than {MAX_REDIRECTS} redirects")

    def close(self) -> None:
        self._pool.close()
