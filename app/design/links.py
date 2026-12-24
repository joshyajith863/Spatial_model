"""Read a product page: its photo, name, price and, when given, its size.

Only what a page publishes for sharing is used (Open Graph tags and
schema.org Product data). Many big shops refuse programs; then the person is
told to save the photo and upload it instead. The refusal is respected.

The address comes from outside, so the fetch is fenced in: http(s) on the
usual ports, public addresses only (checked at every redirect, and the
connection goes to the very address that was checked), with size and time
limits. Otherwise a link could make this server read the home network.
"""

from __future__ import annotations

import ipaddress
import json
import re
import socket
import time
from html.parser import HTMLParser
from urllib.parse import urljoin, urlsplit

from app.design.products import MAX_GLB_BYTES, MAX_IMAGE_BYTES, ProductError

_NAT64 = ipaddress.ip_network("64:ff9b::/96")
MAX_SECONDS = 45
MAX_PAGE_BYTES = 6 * 1024 * 1024
UPLOAD_HINT = "Save the product's photo (right-click, Save image) and upload it instead."


def public_address(host: str, port: int) -> str:
    """An address of `host`, refused unless every one of them is public."""
    try:
        found = {info[4][0] for info in socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)}
    except (OSError, UnicodeError) as exc:
        raise ProductError(f"Could not find the site {host}. Check the link and the connection.") from exc
    for address in found:
        ip = ipaddress.ip_address(address.split("%")[0])
        if ip.version == 6 and ip in _NAT64:
            ip = ipaddress.ip_address(int(ip) & 0xFFFFFFFF)
        ip = getattr(ip, "ipv4_mapped", None) or getattr(ip, "sixtofour", None) or ip
        if not ip.is_global or ip.is_multicast:
            raise ProductError("That link points inside a private network, so it was not opened.")
    return sorted(found, key=lambda a: ":" in a)[0]  # IPv4 first


def fetch(url: str, accept: str = "*/*") -> tuple[str, str, bytes]:
    """(final url, content type, body) of a public http(s) link."""
    import httpx

    deadline = time.monotonic() + MAX_SECONDS
    for _ in range(6):
        parts = urlsplit(url)
        if parts.scheme not in ("http", "https") or not parts.hostname:
            raise ProductError("Paste a full link that starts with https://")
        try:
            port = parts.port or (443 if parts.scheme == "https" else 80)
        except ValueError as exc:
            raise ProductError("That link has a bad port.") from exc
        if port not in (80, 443) or parts.username:
            raise ProductError("That link is not an ordinary web address.")
        host = parts.hostname
        address = public_address(host, port)
        netloc = f"[{address}]" if ":" in address else address
        target = parts._replace(netloc=f"{netloc}:{port}", fragment="").geturl()
        headers = {"Host": host, "Accept": accept, "Accept-Language": "en",
                   "User-Agent": "Mozilla/5.0 (compatible; SpatialCopilot/0.1)"}
        try:
            with httpx.Client(timeout=15, trust_env=False) as client, client.stream(
                    "GET", target, headers=headers, extensions={"sni_hostname": host}) as reply:
                if reply.is_redirect and reply.headers.get("location"):
                    url = urljoin(url, reply.headers["location"])
                    continue
                if reply.status_code in (401, 403, 405, 429, 503):
                    raise ProductError(f"{host} does not let programs read its pages. {UPLOAD_HINT}")
                if reply.status_code >= 400:
                    raise ProductError(f"{host} answered with error {reply.status_code}. {UPLOAD_HINT}")
                kind = reply.headers.get("content-type", "").split(";")[0].strip().lower()
                limit = (MAX_PAGE_BYTES if "html" in kind else
                         MAX_IMAGE_BYTES if kind.startswith("image/") else MAX_GLB_BYTES)
                body = bytearray()
                for piece in reply.iter_bytes():
                    body += piece
                    if time.monotonic() > deadline:
                        raise ProductError(f"{host} is too slow. {UPLOAD_HINT}")
                    if len(body) > limit:
                        raise ProductError(f"That link is too big to load. {UPLOAD_HINT}")
                return url, kind, bytes(body)
        except httpx.HTTPError as exc:
            raise ProductError(f"Could not open {host} ({type(exc).__name__}). {UPLOAD_HINT}") from exc
    raise ProductError(f"That link keeps redirecting. {UPLOAD_HINT}")


class _Page(HTMLParser):
    def __init__(self):
        super().__init__()
        self.meta: dict[str, str] = {}
        self.data: list[str] = []
        self.title = ""
        self._in = None

    def handle_starttag(self, tag, attrs):
        a = {k: v or "" for k, v in attrs}
        if tag == "meta":
            key = (a.get("property") or a.get("name") or "").lower()
            if key and a.get("content"):
                self.meta.setdefault(key, a["content"])
        elif tag == "script" and a.get("type", "").lower() == "application/ld+json":
            self._in = "ld"
            self.data.append("")
        elif tag == "title" and not self.title:
            self._in = "title"

    def handle_endtag(self, tag):
        self._in = None

    def handle_data(self, data):
        if self._in == "ld":
            self.data[-1] += data
        elif self._in == "title":
            self.title += data


def _products(node):
    if isinstance(node, list):
        for x in node:
            yield from _products(x)
    elif isinstance(node, dict):
        kind = node.get("@type")
        if "Product" in (kind if isinstance(kind, list) else [kind]):
            yield node
        for key in ("@graph", "mainEntity", "hasVariant"):
            yield from _products(node.get(key))


UNITS = {"mm": 0.001, "mmt": 0.001, "cm": 0.01, "cmt": 0.01, "m": 1.0, "mtr": 1.0,
         "in": 0.0254, "inh": 0.0254, "inch": 0.0254, "inches": 0.0254, '"': 0.0254, "”": 0.0254,
         "ft": 0.3048, "fot": 0.3048, "feet": 0.3048}
_UNIT = r"(?:(mm|cm|m|inches|inch|in|ft|feet|\"|”)(?![a-wyz]))"  # an x may follow: 60cmx60cm
_NUM = r"(\d+(?:[.,]\d+)?)"


def _metres(value) -> float | None:
    unit = None
    if isinstance(value, dict):
        unit = str(value.get("unitCode") or value.get("unitText") or "").lower()
        value = value.get("value")
    match = re.match(rf"\s*{_NUM}\s*{_UNIT}?", str(value or ""), re.I)
    if not match:
        return None
    scale = UNITS.get(unit or (match.group(2) or "").lower())
    size = float(match.group(1).replace(",", ".")) * scale if scale else None
    return size if size and 0.005 <= size <= 30 else None


def size_in(text: str, flat: bool) -> dict:
    """'160 x 90 x 75 cm' -> width, depth, height (flat: '60x60 cm' -> width, height)."""
    pattern = rf"{_NUM}\s*{_UNIT}?\s*[x×*]\s*{_NUM}\s*{_UNIT}?(?:\s*[x×*]\s*{_NUM})?\s*{_UNIT}"
    for m in re.finditer(pattern, text, re.I):
        a, ua, b, ub, c, unit = m.groups()
        numbers = [_metres(f"{n} {u or unit}") for n, u in ((a, ua), (b, ub), (c, None)) if n]
        if None in numbers:
            continue
        if flat:
            return {"width_m": numbers[0], "height_m": numbers[1]}
        if len(numbers) == 3:
            return dict(zip(("width_m", "depth_m", "height_m"), numbers))
        return dict(zip(("width_m", "depth_m"), numbers))
    return {}


def read_page(html: str, url: str) -> dict:
    """{name, image, price, text, size} from a product page's own metadata."""
    page = _Page()
    page.feed(html)
    product: dict = {}
    for block in page.data:
        try:
            product = next(_products(json.loads(block)), None) or {}
        except (ValueError, RecursionError):
            continue
        if product:
            break
    image = product.get("image")
    while isinstance(image, (list, dict)):
        image = (image[0] if image else None) if isinstance(image, list) else \
            image.get("url") or image.get("contentUrl")
    image = image or page.meta.get("og:image:secure_url") or page.meta.get("og:image") \
        or page.meta.get("twitter:image")
    offers = product.get("offers")
    offers = offers[0] if isinstance(offers, list) and offers else offers
    price = None
    if isinstance(offers, dict) and (offers.get("price") or offers.get("lowPrice")):
        price = f"{offers.get('price') or offers.get('lowPrice')} {offers.get('priceCurrency') or ''}".strip()
    elif page.meta.get("product:price:amount"):
        price = f"{page.meta['product:price:amount']} {page.meta.get('product:price:currency', '')}".strip()
    name = str(product.get("name") or page.meta.get("og:title") or page.title or "").strip()
    about = f"{name}. {product.get('description') or page.meta.get('og:description') or ''}"
    size = {f"{key}_m": m for key in ("width", "depth", "height") if (m := _metres(product.get(key)))}
    return {"name": name, "image": urljoin(url, image) if image else None,
            "price": price[:40] if price else None, "text": about, "size": size}
