#!/usr/bin/env python3
"""Reference sandboxed `scrape` sidecar worker with an SSRF guard (T-16.5).

Wire contract (NIP-90 / BitOS Marketplace)
------------------------------------------
- ``kind: 31990`` capability advertisement published by the provider:
  JSON ``NodeCapability`` with ``service_types: ["scrape"]``, ``mode``
  (``paid`` / ``free`` / ``pool``), ``pricing`` (default ``per_request``,
  3000 msats), ``hardware_class`` (e.g. ``cpu-x86``), and matching tags
  ``d``, ``status``, ``service``, ``mode``, ``pricing``, ``hardware``.
- ``kind: 5000`` service request: ``service`` tag ``scrape``; the ``i`` tag
  payload is the target URL (or ``param url``); optional params
  ``format=markdown|md|json`` (default Markdown) and ``ssrf_guard=true``
  (the guard cannot be disabled).
- ``kind: 6000`` service result: content is clean Markdown or JSON
  (``{"url", "title", "text"}``), with ``x`` = SHA-256 hex of the content
  bytes, ``m`` = ``text/markdown`` or ``application/json``, plus the
  correlation ``e``/``p`` tags and ``service=scrape``.
- ``kind: 7000`` progress events are optional (this template emits none).

Security / resource caps
------------------------
Only ``http``/``https`` URLs without userinfo or whitespace are accepted.
Hostnames are checked against local/metadata deny rules plus optional
allow/deny lists, then resolved; every resolved IP must be public. Loopback,
RFC1918, CGNAT, link-local (including cloud metadata ``169.254.169.254``),
documentation, benchmarking, multicast, reserved, unique-local, and
IPv4-mapped/compatible/NAT64/6to4 forms of those ranges are rejected before
any HTTP request is made. Redirects are re-validated through the same guard
and capped; response size and request timeout are bounded.

This file is a stdlib-only reference template. It is not a substitute for
OS/container sandboxing (read-only filesystem, dropped capabilities, egress
firewall, non-root user).

Usage:
    python3 scripts/workers/scrape_worker.py --url https://example.org/ [--format json]
    python3 scripts/workers/scrape_worker.py --self-test
    python3 scripts/workers/scrape_worker.py --serve --relay ws://192.168.2.9:8080 \\
        --nsec "$BITOS_AI_NOSTR_NSEC" --allow-host example.org
"""
from __future__ import annotations

import argparse
import hashlib
import ipaddress
import json
import os
import re
import socket
import sys
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from html.parser import HTMLParser
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import nostr_common as nostr

SERVICE_SCRAPE = "scrape"
KIND_NODE_CAPABILITY = 31_990
KIND_DVM_REQUEST = 5000
KIND_DVM_RESULT = 6000
NODE_CAPABILITY_D_TAG = "bitos-ai-node"

DEFAULT_MAX_RESPONSE_BYTES = 2_000_000
MAX_ALLOWED_RESPONSE_BYTES = 16_000_000
DEFAULT_TIMEOUT_S = 10.0
MAX_ALLOWED_TIMEOUT_S = 60.0
DEFAULT_MAX_REDIRECTS = 3
MAX_ALLOWED_REDIRECTS = 10
DEFAULT_SCRAPE_PRICE_MSATS = 3_000


class ScrapeError(Exception):
    """Raised when a URL, policy, or fetch violates the scrape contract."""


@dataclass
class ScrapePolicy:
    """Security and resource limits enforced before and after fetching."""

    max_response_bytes: int = DEFAULT_MAX_RESPONSE_BYTES
    timeout_s: float = DEFAULT_TIMEOUT_S
    max_redirects: int = DEFAULT_MAX_REDIRECTS
    allowed_hosts: Sequence[str] = field(default_factory=list)
    denied_hosts: Sequence[str] = field(default_factory=list)
    block_private_ips: bool = True

    def validate(self) -> None:
        if not isinstance(self.max_response_bytes, int) or not (
            1 <= self.max_response_bytes <= MAX_ALLOWED_RESPONSE_BYTES
        ):
            raise ScrapeError(
                f"scrape policy max_response_bytes must be 1..{MAX_ALLOWED_RESPONSE_BYTES}, "
                f"got {self.max_response_bytes}"
            )
        if not (0 < float(self.timeout_s) <= MAX_ALLOWED_TIMEOUT_S):
            raise ScrapeError(
                f"scrape policy timeout_s must be 0..{MAX_ALLOWED_TIMEOUT_S}, got {self.timeout_s}"
            )
        if not (0 <= self.max_redirects <= MAX_ALLOWED_REDIRECTS):
            raise ScrapeError(
                f"scrape policy max_redirects must be 0..{MAX_ALLOWED_REDIRECTS}, "
                f"got {self.max_redirects}"
            )
        for pattern in list(self.allowed_hosts) + list(self.denied_hosts):
            normalized = _normalize_host_pattern(pattern)
            if not normalized:
                raise ScrapeError("scrape policy host pattern must not be empty")
            if any(ch.isspace() for ch in normalized):
                raise ScrapeError(f"scrape policy host pattern `{pattern}` must not contain whitespace")
            core = normalized[2:] if normalized.startswith("*.") else normalized
            if (
                not core
                or core == "*"
                or core.startswith(".")
                or "*" in core
                or "/" in core
                or ":" in core
            ):
                raise ScrapeError(
                    f"scrape policy host pattern `{pattern}` is invalid "
                    "(expected `host` or `*.domain`)"
                )


@dataclass(frozen=True)
class ValidatedUrl:
    """URL that passed the SSRF guard and its resolved IPs."""

    raw: str
    scheme: str
    host: str
    port: int
    path_and_query: str
    resolved_ips: Tuple[str, ...]

    @property
    def normalized_url(self) -> str:
        host = f"[{self.host}]" if ":" in self.host else self.host
        return f"{self.scheme}://{host}:{self.port}{self.path_and_query}"


Resolver = Callable[[str, int], Sequence[str]]
_Fetcher = Callable[[ValidatedUrl, ScrapePolicy], bytes]


_BLOCKED_V4_NETWORKS = tuple(
    ipaddress.ip_network(net)
    for net in (
        "0.0.0.0/8",
        "10.0.0.0/8",
        "100.64.0.0/10",
        "127.0.0.0/8",
        "169.254.0.0/16",
        "172.16.0.0/12",
        "192.0.0.0/24",
        "192.0.2.0/24",
        "192.88.99.0/24",
        "192.168.0.0/16",
        "198.18.0.0/15",
        "198.51.100.0/24",
        "203.0.113.0/24",
        "224.0.0.0/4",
        "240.0.0.0/4",
    )
)

_BLOCKED_V6_NETWORKS = tuple(
    ipaddress.ip_network(net)
    for net in (
        "::/128",
        "::1/128",
        "100::/64",
        "2001:db8::/32",
        "fc00::/7",
        "fe80::/10",
        "fec0::/10",
        "ff00::/8",
    )
)

_ALWAYS_BLOCKED_HOSTS = frozenset(
    {
        "localhost",
        "localhost.localdomain",
        "ip6-localhost",
        "ip6-loopback",
        "metadata",
        "metadata.google.internal",
        "metadata.goog",
        "instance-data",
        "instance-data.ec2.internal",
    }
)

_REDIRECT_CODES = frozenset({301, 302, 303, 307, 308})


def _normalize_host_pattern(pattern: str) -> str:
    return pattern.strip().rstrip(".").lower()


def _is_always_blocked_host(host: str) -> bool:
    return host == "localhost" or host.endswith(".localhost") or host in _ALWAYS_BLOCKED_HOSTS


def _host_matches_pattern(host: str, pattern: str) -> bool:
    normalized = _normalize_host_pattern(pattern)
    if not normalized:
        return False
    if normalized.startswith("*."):
        suffix = normalized[2:]
        return len(host) > len(suffix) + 1 and host.endswith("." + suffix)
    return host == normalized


def _host_matches_list(host: str, patterns: Sequence[str]) -> bool:
    return any(_host_matches_pattern(host, pattern) for pattern in patterns)


def is_blocked_ip(ip: object) -> bool:
    """Return True when ``ip`` is a private/reserved/link-local/metadata address."""
    if isinstance(ip, str):
        try:
            ip = ipaddress.ip_address(ip.strip().strip("[]"))
        except ValueError:
            return True
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.ipv4_mapped is not None:
            return is_blocked_ip(ip.ipv4_mapped)
        packed = ip.packed
        # Deprecated IPv4-compatible ::/96 (:: and ::1 are already blocked below).
        if packed[:12] == b"\x00" * 12:
            return is_blocked_ip(ipaddress.IPv4Address(packed[12:]))
        # IPv4-translated ::ffff:0:0/96.
        if packed[:8] == b"\x00" * 8 and packed[8:10] == b"\xff\xff" and packed[10:12] == b"\x00\x00":
            return is_blocked_ip(ipaddress.IPv4Address(packed[12:]))
        # NAT64 well-known prefix 64:ff9b::/96.
        if packed[:12] == b"\x00\x64\xff\x9b" + b"\x00" * 8:
            return is_blocked_ip(ipaddress.IPv4Address(packed[12:]))
        # 6to4 2002::/16 embeds an IPv4 address in bytes 2..6.
        if packed[:2] == b"\x20\x02":
            return is_blocked_ip(ipaddress.IPv4Address(packed[2:6]))
        if any(ip in network for network in _BLOCKED_V6_NETWORKS):
            return True
        return bool(
            ip.is_private
            or ip.is_loopback
            or ip.is_link_local
            or ip.is_multicast
            or ip.is_reserved
            or ip.is_unspecified
            or getattr(ip, "is_site_local", False)
        )
    if isinstance(ip, ipaddress.IPv4Address):
        if any(ip in network for network in _BLOCKED_V4_NETWORKS):
            return True
        return bool(
            ip.is_private
            or ip.is_loopback
            or ip.is_link_local
            or ip.is_multicast
            or ip.is_reserved
            or ip.is_unspecified
        )
    return True


def _parse_port(raw_port: str, raw_url: str) -> int:
    if not raw_port or not all(ch in "0123456789" for ch in raw_port):
        raise ScrapeError(f"scrape URL rejected: URL `{raw_url}` has invalid port `{raw_port}`")
    port = int(raw_port)
    if not 1 <= port <= 65535:
        raise ScrapeError(f"scrape URL rejected: URL `{raw_url}` has invalid port `{raw_port}`")
    return port


def _normalize_hostname(host_raw: str, raw_url: str) -> str:
    host = host_raw[:-1] if host_raw.endswith(".") else host_raw
    if not host:
        raise ScrapeError(f"scrape URL rejected: URL `{raw_url}` has an empty host")
    if len(host) > 253:
        raise ScrapeError(f"scrape URL rejected: URL `{raw_url}` host is too long")
    for label in host.split("."):
        if not label or len(label) > 63:
            raise ScrapeError(f"scrape URL rejected: URL `{raw_url}` has invalid host `{host_raw}`")
        if label.startswith("-") or label.endswith("-"):
            raise ScrapeError(f"scrape URL rejected: URL `{raw_url}` has invalid host `{host_raw}`")
        if not all(
            ch.isascii() and (ch.isalnum() or ch in "-_") for ch in label
        ):
            raise ScrapeError(f"scrape URL rejected: URL `{raw_url}` has invalid host `{host_raw}`")
    return host.lower()


def _system_resolver(host: str, port: int) -> Sequence[str]:
    infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    return [info[4][0] for info in infos]


def validate_url(
    raw: str,
    policy: ScrapePolicy,
    resolver: Optional[Resolver] = None,
) -> ValidatedUrl:
    """Validate ``raw`` against ``policy``/SSRF rules without fetching it."""
    policy.validate()
    if not raw or not raw.strip():
        raise ScrapeError("scrape URL rejected: URL must not be empty")
    if any(ch.isspace() or ord(ch) < 0x20 or ord(ch) == 0x7F for ch in raw):
        raise ScrapeError(
            f"scrape URL rejected: URL `{raw}` contains whitespace or control characters"
        )
    if "\\" in raw:
        raise ScrapeError(f"scrape URL rejected: URL `{raw}` contains a backslash")
    try:
        parts = urllib.parse.urlsplit(raw)
    except ValueError as exc:
        raise ScrapeError(f"scrape URL rejected: URL `{raw}` is invalid: {exc}") from exc
    scheme = parts.scheme.lower()
    if scheme not in ("http", "https"):
        raise ScrapeError(
            f"scrape URL rejected: scheme `{scheme or '<missing>'}` is not allowed "
            "(only http and https)"
        )
    netloc = parts.netloc
    if not netloc:
        raise ScrapeError(f"scrape URL rejected: URL `{raw}` is missing a host")
    if "@" in netloc:
        raise ScrapeError(
            f"scrape URL rejected: URL `{raw}` contains userinfo (`@`), which is not allowed"
        )

    default_port = 443 if scheme == "https" else 80
    port = default_port
    if netloc.startswith("["):
        close = netloc.find("]")
        if close == -1:
            raise ScrapeError(f"scrape URL rejected: URL `{raw}` has an unterminated IPv6 host")
        host_port = netloc[close + 1:]
        if host_port:
            if not host_port.startswith(":"):
                raise ScrapeError(
                    f"scrape URL rejected: URL `{raw}` has unexpected characters after IPv6 host"
                )
            port = _parse_port(host_port[1:], raw)
    else:
        if "[" in netloc or "]" in netloc:
            raise ScrapeError(f"scrape URL rejected: URL `{raw}` has mismatched brackets in host")
        if netloc.count(":") > 1:
            raise ScrapeError(
                f"scrape URL rejected: URL `{raw}` has invalid host/port "
                "(IPv6 literals must be bracketed)"
            )
        if ":" in netloc:
            _, port_text = netloc.split(":", 1)
            port = _parse_port(port_text, raw)

    hostname = parts.hostname
    if not hostname:
        raise ScrapeError(f"scrape URL rejected: URL `{raw}` is missing a host")
    host = hostname.lower()
    literal_ip: Optional[ipaddress._BaseAddress] = None
    try:
        literal_ip = ipaddress.ip_address(host)
    except ValueError:
        literal_ip = None
    if literal_ip is None:
        if host and all(ch in "0123456789." for ch in host):
            raise ScrapeError(f"scrape URL rejected: URL `{raw}` has invalid IPv4 host `{host}`")
        host = _normalize_hostname(host, raw)

    if policy.block_private_ips and _is_always_blocked_host(host):
        raise ScrapeError(
            f"scrape URL rejected: host `{host}` is always blocked (loopback/metadata endpoint)"
        )
    if _host_matches_list(host, policy.denied_hosts):
        raise ScrapeError(f"scrape URL rejected: host `{host}` is denied by policy")
    if policy.allowed_hosts and not _host_matches_list(host, policy.allowed_hosts):
        raise ScrapeError(f"scrape URL rejected: host `{host}` is not in the scrape allowlist")

    if literal_ip is not None:
        if policy.block_private_ips and is_blocked_ip(literal_ip):
            raise ScrapeError(
                f"scrape URL rejected: host `{host}` is a blocked private/reserved IP `{literal_ip}`"
            )
        resolved_ips: Tuple[str, ...] = (str(literal_ip),)
    elif policy.block_private_ips:
        active_resolver = resolver if resolver is not None else _system_resolver
        try:
            raw_ips = list(active_resolver(host, port))
        except ScrapeError:
            raise
        except Exception as exc:  # DNS failures fail closed.
            raise ScrapeError(
                f"scrape URL rejected: DNS resolution failed for host `{host}`: {exc}"
            ) from exc
        if not raw_ips:
            raise ScrapeError(f"scrape URL rejected: host `{host}` resolved to no IP addresses")
        canonical: List[str] = []
        for raw_ip in raw_ips:
            try:
                parsed_ip = ipaddress.ip_address(str(raw_ip).strip().strip("[]"))
            except ValueError as exc:
                raise ScrapeError(
                    f"scrape URL rejected: host `{host}` resolved to invalid IP `{raw_ip}`"
                ) from exc
            if is_blocked_ip(parsed_ip):
                raise ScrapeError(
                    f"scrape URL rejected: host `{host}` resolved to blocked IP `{parsed_ip}`"
                )
            rendered = str(parsed_ip)
            if rendered not in canonical:
                canonical.append(rendered)
        resolved_ips = tuple(canonical)
    else:
        resolved_ips = ()

    path = parts.path or "/"
    path_and_query = f"{path}?{parts.query}" if parts.query else path
    return ValidatedUrl(
        raw=raw,
        scheme=scheme,
        host=host,
        port=port,
        path_and_query=path_and_query,
        resolved_ips=resolved_ips,
    )


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Disable urllib's implicit redirect handling so each hop is validated."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        return None


def _default_fetcher(validated: ValidatedUrl, policy: ScrapePolicy) -> bytes:
    """Fetch with manual SSRF-checked redirects, timeout, and response-size caps."""
    opener = urllib.request.build_opener(_NoRedirect())
    current = validated
    redirects = 0
    while True:
        request = urllib.request.Request(
            current.normalized_url,
            headers={
                "User-Agent": "bitos-scrape-worker/1.0",
                "Accept": "text/html,application/xhtml+xml,text/plain;q=0.9,*/*;q=0.1",
            },
        )
        try:
            response = opener.open(request, timeout=policy.timeout_s)
        except urllib.error.HTTPError as exc:
            try:
                location = exc.headers.get("Location") if exc.headers else None
                if exc.code in _REDIRECT_CODES and location:
                    if redirects >= policy.max_redirects:
                        raise ScrapeError(
                            f"scrape URL rejected: too many redirects (max {policy.max_redirects})"
                        ) from exc
                    target = urllib.parse.urljoin(current.normalized_url, location)
                    current = validate_url(target, policy)
                    redirects += 1
                    continue
                raise ScrapeError(
                    f"fetch failed for `{current.host}`: HTTP {exc.code} {exc.reason}"
                ) from exc
            finally:
                exc.close()
        except ScrapeError:
            raise
        except Exception as exc:
            raise ScrapeError(f"fetch failed for `{current.host}`: {exc}") from exc
        try:
            declared = response.headers.get("Content-Length") if response.headers else None
            if declared is not None:
                try:
                    declared_len = int(declared)
                except ValueError:
                    declared_len = None
                if declared_len is not None and declared_len > policy.max_response_bytes:
                    raise ScrapeError(
                        f"scrape response for `{current.raw}` declares {declared_len} bytes, "
                        f"exceeding max_response_bytes {policy.max_response_bytes}"
                    )
            data = response.read(policy.max_response_bytes + 1)
        except ScrapeError:
            raise
        except Exception as exc:
            raise ScrapeError(f"fetch failed for `{current.host}`: {exc}") from exc
        finally:
            response.close()
        if len(data) > policy.max_response_bytes:
            raise ScrapeError(
                f"scrape response for `{current.raw}` exceeds "
                f"max_response_bytes {policy.max_response_bytes}"
            )
        return data


def fetch_url(
    raw: str,
    policy: ScrapePolicy,
    resolver: Optional[Resolver] = None,
    fetcher: Optional[_Fetcher] = None,
) -> Tuple[ValidatedUrl, bytes]:
    """Validate ``raw`` with the SSRF guard, then fetch bounded bytes."""
    policy.validate()
    validated = validate_url(raw, policy, resolver)
    active_fetcher = fetcher if fetcher is not None else _default_fetcher
    data = active_fetcher(validated, policy)
    if len(data) > policy.max_response_bytes:
        raise ScrapeError(
            f"scrape response for `{validated.raw}` exceeds "
            f"max_response_bytes {policy.max_response_bytes}"
        )
    return validated, data


def _sanitize_href(raw: str) -> str:
    value = raw.strip()
    if not value or any(ch.isspace() or ord(ch) < 0x20 for ch in value):
        return ""
    lower = value.lower()
    if lower.startswith(("javascript:", "vbscript:", "data:")):
        return ""
    return value


class _MarkdownParser(HTMLParser):
    """Minimal stdlib HTML-to-Markdown cleaner mirroring the Rust helper."""

    _HEADINGS = {"h1": 1, "h2": 2, "h3": 3, "h4": 4, "h5": 5, "h6": 6}
    _BLOCKS = {
        "p",
        "div",
        "section",
        "article",
        "main",
        "header",
        "footer",
        "table",
        "tr",
        "blockquote",
        "ul",
        "ol",
    }

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: List[str] = []
        self.links: List[Tuple[int, str]] = []
        self.skip_depth = 0
        self.in_title = 0
        self.title_parts: List[str] = []

    def _trim_trailing_spaces(self) -> None:
        while self.parts:
            stripped = self.parts[-1].rstrip(" \t")
            if stripped:
                self.parts[-1] = stripped
                break
            self.parts.pop()

    def _newline(self) -> None:
        self._trim_trailing_spaces()
        if self.parts and not self.parts[-1].endswith("\n"):
            self.parts.append("\n")

    def _blank_line(self) -> None:
        if not self.parts:
            return
        self._newline()
        tail = "".join(self.parts[-2:])
        if not tail.endswith("\n\n"):
            self.parts.append("\n")

    def _emit(self, text: str) -> None:
        if text:
            self.parts.append(text)

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        tag = tag.lower()
        if tag in ("script", "style"):
            self.skip_depth += 1
            return
        if self.skip_depth:
            return
        if tag == "title":
            self.in_title += 1
            return
        attributes = {name.lower(): (value or "") for name, value in attrs}
        if tag in self._HEADINGS:
            self._blank_line()
            self._emit("#" * self._HEADINGS[tag] + " ")
        elif tag == "li":
            self._newline()
            self._emit("- ")
        elif tag in self._BLOCKS:
            self._blank_line()
        elif tag == "br":
            self._newline()
        elif tag == "hr":
            self._blank_line()
            self._emit("---\n")
        elif tag == "a":
            self.links.append((len(self.parts), _sanitize_href(attributes.get("href", ""))))
        elif tag == "img":
            src = _sanitize_href(attributes.get("src", ""))
            if src:
                alt = attributes.get("alt", "")
                self._emit(f"![{alt}]({src})")

    def handle_startendtag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        self.handle_starttag(tag, attrs)
        self.handle_endtag(tag)

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag in ("script", "style"):
            if self.skip_depth:
                self.skip_depth -= 1
            return
        if self.skip_depth:
            return
        if tag == "title":
            if self.in_title:
                self.in_title -= 1
            return
        if tag in self._HEADINGS:
            self._newline()
        elif tag == "li" or tag in self._BLOCKS:
            self._newline()
        elif tag == "a" and self.links:
            start, href = self.links.pop()
            if start <= len(self.parts):
                segment = "".join(self.parts[start:])
                del self.parts[start:]
                text = _collapse_whitespace(segment).strip()
                if text:
                    if href:
                        self._emit(f"[{text}]({href})")
                    else:
                        self._emit(text)
                elif segment:
                    self._emit(segment)

    def handle_data(self, data: str) -> None:
        if self.skip_depth:
            return
        if self.in_title:
            self.title_parts.append(data)
            return
        self._emit(re.sub(r"\s+", " ", data))

    def title(self) -> str:
        return _collapse_whitespace("".join(self.title_parts))

    def markdown(self) -> str:
        return _normalize_markdown("".join(self.parts))


def _collapse_whitespace(input_text: str) -> str:
    return re.sub(r"\s+", " ", input_text).strip()


def _normalize_markdown(raw: str) -> str:
    lines: List[str] = []
    for line in raw.splitlines():
        cleaned = re.sub(r"[ \t]+", " ", line).strip()
        if cleaned:
            lines.append(cleaned)
        elif lines and lines[-1] != "":
            lines.append("")
    while lines and lines[-1] == "":
        lines.pop()
    return "\n".join(lines)


def parse_html(html_text: str) -> Tuple[str, str]:
    """Return ``(title, markdown)`` cleaned from HTML."""
    parser = _MarkdownParser()
    parser.feed(html_text)
    parser.close()
    return parser.title(), parser.markdown()


def parse_format(raw: str) -> str:
    value = (raw or "").strip().lower()
    if value in ("", "markdown", "md"):
        return "markdown"
    if value == "json":
        return "json"
    raise ScrapeError(f"unknown scrape format `{raw}` (expected markdown | md | json)")


def scrape_content(html_text: str, format_name: str, url: str) -> str:
    """Convert HTML bytes/text to Markdown or JSON content."""
    fmt = parse_format(format_name)
    title, text = parse_html(html_text)
    if fmt == "json":
        return json.dumps({"url": url, "title": title, "text": text}, ensure_ascii=False)
    return text


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _tag_value(tags: Any, name: str) -> Optional[str]:
    for tag in tags or []:
        if len(tag) >= 2 and tag[0] == name:
            return str(tag[1])
    return None


def _param_map(tags: Any) -> Dict[str, str]:
    params: Dict[str, str] = {}
    for tag in tags or []:
        if len(tag) >= 3 and tag[0] == "param":
            params[str(tag[1])] = str(tag[2])
    return params


def build_advertisement_event(
    provider_pubkey: str = "",
    *,
    mode: str = "paid",
    amount_msats: int = DEFAULT_SCRAPE_PRICE_MSATS,
    pricing_unit: str = "per_request",
    hardware_class: str = "cpu-x86",
) -> Dict[str, Any]:
    """Build an unsigned `kind: 31990` scrape capability advertisement."""
    if mode not in ("paid", "free", "pool"):
        raise ScrapeError(f"unsupported service mode `{mode}`")
    if mode == "free":
        amount_msats, pricing_unit = 0, "free"
    pricing = {"amount_msats": int(amount_msats), "unit": pricing_unit}
    capability = {
        "node_pubkey": provider_pubkey,
        "models": [],
        "quantizations": [],
        "vram_mb": 0,
        "ram_mb": 4096,
        "price_msats_per_1k_tokens": 0,
        "status": "online",
        "updated_at": 0,
        "service_types": [SERVICE_SCRAPE],
        "mode": mode,
        "pricing": pricing,
        "hardware_class": hardware_class,
    }
    tags = [
        ["d", NODE_CAPABILITY_D_TAG],
        ["status", "online"],
        ["service", SERVICE_SCRAPE],
        ["mode", mode],
        ["pricing", f"{pricing['amount_msats']}:{pricing['unit']}"],
        ["hardware", hardware_class],
    ]
    return {
        "id": "",
        "pubkey": provider_pubkey,
        "created_at": 0,
        "kind": KIND_NODE_CAPABILITY,
        "tags": tags,
        "content": json.dumps(capability, ensure_ascii=False, separators=(",", ":")),
        "sig": "",
    }


def parse_scrape_request(event: Dict[str, Any]) -> Dict[str, Any]:
    """Parse a `kind: 5000` scrape request (URL + format + policy flag)."""
    if int(event.get("kind", 0)) != KIND_DVM_REQUEST:
        raise ScrapeError(
            f"expected scrape request kind {KIND_DVM_REQUEST}, got {event.get('kind')}"
        )
    tags = event.get("tags") or []
    service = (_tag_value(tags, "service") or "").strip().lower()
    if service != SERVICE_SCRAPE:
        raise ScrapeError(f"service worker serves `{SERVICE_SCRAPE}`, got `{service}`")
    params = _param_map(tags)
    url = (_tag_value(tags, "i") or "").strip()
    if not url:
        url = (params.get("url") or "").strip()
    if not url:
        raise ScrapeError("scrape request missing target URL (`i` tag or url param)")
    guard = params.get("ssrf_guard")
    if guard is not None and guard.strip().lower() not in ("", "strict", "true", "1"):
        raise ScrapeError(
            f"ssrf_guard={guard!r} is not allowed: the SSRF guard cannot be disabled"
        )
    fmt = parse_format(params.get("format", "markdown"))
    return {
        "request_id": str(event.get("id") or _tag_value(tags, "e") or ""),
        "client_pubkey": str(event.get("pubkey") or _tag_value(tags, "p") or ""),
        "url": url,
        "format": fmt,
    }


def process_scrape_request(
    event: Dict[str, Any],
    policy: ScrapePolicy,
) -> Dict[str, Any]:
    """Validate, fetch (SSRF-guarded), and build a `kind: 6000` result template."""
    parsed = parse_scrape_request(event)
    validated, data = fetch_url(parsed["url"], policy)
    content = scrape_content(
        data.decode("utf-8", errors="replace"), parsed["format"], validated.raw
    )
    encoded = content.encode("utf-8")
    digest = sha256_hex(encoded)
    mime = "application/json" if parsed["format"] == "json" else "text/markdown"
    tags: List[List[str]] = []
    if parsed["request_id"]:
        tags.append(["e", parsed["request_id"]])
    if parsed["client_pubkey"]:
        tags.append(["p", parsed["client_pubkey"]])
    tags.extend(
        [
            ["service", SERVICE_SCRAPE],
            ["x", digest],
            ["m", mime],
        ]
    )
    return {
        "id": "",
        "pubkey": "",
        "created_at": 0,
        "kind": KIND_DVM_RESULT,
        "tags": tags,
        "content": content,
        "sig": "",
    }


def _self_test() -> None:
    blocked_ips = [
        "0.0.0.0",
        "0.0.0.1",
        "10.0.0.1",
        "172.16.0.1",
        "192.168.1.1",
        "127.0.0.1",
        "169.254.169.254",
        "100.64.0.1",
        "192.0.2.1",
        "198.51.100.1",
        "203.0.113.1",
        "224.0.0.1",
        "255.255.255.255",
        "::",
        "::1",
        "fc00::1",
        "fe80::1",
        "ff02::1",
        "2001:db8::1",
        "100::1",
        "::ffff:127.0.0.1",
        "64:ff9b::7f00:1",
        "2002:7f00:1::1",
    ]
    for ip in blocked_ips:
        if not is_blocked_ip(ip):
            raise AssertionError(f"expected IP to be blocked: {ip}")
    public_ips = ["8.8.8.8", "93.184.216.34", "2606:4700:4700::1111", "2001:4860:4860::8888"]
    for ip in public_ips:
        if is_blocked_ip(ip):
            raise AssertionError(f"expected public IP to be allowed: {ip}")

    resolved_calls: List[Tuple[str, int]] = []

    def stub_resolver(host: str, port: int) -> Sequence[str]:
        resolved_calls.append((host, port))
        table = {
            "localhost": ["127.0.0.1"],
            "internal.local": ["10.0.0.5"],
            "mixed.evil": ["93.184.216.34", "192.168.0.1"],
            "rebind.example": ["127.0.0.1"],
            "private6.example": ["fd00::1"],
            "example.org": ["93.184.216.34"],
            "sub.docs.example": ["93.184.216.34"],
            "evil.example": ["93.184.216.34"],
        }
        if host not in table:
            raise ScrapeError(f"mock DNS miss for `{host}`")
        return table[host]

    policy = ScrapePolicy()
    blocked_urls = [
        "http://127.0.0.1/",
        "http://10.0.0.1/",
        "http://172.16.0.1/",
        "http://192.168.1.1/",
        "http://169.254.169.254/latest/meta-data/",
        "http://100.64.0.1/",
        "http://[::1]/",
        "http://[fc00::1]/",
        "http://[fe80::1]/",
        "http://[::ffff:127.0.0.1]/",
        "http://localhost/",
        "http://localhost:8080/admin",
        "http://metadata.google.internal/",
        "http://metadata/",
        "http://instance-data/",
        "http://internal.local/",
        "http://mixed.evil/",
        "http://rebind.example/",
        "http://private6.example/",
        "file:///etc/passwd",
        "ftp://example.com/",
        "http://user:pass@example.com/",
        "http://example.org:0/",
        "http://example.org:abc/",
    ]
    for url in blocked_urls:
        try:
            validate_url(url, policy, stub_resolver)
        except ScrapeError:
            continue
        raise AssertionError(f"expected URL to be rejected before fetch: {url}")

    validated = validate_url("https://example.org/docs", policy, stub_resolver)
    if (
        validated.scheme != "https"
        or validated.host != "example.org"
        or validated.port != 443
        or validated.path_and_query != "/docs"
        or validated.resolved_ips != ("93.184.216.34",)
    ):
        raise AssertionError(f"unexpected validated URL: {validated}")
    if not resolved_calls:
        raise AssertionError("expected DNS resolver to be consulted for hostnames")

    allow_policy = ScrapePolicy(allowed_hosts=("example.org", "*.docs.example"), denied_hosts=("blocked.docs.example",))
    validate_url("https://sub.docs.example/a", allow_policy, stub_resolver)
    try:
        validate_url("https://evil.example/", allow_policy, stub_resolver)
    except ScrapeError:
        pass
    else:
        raise AssertionError("allowlist should reject non-matching host")

    sample = (
        "<html><head><title>BitOS &amp; Scrape</title><style>p{color:red}</style></head>"
        "<body><h1>Hello World</h1><p>Read <a href=\"https://example.org/docs\">the docs</a>.</p>"
        "<script>alert('xss')</script><ul><li>One</li></ul></body></html>"
    )
    title, markdown = parse_html(sample)
    if title != "BitOS & Scrape":
        raise AssertionError(f"unexpected title: {title}")
    if "# Hello World" not in markdown or "[the docs](https://example.org/docs)" not in markdown:
        raise AssertionError(f"unexpected markdown: {markdown}")
    if "alert" in markdown or "color:red" in markdown:
        raise AssertionError(f"script/style leaked into markdown: {markdown}")
    json_content = scrape_content(sample, "json", "https://example.org/docs")
    parsed = json.loads(json_content)
    if parsed.get("url") != "https://example.org/docs" or parsed.get("title") != "BitOS & Scrape":
        raise AssertionError(f"unexpected JSON content: {json_content}")
    if len(sha256_hex(json_content.encode("utf-8"))) != 64:
        raise AssertionError("sha256_hex did not return 64 hex characters")

    nostr.self_test()
    advertisement = build_advertisement_event("")
    if advertisement["kind"] != KIND_NODE_CAPABILITY:
        raise AssertionError("scrape advertisement kind mismatch")
    if _tag_value(advertisement["tags"], "service") != SERVICE_SCRAPE:
        raise AssertionError("scrape advertisement service tag mismatch")
    parsed_request = parse_scrape_request(
        {
            "id": "req-1",
            "pubkey": "client-pk",
            "kind": KIND_DVM_REQUEST,
            "tags": [
                ["service", SERVICE_SCRAPE],
                ["i", "https://example.org/docs", "text"],
                ["param", "format", "json"],
            ],
        }
    )
    if parsed_request["url"] != "https://example.org/docs" or parsed_request["format"] != "json":
        raise AssertionError(f"unexpected scrape request parse: {parsed_request}")
    try:
        parse_scrape_request(
            {
                "id": "req-2",
                "pubkey": "pk",
                "kind": KIND_DVM_REQUEST,
                "tags": [
                    ["service", SERVICE_SCRAPE],
                    ["i", "https://example.org/", "text"],
                    ["param", "ssrf_guard", "off"],
                ],
            }
        )
    except ScrapeError:
        pass
    else:
        raise AssertionError("ssrf_guard=off must be rejected")

    print(
        "self-test passed: "
        f"{len(blocked_ips)} blocked IPs, {len(blocked_urls)} rejected URLs, "
        "SSRF guard validated before fetch, HTML cleaning ok"
    )


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Reference BitOS scrape sidecar worker with SSRF guard (T-16.5)."
    )
    parser.add_argument("--url", help="Target http(s) URL to scrape")
    parser.add_argument("--format", default="markdown", help="Output format: markdown|md|json")
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_S, help="Fetch timeout seconds")
    parser.add_argument("--max-bytes", type=int, default=DEFAULT_MAX_RESPONSE_BYTES, help="Max response bytes")
    parser.add_argument("--max-redirects", type=int, default=DEFAULT_MAX_REDIRECTS, help="Max redirects")
    parser.add_argument("--allow-host", action="append", default=[], help="Allowlist host or *.domain (repeatable)")
    parser.add_argument("--deny-host", action="append", default=[], help="Denylist host or *.domain (repeatable)")
    parser.add_argument("--advertise", action="store_true", help="Print or publish a kind: 31990 capability event")
    parser.add_argument("--self-test", action="store_true", help="Run offline security self-tests")
    nostr.add_relay_arguments(parser)
    args = parser.parse_args(argv)

    if args.self_test:
        try:
            _self_test()
        except Exception as exc:  # pragma: no cover - CLI diagnostic path
            print(f"self-test failed: {exc}", file=sys.stderr)
            return 1
        return 0

    policy = ScrapePolicy(
        max_response_bytes=args.max_bytes,
        timeout_s=args.timeout,
        max_redirects=args.max_redirects,
        allowed_hosts=args.allow_host,
        denied_hosts=args.deny_host,
    )

    if args.serve:
        try:
            key = nostr.load_key(args.nsec)
            relays = nostr.resolve_relays(args.relay)
            advertisement = build_advertisement_event(key.pubkey_hex)
            handle = lambda req: [process_scrape_request(req, policy)]
            handled = nostr.run_relay_worker(
                key,
                relays,
                advertisement,
                {"kinds": [KIND_DVM_REQUEST], "#service": [SERVICE_SCRAPE]},
                handle,
                max_events=args.max_events,
            )
            print(f"scrape worker stopped after {handled} request(s)")
            return 0
        except Exception as exc:  # noqa: BLE001 - CLI boundary
            print(f"error: {exc}", file=sys.stderr)
            return 1

    if args.advertise:
        publish_relays = nostr.resolve_relays(args.relay) if args.relay else []
        key = nostr.load_key(args.nsec) if (args.nsec or args.relay) else None
        event = build_advertisement_event(key.pubkey_hex if key else "")
        if key is not None:
            event = nostr.sign_event(key, event)
        if publish_relays:
            results = nostr.publish_events(publish_relays, [event])
            for url, accepted, detail in results:
                status = "accepted" if accepted else "rejected"
                print(f"relay {url}: {status} {detail}".strip(), file=sys.stderr)
            if not any(accepted for _, accepted, _ in results):
                return 1
        print(json.dumps(event, ensure_ascii=False, indent=2))
        return 0

    if not args.url:
        parser.error("--url is required unless --self-test, --advertise, or --serve is given")

    try:
        fmt = parse_format(args.format)
        validated, data = fetch_url(args.url, policy)
        content = scrape_content(data.decode("utf-8", errors="replace"), fmt, validated.raw)
        encoded = content.encode("utf-8")
        output = {
            "url": validated.raw,
            "format": fmt,
            "sha256": sha256_hex(encoded),
            "bytes": len(encoded),
            "content": content,
        }
        print(json.dumps(output, ensure_ascii=False, indent=2))
        return 0
    except ScrapeError as exc:
        print(f"scrape denied/failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
