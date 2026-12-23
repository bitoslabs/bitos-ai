#!/usr/bin/env python3
"""Stdlib-only Nostr signer + relay client shared by BitOS service sidecars (EPIC-16).

No third-party packages are required: BIP-340 Schnorr signing over secp256k1,
NIP-01 event IDs, NIP-19 ``nsec`` decoding, and a minimal RFC 6455 WebSocket
client for ``ws://``/``wss://`` Nostr relays are implemented with the Python
standard library.

Usage from the sidecar templates::

    import nostr_common as nostr

    key = nostr.load_key(args.nsec)                 # nsec1... or 64-hex secret
    relays = nostr.resolve_relays(args.relay)       # list[str]
    ad = nostr.sign_event(key, advertisement_template)
    nostr.publish_events(relays, [ad])

    def handle(request_event):                      # returns event templates
        ...
        return [result_template]

    nostr.run_relay_worker(
        key,
        relays,
        advertisement_template,
        {"kinds": [5000], "#service": ["ocr"]},
        handle,
    )

The relay helper subscribes to ``kind: 5000`` requests, verifies incoming event
IDs and signatures, invokes ``handle``, signs returned event templates
(``kind: 7000``/``6000``) with the provider key, and publishes them. Secrets are
never logged or printed.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import socket
import ssl
import struct
import sys
import time
from collections import deque
from typing import Any, Callable, Deque, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple
from urllib.parse import urlparse

# ---------------------------------------------------------------------------
# secp256k1 + BIP-340 Schnorr (stdlib-only)
# ---------------------------------------------------------------------------

SECP_P = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEFFFFFC2F
SECP_N = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141
SECP_G = (
    0x79BE667EF9DCBBAC55A06295CE870B07029BFCDB2DCE28D959F2815B16F81798,
    0x483ADA7726A3C4655DA4FBFC0E1108A8FD17B448A68554199C47D08FFB10D4B8,
)

Point = Optional[Tuple[int, int]]

BECH32_CHARSET = "qpzry9x8gf2tvdw0s3jn54khce6mua7l"
BECH32_GEN = (0x3B6A57B2, 0x26508E6D, 0x1EA119FA, 0x3D4233DD, 0x2A1462B3)


def _point_add(p1: Point, p2: Point) -> Point:
    if p1 is None:
        return p2
    if p2 is None:
        return p1
    x1, y1 = p1
    x2, y2 = p2
    if x1 == x2 and y1 != y2:
        return None
    if x1 == x2:
        lam = (3 * x1 * x1) * pow(2 * y1, SECP_P - 2, SECP_P) % SECP_P
    else:
        lam = (y2 - y1) * pow((x2 - x1) % SECP_P, SECP_P - 2, SECP_P) % SECP_P
    x3 = (lam * lam - x1 - x2) % SECP_P
    y3 = (lam * (x1 - x3) - y1) % SECP_P
    return (x3, y3)


def _point_mul(k: int, point: Point) -> Point:
    result: Point = None
    addend = point
    k %= SECP_N
    while k:
        if k & 1:
            result = _point_add(result, addend)
        addend = _point_add(addend, addend)
        k >>= 1
    return result


def _tagged_hash(tag: str, msg: bytes) -> bytes:
    tag_hash = hashlib.sha256(tag.encode("ascii")).digest()
    return hashlib.sha256(tag_hash + tag_hash + msg).digest()


def _lift_x(x: int) -> Optional[Tuple[int, int]]:
    if x >= SECP_P:
        return None
    y_sq = (pow(x, 3, SECP_P) + 7) % SECP_P
    y = pow(y_sq, (SECP_P + 1) // 4, SECP_P)
    if y * y % SECP_P != y_sq:
        return None
    if y % 2:
        y = SECP_P - y
    return (x, y)


def pubkey_from_secret(secret: int) -> bytes:
    """Return the 32-byte x-only BIP-340 public key for `secret`."""
    if not 1 <= secret < SECP_N:
        raise ValueError("secret key out of secp256k1 range")
    point = _point_mul(secret, SECP_G)
    if point is None:
        raise ValueError("invalid secret key")
    return point[0].to_bytes(32, "big")


def schnorr_sign(msg: bytes, secret: int, aux_rand: bytes = b"") -> bytes:
    """Produce a 64-byte BIP-340 Schnorr signature for a 32-byte `msg`."""
    if len(msg) != 32:
        raise ValueError("BIP-340 message must be 32 bytes")
    if len(aux_rand) != 32:
        aux_rand = bytes(32)
    pk = pubkey_from_secret(secret)
    point = _point_mul(secret, SECP_G)
    assert point is not None
    d = secret if point[1] % 2 == 0 else SECP_N - secret
    t = (d ^ int.from_bytes(_tagged_hash("BIP0340/aux", aux_rand), "big")).to_bytes(
        32, "big"
    )
    k0 = int.from_bytes(_tagged_hash("BIP0340/nonce", t + pk + msg), "big") % SECP_N
    if k0 == 0:
        raise ValueError("BIP-340 nonce generation failed")
    r_point = _point_mul(k0, SECP_G)
    assert r_point is not None
    k = k0 if r_point[1] % 2 == 0 else SECP_N - k0
    e = (
        int.from_bytes(
            _tagged_hash(
                "BIP0340/challenge",
                r_point[0].to_bytes(32, "big") + pk + msg,
            ),
            "big",
        )
        % SECP_N
    )
    s = (k + e * d) % SECP_N
    return r_point[0].to_bytes(32, "big") + s.to_bytes(32, "big")


def schnorr_verify(msg: bytes, pubkey: bytes, signature: bytes) -> bool:
    """Verify a BIP-340 Schnorr signature (used by tests and relay inputs)."""
    if len(msg) != 32 or len(pubkey) != 32 or len(signature) != 64:
        return False
    try:
        point = _lift_x(int.from_bytes(pubkey, "big"))
        if point is None:
            return False
        r = int.from_bytes(signature[:32], "big")
        s = int.from_bytes(signature[32:], "big")
        if r >= SECP_P or s >= SECP_N:
            return False
        e = (
            int.from_bytes(
                _tagged_hash(
                    "BIP0340/challenge",
                    signature[:32] + pubkey + msg,
                ),
                "big",
            )
            % SECP_N
        )
        r_point = _point_add(
            _point_mul(s, SECP_G),
            _point_mul(SECP_N - e, point),
        )
        if r_point is None or r_point[1] % 2 != 0:
            return False
        return r_point[0] == r
    except Exception:
        return False


# ---------------------------------------------------------------------------
# NIP-19 bech32 / keys
# ---------------------------------------------------------------------------


def _bech32_polymod(values: Sequence[int]) -> int:
    chk = 1
    for value in values:
        top = chk >> 25
        chk = ((chk & 0x1FFFFFF) << 5) ^ value
        for i in range(5):
            if (top >> i) & 1:
                chk ^= BECH32_GEN[i]
    return chk


def _bech32_hrp_expand(hrp: str) -> List[int]:
    return [ord(c) >> 5 for c in hrp] + [0] + [ord(c) & 31 for c in hrp]


def _convertbits(data: Sequence[int], frombits: int, tobits: int, pad: bool) -> Optional[List[int]]:
    acc = 0
    bits = 0
    ret: List[int] = []
    maxv = (1 << tobits) - 1
    for value in data:
        if value < 0 or value >> frombits:
            return None
        acc = (acc << frombits) | value
        bits += frombits
        while bits >= tobits:
            bits -= tobits
            ret.append((acc >> bits) & maxv)
    if pad:
        if bits:
            ret.append((acc << (tobits - bits)) & maxv)
    elif bits >= frombits or ((acc << (tobits - bits)) & maxv):
        return None
    return ret


def bech32_decode(bech: str) -> Tuple[str, bytes]:
    """Decode a bech32 string, returning `(hrp, payload_bytes)`."""
    if not bech or any(ord(c) < 33 or ord(c) > 126 for c in bech):
        raise ValueError("invalid bech32 string")
    if bech.lower() != bech and bech.upper() != bech:
        raise ValueError("mixed-case bech32 string")
    bech = bech.lower()
    pos = bech.rfind("1")
    if pos < 1 or pos + 7 > len(bech):
        raise ValueError("invalid bech32 separator")
    hrp = bech[:pos]
    data: List[int] = []
    for char in bech[pos + 1 :]:
        idx = BECH32_CHARSET.find(char)
        if idx < 0:
            raise ValueError(f"invalid bech32 character `{char}`")
        data.append(idx)
    if _bech32_polymod(_bech32_hrp_expand(hrp) + data) != 1:
        raise ValueError("invalid bech32 checksum")
    payload = data[:-6]
    converted = _convertbits(payload, 5, 8, False)
    if converted is None:
        raise ValueError("invalid bech32 padding")
    return hrp, bytes(converted)


def parse_secret_key(raw: str) -> int:
    """Parse an `nsec1...` or 64-hex secret key into an integer."""
    value = raw.strip()
    if value.startswith("nsec1"):
        hrp, payload = bech32_decode(value)
        if hrp != "nsec" or len(payload) != 32:
            raise ValueError("invalid NIP-19 nsec key")
        secret = int.from_bytes(payload, "big")
    else:
        try:
            payload = bytes.fromhex(value)
        except ValueError as exc:
            raise ValueError("secret key must be nsec1... or 64-hex") from exc
        if len(payload) != 32:
            raise ValueError("secret key must be 32 bytes")
        secret = int.from_bytes(payload, "big")
    if not 1 <= secret < SECP_N:
        raise ValueError("secret key out of secp256k1 range")
    return secret


class NostrKey:
    """Nostr keypair wrapper; never exposes or logs the secret."""

    def __init__(self, secret: int) -> None:
        if not 1 <= secret < SECP_N:
            raise ValueError("secret key out of secp256k1 range")
        self._secret = secret
        self.pubkey_bytes = pubkey_from_secret(secret)

    @property
    def pubkey_hex(self) -> str:
        return self.pubkey_bytes.hex()

    def sign_digest(self, msg: bytes, aux_rand: bytes = b"") -> bytes:
        return schnorr_sign(msg, self._secret, aux_rand)

    def __repr__(self) -> str:  # never leak secret material
        return f"NostrKey(pubkey={self.pubkey_hex[:16]}...)"


def load_key(nsec_or_hex: Optional[str] = None) -> NostrKey:
    """Load a key from argument/env (`BITOS_AI_NOSTR_NSEC` or `BITOS_NOSTR_NSEC`)."""
    raw = (nsec_or_hex or "").strip()
    if not raw:
        raw = (os.environ.get("BITOS_AI_NOSTR_NSEC") or "").strip()
    if not raw:
        raw = (os.environ.get("BITOS_NOSTR_NSEC") or "").strip()
    if not raw:
        raise ValueError(
            "provider secret key required: pass --nsec or set BITOS_AI_NOSTR_NSEC"
        )
    return NostrKey(parse_secret_key(raw))


# ---------------------------------------------------------------------------
# NIP-01 event signing / verification
# ---------------------------------------------------------------------------


def compute_event_id(event: Mapping[str, Any]) -> str:
    canonical = json.dumps(
        [
            0,
            str(event["pubkey"]),
            int(event["created_at"]),
            int(event["kind"]),
            event.get("tags") or [],
            str(event.get("content", "")),
        ],
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def sign_event(
    key: NostrKey,
    template: Mapping[str, Any],
    *,
    created_at: Optional[int] = None,
    aux_rand: bytes = b"",
) -> Dict[str, Any]:
    """Sign an event template (`kind`, `tags`, `content`), returning NIP-01 JSON."""
    kind = int(template.get("kind", 0))
    if kind <= 0:
        raise ValueError("event kind must be > 0")
    tags = [list(tag) for tag in (template.get("tags") or [])]
    content = str(template.get("content", ""))
    timestamp = int(created_at if created_at is not None else template.get("created_at") or 0)
    if timestamp <= 0:
        timestamp = int(time.time())
    event: Dict[str, Any] = {
        "id": "",
        "pubkey": key.pubkey_hex,
        "created_at": timestamp,
        "kind": kind,
        "tags": tags,
        "content": content,
        "sig": "",
    }
    event_id = compute_event_id(event)
    event["id"] = event_id
    event["sig"] = key.sign_digest(bytes.fromhex(event_id), aux_rand=aux_rand).hex()
    return event


def verify_event(event: Mapping[str, Any]) -> bool:
    """Verify a signed NIP-01 event's ID and BIP-340 signature."""
    try:
        event_id = str(event["id"])
        if compute_event_id(event) != event_id:
            return False
        pubkey = bytes.fromhex(str(event["pubkey"]))
        sig = bytes.fromhex(str(event["sig"]))
        return schnorr_verify(bytes.fromhex(event_id), pubkey, sig)
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Minimal WebSocket relay client (RFC 6455, text frames)
# ---------------------------------------------------------------------------


class RelayError(Exception):
    """Raised when a Nostr relay connection fails."""


class RelayConnection:
    """Minimal blocking WebSocket connection to a single Nostr relay."""

    def __init__(self, url: str, timeout: float = 10.0) -> None:
        self.url = url.strip()
        self.timeout = timeout
        self.sock: Optional[socket.socket] = None
        self._buffer = bytearray()
        self.inbox: Deque[List[Any]] = deque()

    def connect(self) -> None:
        parsed = urlparse(self.url)
        if parsed.scheme not in ("ws", "wss"):
            raise RelayError(f"unsupported relay scheme in `{self.url}`")
        if not parsed.hostname:
            raise RelayError(f"relay URL missing host: `{self.url}`")
        port = parsed.port or (443 if parsed.scheme == "wss" else 80)
        path = parsed.path or "/"
        if parsed.query:
            path += "?" + parsed.query
        raw = socket.create_connection((parsed.hostname, port), timeout=self.timeout)
        if parsed.scheme == "wss":
            ctx = ssl.create_default_context()
            raw = ctx.wrap_socket(raw, server_hostname=parsed.hostname)
        self.sock = raw
        ws_key = base64.b64encode(os.urandom(16)).decode("ascii")
        host_header = parsed.hostname if parsed.port is None else f"{parsed.hostname}:{port}"
        request = (
            f"GET {path} HTTP/1.1\r\n"
            f"Host: {host_header}\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            f"Sec-WebSocket-Key: {ws_key}\r\n"
            "Sec-WebSocket-Version: 13\r\n\r\n"
        )
        raw.sendall(request.encode("ascii"))
        header = bytearray()
        while b"\r\n\r\n" not in header:
            chunk = raw.recv(4096)
            if not chunk:
                raise RelayError(f"relay `{self.url}` closed during handshake")
            header.extend(chunk)
            if len(header) > 65536:
                raise RelayError("relay handshake response too large")
        head, _, rest = bytes(header).partition(b"\r\n\r\n")
        status_line = head.split(b"\r\n", 1)[0].decode("latin-1", errors="replace")
        if " 101 " not in status_line:
            raise RelayError(f"relay `{self.url}` rejected websocket upgrade: {status_line}")
        if rest:
            self._buffer.extend(rest)

    def _require_socket(self) -> socket.socket:
        if self.sock is None:
            raise RelayError("relay not connected")
        return self.sock

    def _send_frame(self, opcode: int, payload: bytes) -> None:
        sock = self._require_socket()
        header = bytearray([0x80 | opcode])
        length = len(payload)
        if length < 126:
            header.append(0x80 | length)
        elif length < 65536:
            header.append(0x80 | 126)
            header.extend(struct.pack("!H", length))
        else:
            header.append(0x80 | 127)
            header.extend(struct.pack("!Q", length))
        mask = os.urandom(4)
        header.extend(mask)
        masked = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
        sock.sendall(bytes(header) + masked)

    def _recv_exact(self, n: int, deadline: Optional[float] = None) -> Optional[bytes]:
        sock = self._require_socket()
        while len(self._buffer) < n:
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
                sock.settimeout(remaining)
            else:
                sock.settimeout(self.timeout)
            try:
                chunk = sock.recv(4096)
            except socket.timeout:
                return None
            if not chunk:
                raise RelayError(f"relay `{self.url}` closed connection")
            self._buffer.extend(chunk)
        out = bytes(self._buffer[:n])
        del self._buffer[:n]
        return out

    def _recv_frame(self, deadline: Optional[float] = None) -> Optional[Tuple[bool, int, bytes]]:
        first = self._recv_exact(2, deadline)
        if first is None:
            return None
        b1, b2 = first[0], first[1]
        fin = bool(b1 & 0x80)
        opcode = b1 & 0x0F
        masked = bool(b2 & 0x80)
        length = b2 & 0x7F
        if length == 126:
            ext = self._recv_exact(2, deadline)
            if ext is None:
                return None
            length = struct.unpack("!H", ext)[0]
        elif length == 127:
            ext = self._recv_exact(8, deadline)
            if ext is None:
                return None
            length = struct.unpack("!Q", ext)[0]
        mask = b""
        if masked:
            raw_mask = self._recv_exact(4, deadline)
            if raw_mask is None:
                return None
            mask = raw_mask
        payload = self._recv_exact(length, deadline) if length else b""
        if payload is None:
            return None
        if masked:
            payload = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
        return fin, opcode, payload

    def send_text(self, text: str) -> None:
        self._send_frame(0x1, text.encode("utf-8"))

    def send_json(self, message: Any) -> None:
        self.send_text(json.dumps(message, ensure_ascii=False, separators=(",", ":")))

    def recv_json(self, timeout: float = 1.0) -> Optional[List[Any]]:
        if self.inbox:
            return self.inbox.popleft()
        deadline = time.monotonic() + max(timeout, 0.001)
        fragments = bytearray()
        while True:
            frame = self._recv_frame(deadline)
            if frame is None:
                return None
            fin, opcode, payload = frame
            if opcode == 0x9:  # ping -> pong
                self._send_frame(0xA, payload)
                continue
            if opcode == 0xA:  # pong
                continue
            if opcode == 0x8:  # close
                raise RelayError(f"relay `{self.url}` closed websocket")
            if opcode in (0x1, 0x0):
                fragments.extend(payload)
                if not fin:
                    # Continue reading until final frame with remaining deadline.
                    while True:
                        next_frame = self._recv_frame(deadline)
                        if next_frame is None:
                            return None
                        nfin, nopcode, npayload = next_frame
                        if nopcode == 0x9:
                            self._send_frame(0xA, npayload)
                            continue
                        fragments.extend(npayload)
                        if nfin:
                            break
                try:
                    parsed = json.loads(bytes(fragments).decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    raise RelayError(f"invalid relay JSON: {exc}") from exc
                if isinstance(parsed, list):
                    return parsed
                continue
            # Ignore binary frames / unknown opcodes.
            continue

    def close(self) -> None:
        if self.sock is not None:
            try:
                self._send_frame(0x8, b"")
            except Exception:
                pass
            try:
                self.sock.close()
            except Exception:
                pass
            self.sock = None


def resolve_relays(explicit: Optional[Sequence[str]] = None) -> List[str]:
    """Resolve relay URLs from repeated args or `BITOS_AI_NOSTR_RELAYS`."""
    raw: List[str] = []
    if explicit:
        for item in explicit:
            raw.extend(str(item).split(","))
    if not raw:
        env = os.environ.get("BITOS_AI_NOSTR_RELAYS", "")
        raw = env.split(",")
    relays: List[str] = []
    for item in raw:
        url = item.strip()
        if url and url not in relays:
            relays.append(url)
    if not relays:
        raise ValueError(
            "at least one relay required: pass --relay or set BITOS_AI_NOSTR_RELAYS"
        )
    return relays


# ---------------------------------------------------------------------------
# Relay publish / worker loop
# ---------------------------------------------------------------------------


def publish_events(
    relays: Sequence[str],
    events: Sequence[Mapping[str, Any]],
    *,
    wait_ok: bool = True,
    timeout: float = 5.0,
) -> List[Tuple[str, bool, str]]:
    """Publish signed events to relays, returning `(relay, accepted, detail)`."""
    results: List[Tuple[str, bool, str]] = []
    for url in relays:
        conn = RelayConnection(url)
        try:
            conn.connect()
            for event in events:
                if verify_event(event) is False:
                    raise ValueError("refusing to publish event with invalid id/sig")
                conn.send_json(["EVENT", event])
            if wait_ok:
                expected = {str(e["id"]) for e in events}
                deadline = time.monotonic() + timeout
                while expected and time.monotonic() < deadline:
                    message = conn.recv_json(timeout=min(0.25, max(deadline - time.monotonic(), 0.01)))
                    if message is None:
                        continue
                    if message and message[0] == "OK" and len(message) >= 3 and message[1] in expected:
                        expected.discard(str(message[1]))
                        results.append((url, bool(message[2]), str(message[3]) if len(message) > 3 else ""))
                    elif message and message[0] == "NOTICE":
                        results.append((url, False, str(message[1]) if len(message) > 1 else ""))
                for event_id in expected:
                    results.append((url, False, f"no OK for event {event_id} within {timeout}s"))
            else:
                results.append((url, True, "sent"))
        except Exception as exc:
            results.append((url, False, str(exc)))
        finally:
            conn.close()
    return results


def _prepare_advertisement(key: NostrKey, template: Mapping[str, Any]) -> Dict[str, Any]:
    prepared = dict(template)
    prepared["pubkey"] = key.pubkey_hex
    content = str(prepared.get("content", ""))
    try:
        parsed = json.loads(content)
        if isinstance(parsed, dict):
            parsed["node_pubkey"] = key.pubkey_hex
            content = json.dumps(parsed, ensure_ascii=False, separators=(",", ":"))
    except (TypeError, json.JSONDecodeError):
        pass
    prepared["content"] = content
    return sign_event(key, prepared)


def run_relay_worker(
    key: NostrKey,
    relays: Sequence[str],
    advertisement_template: Mapping[str, Any],
    subscription_filter: Mapping[str, Any],
    handle_request: Callable[[Dict[str, Any]], Iterable[Mapping[str, Any]] | Mapping[str, Any]],
    *,
    max_events: Optional[int] = None,
    sub_id: str = "bitos-sidecar",
    poll_timeout: float = 1.0,
    publish_advertisement: bool = True,
) -> int:
    """Advertise `kind: 31990`, poll relays for requests, sign/publish results.

    Returns the number of request events handled.
    """
    advertisement = _prepare_advertisement(key, advertisement_template)
    connections: List[RelayConnection] = []
    for url in relays:
        conn = RelayConnection(url)
        try:
            conn.connect()
            if publish_advertisement:
                conn.send_json(["EVENT", advertisement])
            conn.send_json(["REQ", sub_id, dict(subscription_filter)])
            connections.append(conn)
            print(f"connected relay {url} as {key.pubkey_hex[:16]}...", file=sys.stderr)
        except Exception as exc:
            print(f"warning: failed to connect relay {url}: {exc}", file=sys.stderr)
            conn.close()
    if not connections:
        raise RelayError("no relay connections available")

    handled_ids: set[str] = set()
    handled = 0
    try:
        while max_events is None or handled < max_events:
            saw_message = False
            for conn in list(connections):
                try:
                    message = conn.recv_json(timeout=poll_timeout)
                except RelayError as exc:
                    print(f"warning: relay {conn.url} error: {exc}", file=sys.stderr)
                    conn.close()
                    connections.remove(conn)
                    continue
                if message is None:
                    continue
                saw_message = True
                if not message:
                    continue
                msg_type = message[0]
                if msg_type == "EVENT" and len(message) >= 3:
                    event = message[2]
                    if not isinstance(event, dict):
                        continue
                    if int(event.get("kind", 0)) != 5000:
                        continue
                    event_id = str(event.get("id", ""))
                    if not event_id or event_id in handled_ids:
                        continue
                    if not verify_event(event):
                        print(f"skipping event with invalid signature: {event_id}", file=sys.stderr)
                        continue
                    handled_ids.add(event_id)
                    try:
                        outputs = handle_request(event)
                        if isinstance(outputs, Mapping):
                            outputs = [outputs]
                        signed_outputs = []
                        for output in outputs:
                            signed = sign_event(key, output)
                            signed_outputs.append(signed)
                        for out_event in signed_outputs:
                            for peer in list(connections):
                                try:
                                    peer.send_json(["EVENT", out_event])
                                except Exception as exc:
                                    print(
                                        f"warning: failed to publish to {peer.url}: {exc}",
                                        file=sys.stderr,
                                    )
                    except Exception as exc:
                        print(f"failed to process request {event_id}: {exc}", file=sys.stderr)
                    handled += 1
                elif msg_type == "OK" and len(message) >= 4:
                    if not message[2]:
                        print(f"relay rejected event: {message[3]}", file=sys.stderr)
                elif msg_type == "NOTICE" and len(message) >= 2:
                    print(f"relay notice: {message[1]}", file=sys.stderr)
            if not saw_message:
                if not connections:
                    raise RelayError("all relay connections closed")
    finally:
        for conn in connections:
            conn.close()
    return handled


def add_relay_arguments(parser: Any) -> None:
    """Attach standard `--relay`, `--nsec`, `--serve`, `--max-events` flags."""
    parser.add_argument(
        "--relay",
        action="append",
        default=None,
        help="Nostr relay URL (repeatable; env BITOS_AI_NOSTR_RELAYS)",
    )
    parser.add_argument(
        "--nsec",
        default=None,
        help="Provider nsec1... or 64-hex secret (env BITOS_AI_NOSTR_NSEC; never logged)",
    )
    parser.add_argument(
        "--serve",
        action="store_true",
        help="Run the relay worker loop: advertise kind 31990 and process kind 5000 jobs",
    )
    parser.add_argument(
        "--max-events",
        type=int,
        default=None,
        help="Stop after handling N requests in --serve mode (default: unlimited)",
    )


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------


def _self_test() -> None:
    # BIP-340 test vector 0.
    secret = 3
    pk = pubkey_from_secret(secret)
    assert pk.hex().upper() == "F9308A019258C31049344F85F89D5229B531C845836F99B08601F113BCE036F9"
    msg = bytes(32)
    sig = schnorr_sign(msg, secret, bytes(32))
    assert sig.hex().upper() == (
        "E907831F80848D1069A5371B402410364BDF1C5F8307B0084C55F1CE2DCA8215"
        "25F66A4A85EA8B71E482A74F382D2CE5EBEEE8FDB2172F477DF4900D310536C0"
    )
    assert schnorr_verify(msg, pk, sig)
    assert not schnorr_verify(msg, pk, bytes(sig[:-1]) + bytes([sig[-1] ^ 1]))

    key = NostrKey(secret)
    event_template = {
        "kind": 31990,
        "tags": [["d", "bitos-ai-node"], ["service", "ocr"]],
        "content": json.dumps({"service_types": ["ocr"]}, separators=(",", ":")),
    }
    event = sign_event(key, event_template, created_at=1_700_000_000)
    assert verify_event(event)
    assert event["pubkey"] == key.pubkey_hex
    tampered = dict(event, content=event["content"] + "x")
    assert not verify_event(tampered)

    # NIP-19 nsec round-trip against a known nsec1 vector (secret = 3).
    payload = (3).to_bytes(32, "big")
    data5 = _convertbits(list(payload), 8, 5, True)
    assert data5 is not None
    hrp_expand = _bech32_hrp_expand("nsec")
    values = data5 + [0] * 6
    polymod = _bech32_polymod(hrp_expand + values) ^ 1
    checksum = [(polymod >> 5 * (5 - i)) & 31 for i in range(6)]
    nsec = "nsec1" + "".join(BECH32_CHARSET[d] for d in data5 + checksum)
    assert parse_secret_key(nsec) == 3

    print("nostr_common self-test OK: BIP-340 sign/verify, NIP-01 event id/sig, nsec decode")


def self_test() -> None:
    """Run offline BIP-340 / NIP-01 / NIP-19 self-tests."""
    _self_test()


if __name__ == "__main__":
    self_test()
