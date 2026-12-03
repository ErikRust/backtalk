# backtalk: talk to your Claude Code agent out loud.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published
# by the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# SPDX-License-Identifier: AGPL-3.0-or-later
"""The room's decisions that need no server, no model and no audio device.

web.py serves the room. Everything here is a pure function, so
tests/test_room.py proves it with the standard library alone: who may
come in, which files may be shown, how an ask is put in words, and how
audio and names are read.
"""
import hashlib
import hmac
import io
import re
import wave
from http.cookies import CookieError, SimpleCookie
from pathlib import Path

import numpy as np
import webrtcvad

SPEECH_RATE = 16000
LEAST_CLIP_RATE = 8000            # a clip outside these rates is no recording a browser makes
MOST_CLIP_RATE = 96000
MOST_CLIP_SECONDS = 60            # a longer clip is refused before it is resampled
DEVICE_COOKIE = "room_device"     # holds the token a paired device was given
PAIRING_MINUTES = 10              # how long a pairing link stays open
READING_TOOLS = ("Read", "Glob", "Grep")
MESSAGING_TOOLS = ("ListAgents", "SendMessage")
ROOM_TOOLS = (*READING_TOOLS, "WebSearch", *MESSAGING_TOOLS)   # every built-in tool the room's agent is given
STAGE_TOOL_PREFIX = "mcp__room__"                               # the room's own show and draw tools
HAND_OVER = ("The room has no tool that changes anything. Hand this to the session on the machine suited to it, "
             "with SendMessage, and tell the person you have.")
OUTSIDE = "That is outside the folders the room reads from. Another session can look at it."
SENTENCE_END = re.compile(r"(?<=[.!?])\s")
VOICE_FRAME_MS = 30               # the detector takes frames of 10, 20 or 30 ms
VOICE_DETECTOR_STRICTNESS = 2     # 0 takes the most for a voice, 3 the least
ROOM_HEADER = "x-backtalk-room"
LOGIN_HEADER = "tailscale-user-login"
FORWARDED_HOST_HEADER = "x-forwarded-host"   # tailscale serve sets it to the name the browser asked for
IMAGE_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
               ".webp": "image/webp", ".gif": "image/gif", ".svg": "image/svg+xml"}
SHARED_TYPES = dict(IMAGE_TYPES, **{".pdf": "application/pdf", ".txt": "text/plain",
                                    ".md": "text/markdown"})


def local_hosts(port: int) -> set[str]:
    """The Host values of a browser on this machine itself."""
    return {f"127.0.0.1:{port}", f"localhost:{port}"}


def tailnet_host(value: str) -> str:
    """A Host as the room compares it: without case, and without the HTTPS port a client may name."""
    host = (value or "").strip().lower()
    return host[:-len(":443")] if host.endswith(":443") else host


def refusal_of_request(headers: dict, port: int, allowed_hosts, allowed_logins,
                       needs_room_header: bool, local_door: bool) -> str | None:
    """Why a request is refused, or None when it may come in.

    `headers` has lower-case names. The room has two doors, and a request
    is checked against the one the room was started with:
    - the socket door (local_door False) is a Unix socket that only this
      user and `tailscale serve` can open, so every visitor arrives through
      Tailscale and must carry an allowed login, on the tailnet name.
      serve hands a Unix socket the Host "localhost" and puts the name the
      browser asked for in X-Forwarded-Host, overwriting any the browser
      sent, so at this door that header is the name checked;
    - the local door (local_door True) is 127.0.0.1, for trying the room on
      this machine, so the Host must be a local one and a login header is
      refused, since it means serve was pointed at the port.
    At either door, the Host check stops a web page that points its own
    name at this machine (DNS rebinding), the Origin check stops another
    site's page from posting here, and the room's own header, which a plain
    form or image tag on another site cannot add, must be on every call
    that changes or reveals anything.
    """
    if local_door:
        host = (headers.get("host") or "").strip().lower()
        if host not in local_hosts(port):
            return "this address is not one the room answers on"
        scheme = "http"
    else:
        host = tailnet_host(headers.get(FORWARDED_HOST_HEADER) or headers.get("host"))
        if host not in {tailnet_host(name) for name in allowed_hosts or []}:
            return "this address is not one the room answers on"
        scheme = "https"
    if "origin" in headers and headers["origin"].strip().lower() != f"{scheme}://{host}":
        return "the request came from another site's page"
    if needs_room_header and headers.get(ROOM_HEADER) != "1":
        return "the request did not come from the room's own page"
    if local_door:
        if LOGIN_HEADER in headers:
            return "a visitor through Tailscale must come in by the socket, not the local port"
        return None
    login = (headers.get(LOGIN_HEADER) or "").strip().lower()
    if not login:
        return "a visitor must arrive through Tailscale with a login"
    if login not in {name.strip().lower() for name in allowed_logins or []}:
        return "this Tailscale login is not allowed into the room"
    return None


def secret_hash(secret: str) -> str:
    """What the room keeps of a pairing key or a device's token: its SHA-256, never the secret itself."""
    return hashlib.sha256((secret or "").encode()).hexdigest()


def cookie_value(cookie_header: str, name: str) -> str:
    """One cookie's value out of a Cookie header, or "" when it is absent or the header cannot be read."""
    try:
        cookies = SimpleCookie(cookie_header or "")
    except CookieError:
        return ""
    return cookies[name].value if name in cookies else ""


def is_paired(cookie_header: str, device_hashes) -> bool:
    """Whether a request comes from a device that was paired with the room.

    The Tailscale login says who the visitor is, and not which program on
    their device is asking: another user or a container on the same machine
    can carry the same login. A paired device also holds a token the room
    gave it once, through a link shown only in the room's own terminal.
    """
    token = cookie_value(cookie_header, DEVICE_COOKIE)
    if not token:
        return False
    held = secret_hash(token)
    return any(hmac.compare_digest(held, known) for known in device_hashes or [])


def pairing_refusal(key: str, pairing, now: float) -> str | None:
    """Why a pairing link is refused, or None when it pairs. `pairing` is the open link as stored, or None."""
    if not pairing:
        return "no pairing link is open"
    if now > float(pairing.get("expires", 0)):
        return "the pairing link has run out"
    if not key or not hmac.compare_digest(secret_hash(key), str(pairing.get("hash", ""))):
        return "the pairing key is wrong"
    return None


def inside_any(target: str, folders) -> bool:
    """Whether a path, once `~`, `..` and symlinks are worked out, lies inside one of the folders."""
    try:
        path = Path(target).expanduser().resolve()
    except (OSError, RuntimeError, ValueError):
        return False
    for folder in folders or []:
        try:
            if folder and path.is_relative_to(Path(folder).expanduser().resolve()):
                return True
        except (OSError, RuntimeError, ValueError):
            continue
    return False


def tool_refusal(tool_name: str, tool_input, reading_dirs, hidden_dirs, session_dir: str) -> str | None:
    """Why the room's agent may not use a tool, or None when it may.

    The room's agent talks, reads, shows and hands work to other sessions.
    It has no tool that changes anything, so the page has nothing to ask
    the person to approve, and a page or file that misleads the agent
    cannot make it act. Reading stays inside the folders the room reads
    from, and out of the hidden ones.
    """
    if tool_name in MESSAGING_TOOLS or tool_name == "WebSearch" or tool_name.startswith(STAGE_TOOL_PREFIX):
        return None
    if tool_name not in READING_TOOLS:
        return HAND_OVER
    given = tool_input or {}
    if tool_name == "Read":
        target = str(given.get("file_path") or "")
        if target.startswith("/") and inside_any(target, reading_dirs) and not inside_any(target, hidden_dirs):
            return None
        return OUTSIDE
    # A search looks through everything under its root, so the root must hold no hidden folder either.
    pattern = str(given.get("pattern") or "")
    root = str(given.get("path") or session_dir)
    if tool_name == "Glob":
        if ".." in pattern or "{" in pattern:
            return OUTSIDE   # a pattern that climbs or branches could list names outside its root
        if pattern.startswith("/"):
            root = re.split(r"[*?\[]", pattern, maxsplit=1)[0]   # the fixed start of the pattern says where it looks
        elif pattern.startswith("~"):
            return OUTSIDE
    if not root.startswith("/") or not inside_any(root, reading_dirs) or inside_any(root, hidden_dirs):
        return OUTSIDE
    if any(inside_any(hidden, [root]) for hidden in hidden_dirs or [] if hidden):
        return "That search would look inside a folder the room does not read. Search a folder beside it."
    return None


def deny_rules(hidden_dirs) -> list[str]:
    """The permission rules that keep the session's own reading tools out of the hidden folders.

    tool_refusal is asked only about calls the session wants leave for, and
    it wants none for a read inside its own working folder. These rules are
    handed to the session at its start, and it applies them to every read
    and search itself.
    """
    rules = []
    for folder in hidden_dirs or []:
        if not folder:
            continue
        path = Path(folder).expanduser().resolve()
        rules.extend(f"{tool}(/{path}/**)" for tool in READING_TOOLS)   # a leading // marks a path from the root
    return rules


def too_wide(open_dirs, home: str) -> str | None:
    """The first of the room's folders that is the home folder or holds it, or None.

    A home folder holds keys and logins, and the room's agent may read and
    pass on whatever its folders hold, so the room does not start on one.
    """
    for folder in open_dirs or []:
        if folder and inside_any(home, [folder]):
            return str(folder)
    return None


def utterance_text(content) -> str:
    """The plain words of a message the session echoes back, whether it holds them as text or as blocks of text."""
    if isinstance(content, str):
        return content.strip()
    return "".join(getattr(block, "text", "") or "" for block in content or []).strip()


class Sentences:
    """This collects text as it streams in and gives it back a whole sentence at a time, for the voice."""

    def __init__(self):
        self.unsaid = ""

    def add(self, text: str) -> list[str]:
        """Takes the next piece of text and returns the sentences it completed."""
        self.unsaid += text or ""
        whole = []
        while (end := SENTENCE_END.search(self.unsaid)):
            sentence, self.unsaid = self.unsaid[:end.end()].strip(), self.unsaid[end.end():]
            if sentence:
                whole.append(sentence)
        return whole

    def rest(self) -> list[str]:
        """Returns what is left as a last sentence, at the end of a stretch of speech."""
        left, self.unsaid = self.unsaid.strip(), ""
        return [left] if left else []


def speech_from_wav(data: bytes) -> np.ndarray:
    """A WAV clip from the page as int16 mono samples at SPEECH_RATE.

    It takes 16-bit PCM only. A stereo clip keeps its first channel, and
    a clip at another rate is resampled, since a phone's browser does not
    always honour the rate it was asked for. Raises ValueError otherwise,
    and for a rate outside LEAST_CLIP_RATE to MOST_CLIP_RATE, which would
    make the resampling ask for an absurd number of samples.
    """
    try:
        with wave.open(io.BytesIO(data), "rb") as clip:
            if clip.getsampwidth() != 2:
                raise ValueError("the clip is not 16-bit audio")
            channels, rate = clip.getnchannels(), clip.getframerate()
            if not LEAST_CLIP_RATE <= rate <= MOST_CLIP_RATE:
                raise ValueError(f"the clip's rate of {rate} Hz is not one a recording has")
            samples = np.frombuffer(clip.readframes(clip.getnframes()), dtype=np.int16)
    except (wave.Error, EOFError) as error:
        raise ValueError(f"the clip is not a WAV file ({error})") from error
    if channels > 1:
        samples = samples[::channels]
    if samples.size > MOST_CLIP_SECONDS * rate:
        raise ValueError(f"the clip is longer than {MOST_CLIP_SECONDS} seconds")
    if rate != SPEECH_RATE and samples.size:
        wanted = int(round(samples.size * SPEECH_RATE / rate))
        positions = np.linspace(0, samples.size - 1, num=max(wanted, 1))
        samples = np.interp(positions, np.arange(samples.size), samples).astype(np.int16)
    return samples


def seconds_of_voice(samples: np.ndarray) -> float:
    """How much of a clip at SPEECH_RATE a voice detector takes for a voice, in seconds.

    The room drops a clip with too little voice before it reaches the speech
    recogniser, which writes words such as "Thank you." for a noise or a silence.
    """
    detector = webrtcvad.Vad(VOICE_DETECTOR_STRICTNESS)
    frame = SPEECH_RATE * VOICE_FRAME_MS // 1000
    samples = np.asarray(samples, dtype=np.int16)
    voiced = sum(detector.is_speech(samples[start:start + frame].tobytes(), SPEECH_RATE)
                 for start in range(0, samples.size - frame + 1, frame))
    return voiced * VOICE_FRAME_MS / 1000


def wav_from_speech(rate: int, samples: np.ndarray) -> bytes:
    """int16 mono samples as the bytes of a WAV file, for the page to play."""
    clip = io.BytesIO()
    with wave.open(clip, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes(np.asarray(samples, dtype=np.int16).tobytes())
    return clip.getvalue()


def showable_file(target: str, show_dirs, hidden_dirs) -> Path | None:
    """The real path of an image the agent may put on the stage, or None.

    The path is resolved first, so a symlink or a `..` cannot lead out of
    the allowed folders, and a hidden folder wins over an allowed one.
    """
    try:
        path = Path(target).expanduser().resolve(strict=True)
    except (OSError, RuntimeError, ValueError):
        return None
    if not path.is_file() or path.suffix.lower() not in IMAGE_TYPES:
        return None
    if inside_any(str(path), hidden_dirs):
        return None
    return path if inside_any(str(path), show_dirs) else None


def is_web_link(target: str) -> bool:
    return bool(re.match(r"^https?://[^\s/]+", target or ""))


def safe_shared_name(name: str) -> str | None:
    """A file name from the page made safe to save under, or None when its type is not taken."""
    base = (name or "").replace("\\", "/").rsplit("/", 1)[-1]
    stem, dot, suffix = base.rpartition(".")
    suffix = (dot + suffix).lower() if dot else ""
    if suffix not in SHARED_TYPES:
        return None
    stem = re.sub(r"[^A-Za-z0-9_-]+", "-", stem).strip("-")[:60] or "shared"
    return stem + suffix


def words_for_speech(text: str) -> str:
    """A sentence with what a voice cannot say taken out: code ticks, tag brackets and markdown marks."""
    cleaned = re.sub(r"[`*#]|<<|>>", "", text or "").replace("_", " ")   # a name such as SITE_PILOT keeps its words apart
    return re.sub(r"\s+", " ", cleaned).strip()
