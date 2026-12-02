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
import io
import json
import os
import re
import wave
from pathlib import Path

import numpy as np
import webrtcvad

SPEECH_RATE = 16000
LEAST_CLIP_RATE = 8000            # a clip outside these rates is no recording a browser makes
MOST_CLIP_RATE = 96000
ASK_DETAIL_CHARACTERS = 4000      # past this an ask's literal form is cut, and the cut is said
VOICE_FRAME_MS = 30               # the detector takes frames of 10, 20 or 30 ms
VOICE_DETECTOR_STRICTNESS = 2     # 0 takes the most for a voice, 3 the least
ROOM_HEADER = "x-backtalk-room"
LOGIN_HEADER = "tailscale-user-login"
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
      Tailscale and must carry an allowed login, on the tailnet name;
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
        host = tailnet_host(headers.get("host"))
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


def literal_ask(tool_name: str, tool_input) -> str:
    """The whole of what an ask would let the agent do, for the page to show as text.

    The agent writes tool_input itself, so nothing is summarised here: a
    command keeps its newlines, a path is shown after `~` and `..` are
    worked out, and any other tool shows its whole input. Past
    ASK_DETAIL_CHARACTERS the text is cut, and the cut is said on its own line.
    """
    given = tool_input or {}
    path = str(given.get("file_path") or given.get("notebook_path") or "")
    if tool_name == "Bash":
        text = str(given.get("command", ""))
    elif tool_name in ("Write", "Edit", "MultiEdit", "NotebookEdit") and path:
        text = os.path.normpath(os.path.expanduser(path))
    else:
        text = json.dumps(given, indent=1, sort_keys=True, default=str)
    if len(text) > ASK_DETAIL_CHARACTERS:
        text = f"{text[:ASK_DETAIL_CHARACTERS]}\n… and {len(text) - ASK_DETAIL_CHARACTERS} more characters"
    return text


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

    def inside(folder) -> bool:
        try:
            return path.is_relative_to(Path(folder).expanduser().resolve())
        except (OSError, RuntimeError, ValueError):
            return False

    if any(inside(folder) for folder in hidden_dirs or [] if folder):
        return None
    return path if any(inside(folder) for folder in show_dirs or [] if folder) else None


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
    cleaned = re.sub(r"[`*_#]|<<|>>", "", text or "")
    return re.sub(r"\s+", " ", cleaned).strip()
