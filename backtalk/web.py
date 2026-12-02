# backtalk: talk to your Claude Code agent out loud.
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published
# by the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# SPDX-License-Identifier: AGPL-3.0-or-later
"""The room: a page to talk with the agent, with a stage both sides show things on.

The room is a small server with one protocol, and the page in web/index.html
is its first client. Any later client (glasses, another page) speaks the same
protocol:

  GET  /api/events      one line of JSON per event, for as long as the client listens
  POST /api/talk        a WAV clip of speech; the room transcribes it and starts a turn
  POST /api/say         {"text": ...}, typed in place of spoken
  POST /api/share       a file's bytes, its name in X-Filename; it goes with the next turn
  POST /api/interrupt   stop the agent talking
  GET  /api/file/TOKEN  an image the stage shows
  GET  /pair?key=KEY    pair this device, once, through a link from the room's own terminal

The ears and the mouth are backtalk's own, unchanged: speech goes through
ears.transcribe, and every spoken sentence is rendered by mouth.synth_stream.
The conversation is a WarmBrain that the room reads continuously, so a reply
from another session is spoken when it arrives.

The room's agent talks, reads, shows and hands work to other sessions. It is
given no tool that changes anything (room.ROOM_TOOLS is all it has), so the
page never asks the person to approve an action, and text that misleads the
agent cannot make it act here.

Who may come in is decided twice. The door: by default the server opens no
TCP port and listens on the Unix socket room.sock, in a folder only this user
may enter; another device reaches it through `tailscale serve unix:<socket>`,
which gives it HTTPS and names the visitor. `python -m backtalk.web --local`
listens on 127.0.0.1:room_port instead, for trying the room on this machine.
The device: at either door a request must come from a device paired once
through a link printed by `python -m backtalk.web pair`. room.py holds both
decisions.
"""
import asyncio
import base64
import contextlib
import json
import os
import secrets
import stat
import sys
import time
from datetime import datetime
from pathlib import Path
from urllib.parse import unquote

import numpy as np
import uvicorn
from claude_agent_sdk import (PermissionResultAllow, PermissionResultDeny,
                              create_sdk_mcp_server, tool)
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import (FileResponse, JSONResponse, PlainTextResponse,
                                 RedirectResponse, Response, StreamingResponse)
from starlette.routing import Route

from backtalk import ears, mouth, room
from backtalk.brain import WarmBrain
from backtalk.config import CFG
from backtalk.vlog import log

PAGE = Path(__file__).resolve().parent / "web" / "index.html"
# The page has one inline script and one inline style block, builds its audio worklet and its quiet
# loop from blob addresses, and fetches only its own origin, so nothing else is let in or let frame it.
PAGE_HEADERS = {
    "Cache-Control": "no-store",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "no-referrer",
    "X-Content-Type-Options": "nosniff",
    "Content-Security-Policy": (
        "default-src 'self'; script-src 'unsafe-inline' blob:; style-src 'unsafe-inline'; img-src 'self'; "
        "media-src blob:; connect-src 'self'; worker-src blob:; frame-ancestors 'none'; base-uri 'none'; "
        "form-action 'none'"),
}
MOST_SPEECH_BYTES = 10 * 1024 * 1024
MOST_SHARED_BYTES = 25 * 1024 * 1024
MOST_TEXT_BYTES = 64 * 1024
MOST_SHARED_WAITING = 20   # shared files not yet handed to the agent; past this a share is refused
SEND_WAIT_S = 15         # how long handing the session an utterance may take
ECHO_WAIT_S = 45        # how long the session has to show it took an utterance before the page is told it did not
SESSION_RESTARTS = 3     # how many times a session that stopped is started again before the room gives up
DEVICES_KEPT = 20        # paired devices remembered; the oldest is forgotten past this
DEVICE_DAYS = 365        # how long a device stays paired
NOT_PAIRED = "this device is not paired with the room"
HEARTBEAT_S = 15
LEAST_VOICE_S = 0.3   # a clip with less voice than this is a noise, and starts no turn
EVENTS_KEPT = 60
FILES_KEPT = 200
LISTENER_EVENTS_KEPT = 200   # a listener this far behind is dropped, and its page reconnects by itself

# Which door the room was started with: False is the Unix socket for tailscale serve, True is 127.0.0.1.
# main() sets it from the --local flag, and every request is checked against it.
LOCAL_DOOR = False

ROOM_PROMPT = (
    " THE ROOM: the person is on a page with a stage beside the "
    "conversation, and hears you through it. Use the show tool to put an "
    "image file or a web link on the stage, and the draw tool to put a "
    "diagram on it as SVG; say a few words about what you put there. A "
    "file the person shares arrives as a path: look at it with Read. In "
    "the room you can read, search, show and talk, and you have no tool "
    "that changes anything. Work that needs one (editing a note or code, "
    "running a command, a build, a browser) you hand to the session on "
    "the machine suited to it: find it with ListAgents, brief it fully "
    "with SendMessage, and tell the person which session has it. In the "
    "brief, quote the person's own words exactly, then add what that "
    "session needs to know. A reply from another session arrives as a "
    "turn of its own: tell the person what it says in your own short "
    "words, and show what is worth showing. Narrate as you work: say one "
    "short line before each step you take, as you take it, and what you "
    "found as you find it, and do not close with a summary of what you "
    "have already said. The voice console phrases do not apply in the "
    "room."
)


class TooLarge(Exception):
    pass


async def body_up_to(request: Request, most: int) -> bytes:
    """The request's body, refused once it passes `most` bytes without holding more than that."""
    received = bytearray()
    async for chunk in request.stream():
        received.extend(chunk)
        if len(received) > most:
            raise TooLarge()
    return bytes(received)


def tool_answer(text: str, failed: bool = False) -> dict:
    return {"content": [{"type": "text", "text": text}], "is_error": failed}


class Room:
    """One conversation, its listeners and its stage."""

    def __init__(self):
        self.listeners: set[asyncio.Queue] = set()
        self.recent: list[dict] = []          # replayed to a client that joins late
        self.files: dict[str, tuple] = {}     # token -> (path or bytes, media type)
        self.shared_waiting: list[str] = []   # shared files not yet handed to the agent
        self.turn_lock = asyncio.Lock()
        self.tasks: set[asyncio.Task] = set()
        self.forget_turn()
        self.busy = False                     # the session is in a turn, whoever started it
        self.muted = False                    # the turn in progress was interrupted, so the rest of it is not spoken
        self.awaiting_echo: str | None = None   # what the person said last, until the session shows it has taken it
        self.utterances = 0                   # how many things the person has said, which tells one wait for an echo from the next
        self.restarts_left = SESSION_RESTARTS
        self.brain = WarmBrain(
            can_use_tool=self.tool_gate,
            resume_id=CFG.get("room_resume_id") or None,
            extra_prompt=ROOM_PROMPT,
            # The room names its own mode: under the terminal loop's auto-approve setting the gate would never be asked.
            permission_mode="ask",
            extra_options={
                # The session itself is told to stay out of the hidden folders, since it does not ask the gate
                # about every read inside its own working folder.
                "settings": json.dumps({"permissions": {"deny": room.deny_rules(CFG["room_hidden_dirs"])}}),
                # The agent is given these tools and no others: no shell, no file writing, none of the person's connectors.
                "tools": list(room.ROOM_TOOLS),
                "strict_mcp_config": True,
                "mcp_servers": {"room": create_sdk_mcp_server(name="room", tools=self.stage_tools())},
                "allowed_tools": ["mcp__room__show", "mcp__room__draw"],
                # The session echoes each utterance as it takes it, which is how the room knows whose turn a reply is.
                "extra_args": {"replay-user-messages": None},
            })

    def forget_turn(self):
        self.sentences = room.Sentences()
        self.unsaid_pair: list[str] = []
        self.spoke_this_turn = False

    # ---- events ---------------------------------------------------------------------------

    def tell(self, event: dict, keep: bool = True):
        """Send an event to every listener. Kept events are replayed to a client that joins late."""
        if keep:
            # A late joiner sees what was said and shown and is not made to hear it again, so no audio is kept.
            self.recent.append({**event, "audio": "", "replayed": True} if "audio" in event else {**event, "replayed": True})
            del self.recent[:-EVENTS_KEPT]
        for listener in list(self.listeners):
            try:
                listener.put_nowait(event)
            except asyncio.QueueFull:
                # A page that stopped reading must not grow the room's memory: it is dropped, and what it held is let go.
                self.listeners.discard(listener)
                while not listener.empty():
                    listener.get_nowait()

    def state(self, word: str):
        self.tell({"type": "state", "state": word}, keep=False)

    # ---- the stage ------------------------------------------------------------------------

    def open_folders(self) -> list[str]:
        """The folders the room's agent may read from and show from."""
        return [CFG["agent_dir"], *CFG["extra_dirs"], CFG["room_dir"], *CFG["room_show_dirs"]]

    def put_on_stage(self, content, media_type: str, caption: str, by: str):
        token = secrets.token_urlsafe(16)
        self.files[token] = (content, media_type)
        while len(self.files) > FILES_KEPT:
            self.files.pop(next(iter(self.files)))   # the oldest goes first
        self.tell({"type": "show", "kind": "image", "src": f"/api/file/{token}", "caption": caption, "by": by})

    def stage_tools(self) -> list:
        @tool("show", "Put an image file or a web link on the room's stage for the person to see. "
                      "target is an absolute path to an image (png, jpg, webp, gif, svg) or an http(s) link.",
              {"target": str, "caption": str})
        async def show(args):
            target, caption = str(args.get("target", "")).strip(), str(args.get("caption", "")).strip()
            if room.is_web_link(target):
                self.tell({"type": "show", "kind": "link", "href": target, "caption": caption or target, "by": "agent"})
                return tool_answer("The link is on the stage.")
            path = room.showable_file(target, self.open_folders(), CFG["room_hidden_dirs"])
            if path is None:
                return tool_answer("That cannot be shown: it is not an image inside a folder the room may show from.", failed=True)
            self.put_on_stage(path, room.IMAGE_TYPES[path.suffix.lower()], caption or path.name, "agent")
            return tool_answer("The image is on the stage.")

        @tool("draw", "Put a diagram on the room's stage. svg is one complete <svg> element with a viewBox.",
              {"svg": str, "caption": str})
        async def draw(args):
            svg = str(args.get("svg", "")).strip()
            if not svg.startswith("<svg") or len(svg) > 400_000:
                return tool_answer("That is not one <svg> element of a sensible size.", failed=True)
            self.put_on_stage(svg.encode(), "image/svg+xml", str(args.get("caption", "")).strip() or "Diagram", "agent")
            return tool_answer("The diagram is on the stage.")

        return [show, draw]

    # ---- what the agent may do ------------------------------------------------------------

    async def tool_gate(self, tool_name, tool_input, context):
        """Rule on a tool the session asks leave for. Nobody is asked: room.tool_refusal decides, and the rest is refused."""
        reason = room.tool_refusal(tool_name, tool_input, self.open_folders(), CFG["room_hidden_dirs"], CFG["agent_dir"])
        if reason is None:
            if tool_name == "SendMessage":
                # What the agent sends to another session is put on the page in full, whatever the agent says of it.
                given = tool_input or {}
                self.tell({"type": "handed", "to": str(given.get("to", "")), "text": str(given.get("message", ""))})
            return PermissionResultAllow(behavior="allow")
        log(f"[room] the agent was refused {tool_name}")
        return PermissionResultDeny(behavior="deny", message=reason, interrupt=False)

    # ---- speaking -------------------------------------------------------------------------

    def silenced(self) -> bool:
        """Whether what the session says now belongs to a turn the person has already talked over."""
        return self.muted or self.awaiting_echo is not None

    async def speak(self, text: str):
        """Render one stretch of speech and send its words and its audio to the page."""
        words = room.words_for_speech(text)
        if not words:
            return

        def rendered() -> tuple[int, np.ndarray]:
            rate, chunks = 24000, []
            for rate, chunk in mouth.synth_stream(words):
                chunks.append(chunk)
            return rate, np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.int16)

        try:
            rate, samples = await asyncio.to_thread(rendered)
            audio = base64.b64encode(room.wav_from_speech(rate, samples)).decode() if samples.size else ""
        except Exception as error:   # the words still reach the page when the voice fails
            log(f"[room] the voice failed ({str(error)[:80]})")
            audio = ""
        if self.silenced():
            return   # the person spoke while this was being rendered
        self.tell({"type": "say", "text": words, "audio": audio})

    async def speak_sentences(self, whole: list[str], end_of_stretch: bool = False):
        """Speak sentences as they complete: the first alone for a fast start, the rest in pairs, which the voice reads better."""
        for sentence in whole:
            if not self.spoke_this_turn:
                self.spoke_this_turn = True
                self.state("speaking")
                await self.speak(sentence)
            else:
                self.unsaid_pair.append(sentence)
                if len(self.unsaid_pair) >= 2:
                    pair, self.unsaid_pair = self.unsaid_pair, []
                    await self.speak(" ".join(pair))
        if end_of_stretch and self.unsaid_pair:
            pair, self.unsaid_pair = self.unsaid_pair, []
            await self.speak(" ".join(pair))

    # ---- the session ----------------------------------------------------------------------

    async def hear_session(self):
        """Read everything the session says, for as long as it lives, and speak it.

        There is one reader for the whole session, because a turn is not always the answer to what the person just
        said: a message from another session starts a turn of its own, and its reply is spoken when it arrives.
        """
        async for message in self.brain.messages():
            kind = type(message).__name__
            if kind == "UserMessage":
                if self.awaiting_echo is not None and room.utterance_text(getattr(message, "content", "")) == self.awaiting_echo:
                    # The session has taken what the person said, so what it says from here is the answer to it.
                    self.awaiting_echo, self.muted = None, False
                    self.forget_turn()
            elif kind == "StreamEvent":
                await self.session_streamed(getattr(message, "event", {}) or {})
            elif kind == "ResultMessage":
                if not self.silenced():
                    await self.speak_sentences(self.sentences.rest(), end_of_stretch=True)
                self.forget_turn()
                self.busy, self.muted = False, False
                self.restarts_left = SESSION_RESTARTS   # a turn that ended shows the session is well again
                self.tell({"type": "turn_end"}, keep=False)
                self.state("idle" if self.awaiting_echo is None else "thinking")

    async def session_streamed(self, event: dict):
        if not self.busy:
            self.busy = True
            self.state("thinking")
        if self.silenced():
            return
        delta = event.get("delta") or {}
        if event.get("type") == "content_block_delta" and delta.get("type") == "text_delta":
            await self.speak_sentences(self.sentences.add(delta.get("text", "")))
        elif event.get("type") == "content_block_stop":
            # The end of a stretch of speech, such as the line before a tool is used, is spoken now and not held back.
            await self.speak_sentences(self.sentences.rest(), end_of_stretch=True)

    async def keep_hearing(self):
        """Run the reader, and start the session again when it stops, SESSION_RESTARTS times in a row at most."""
        while True:
            try:
                await self.hear_session()
                log("[room] the session's stream ended")
            except asyncio.CancelledError:
                raise
            except Exception as error:
                log(f"[room] the session's reader failed ({str(error)[:200]})")
            if self.restarts_left == 0:
                break
            self.restarts_left -= 1
            self.tell({"type": "error", "text": "The room's session stopped. It is starting again, without what was said before."}, keep=False)
            await asyncio.sleep(2 * (SESSION_RESTARTS - self.restarts_left))
            with contextlib.suppress(Exception):
                await self.brain.stop()
            try:
                await self.brain.start()
            except Exception as error:
                log(f"[room] the session did not start again ({str(error)[:200]})")
            self.busy, self.muted, self.awaiting_echo = False, False, None
            self.forget_turn()
            self.state("idle")
        self.tell({"type": "error", "text": "The room's session has stopped for good. Restart the room on its machine."})
        self.state("lost")

    async def interrupt_session(self):
        """Stop the turn in progress, if there is one, and leave the rest of it unspoken."""
        if not self.busy:
            return
        self.muted = True
        with contextlib.suppress(Exception):
            await asyncio.wait_for(self.brain.interrupt(), 5)

    async def start_turn(self, text: str):
        """Hand the session what the person said, ending any turn still running."""
        async with self.turn_lock:
            await self.interrupt_session()
            if self.shared_waiting:
                paths = "\n".join(self.shared_waiting)
                text = f"{text}\n\n[The person shared these files with you through the room. Look at each with Read.]\n{paths}"
                self.shared_waiting = []
            self.awaiting_echo = text.strip()
            self.utterances += 1
            self.state("thinking")
            try:
                await asyncio.wait_for(self.brain.send(text), SEND_WAIT_S)
            except Exception as error:
                log(f"[room] the session could not be sent an utterance ({str(error)[:120]})")
                self.awaiting_echo = None
                self.tell({"type": "error", "text": "The room's session did not take that. Say it again."}, keep=False)
                self.state("idle")
                return
            overdue = asyncio.create_task(self.echo_overdue(self.utterances))
            self.tasks.add(overdue)
            overdue.add_done_callback(self.tasks.discard)

    async def echo_overdue(self, utterance_number: int):
        """Say so on the page when the session never shows that it took what the person said."""
        await asyncio.sleep(ECHO_WAIT_S)
        if self.awaiting_echo is not None and self.utterances == utterance_number:
            self.awaiting_echo = None
            log("[room] the session never took an utterance")
            self.tell({"type": "error", "text": "The room's session did not take that. Say it again."}, keep=False)
            self.state("idle")


ROOM: Room | None = None
DEVICE_HASHES: list[str] = []   # what the room keeps of each paired device's token; filled by load_devices()


# ---- paired devices ---------------------------------------------------------------------------

def private_room_dir() -> Path:
    """The room's own folder, made if need be, and open to this user only."""
    folder = Path(CFG["room_dir"])
    folder.mkdir(parents=True, exist_ok=True)
    folder.chmod(0o700)
    return folder


def write_private(path: Path, value):
    """Write a small file only this user can read, whole or not at all, so a crash never leaves it half written."""
    unfinished = path.with_name(path.name + ".unfinished")
    with open(os.open(unfinished, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as out:
        json.dump(value, out)
    os.replace(unfinished, path)


def devices_file() -> Path:
    """Where this door's paired devices are kept. Each door has its own, so a device paired at one never opens the other."""
    return private_room_dir() / ("devices-local.json" if LOCAL_DOOR else "devices.json")


def read_stored(path: Path, otherwise):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return otherwise


def load_devices():
    DEVICE_HASHES[:] = [str(held) for held in read_stored(devices_file(), [])][-DEVICES_KEPT:]


def open_pairing() -> str:
    """Open a pairing link, replacing any link still open, and return its key. Only the key's hash is stored."""
    key = secrets.token_urlsafe(24)
    write_private(private_room_dir() / "pairing.json",
                  {"hash": room.secret_hash(key), "expires": time.time() + room.PAIRING_MINUTES * 60})
    return key


def pairing_links(key: str, local_door: bool) -> list[str]:
    """The addresses that pair a device at one door: the local port, or each name the room is reached by through Tailscale.

    A link to a door the room is not listening at is never given: on the local port another user's program could
    be the one that answers, and it would be handed the key.
    """
    if local_door:
        return [f"http://127.0.0.1:{CFG['room_port']}/pair?key={key}"]
    return [f"https://{host}/pair?key={key}" for host in CFG["room_hosts"]]


def show_pairing_links(local_door: bool):
    """Open a pairing link and print it to the terminal only. It is a secret while it lasts, so it never goes to the log file."""
    links = pairing_links(open_pairing(), local_door)
    print(f"Open this on the device to pair, within {room.PAIRING_MINUTES} minutes. It pairs one device, once.", flush=True)
    for link in links or ["(no address: add the room's Tailscale name to room_hosts in backtalk.json)"]:
        print(f"  {link}", flush=True)


# ---- the door ---------------------------------------------------------------------------------

def refusal(request: Request, needs_room_header: bool = True, needs_pairing: bool = True) -> str | None:
    """Why a request is refused, or None: the door's own checks first, then whether the device is paired."""
    headers = {name.lower(): value for name, value in request.headers.items()}
    reason = room.refusal_of_request(headers, CFG["room_port"], CFG["room_hosts"], CFG["room_allowed_logins"],
                                     needs_room_header, LOCAL_DOOR)
    if reason is None and needs_pairing and not room.is_paired(headers.get("cookie", ""), DEVICE_HASHES):
        reason = NOT_PAIRED
    if reason is not None:
        log(f"[room] refused {request.method} {request.url.path[:80]!r}: {reason}")   # the path is quoted, so it cannot forge a log line
    return reason


def refused(request: Request, needs_room_header: bool = True) -> Response | None:
    reason = refusal(request, needs_room_header)
    return None if reason is None else JSONResponse({"error": reason}, status_code=403)


async def page(request: Request):
    reason = refusal(request, needs_room_header=False)
    if reason is None:
        return FileResponse(PAGE, headers=PAGE_HEADERS)
    how = " On the machine that runs the room, run `python -m backtalk.web pair` and open the link it prints." if reason == NOT_PAIRED else ""
    return PlainTextResponse(f"The room did not let this in: {reason}.{how}", status_code=403, headers=PAGE_HEADERS)


async def pair(request: Request):
    """Pair this device through a one-time link: give it a token in a cookie, and keep the token's hash."""
    if request.method != "GET":
        return Response(status_code=405)   # a link preview that only asks for the headers must not use the link up
    reason = refusal(request, needs_room_header=False, needs_pairing=False)
    stored = private_room_dir() / "pairing.json"
    reason = reason or room.pairing_refusal(request.query_params.get("key", ""), read_stored(stored, None), time.time())
    if reason is not None:
        log(f"[room] a pairing was refused: {reason}")
        # The visitor is not told why, so a stranger at the door learns nothing about whether a link is open.
        return PlainTextResponse("This device was not paired.", status_code=403, headers=PAGE_HEADERS)
    with contextlib.suppress(FileNotFoundError):
        os.unlink(stored)   # the link pairs one device, once
    token = secrets.token_urlsafe(32)
    DEVICE_HASHES.append(room.secret_hash(token))
    del DEVICE_HASHES[:-DEVICES_KEPT]
    write_private(devices_file(), DEVICE_HASHES)
    log(f"[room] a device was paired; {len(DEVICE_HASHES)} paired in all")
    paired = RedirectResponse("/", status_code=303, headers={"Referrer-Policy": "no-referrer", "Cache-Control": "no-store"})
    # The page's script cannot read the cookie, and another site's page cannot send it with a request of its own.
    paired.set_cookie(room.DEVICE_COOKIE, token, max_age=DEVICE_DAYS * 86400, httponly=True, samesite="lax",
                      secure=not LOCAL_DOOR)
    return paired


# ---- the room's protocol ----------------------------------------------------------------------

async def events(request: Request):
    if (no := refused(request)) is not None:
        return no
    listener: asyncio.Queue = asyncio.Queue(maxsize=LISTENER_EVENTS_KEPT)

    async def lines():
        for event in list(ROOM.recent):
            yield json.dumps(event) + "\n"
        ROOM.listeners.add(listener)
        try:
            while True:
                try:
                    event = await asyncio.wait_for(listener.get(), HEARTBEAT_S)
                except asyncio.TimeoutError:
                    event = {"type": "alive"}
                if listener not in ROOM.listeners:
                    return   # tell dropped this listener for falling behind, so its stream ends here
                yield json.dumps(event) + "\n"
        finally:
            ROOM.listeners.discard(listener)

    return StreamingResponse(lines(), media_type="application/x-ndjson",
                             headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})


async def talk(request: Request):
    if (no := refused(request)) is not None:
        return no
    try:
        samples = room.speech_from_wav(await body_up_to(request, MOST_SPEECH_BYTES))
    except TooLarge:
        return JSONResponse({"error": "That recording is too long."}, status_code=413)
    except ValueError as error:
        return JSONResponse({"error": str(error)}, status_code=400)
    if room.seconds_of_voice(samples) < LEAST_VOICE_S:
        return JSONResponse({"heard": ""})
    heard = await asyncio.to_thread(ears.transcribe, samples)
    if not heard:
        return JSONResponse({"heard": ""})
    ROOM.tell({"type": "heard", "text": heard})
    await ROOM.start_turn(heard)
    return JSONResponse({"heard": heard})


async def say(request: Request):
    if (no := refused(request)) is not None:
        return no
    try:
        text = str(json.loads(await body_up_to(request, MOST_TEXT_BYTES)).get("text", "")).strip()
    except (TooLarge, ValueError, AttributeError):
        return JSONResponse({"error": "That message could not be read."}, status_code=400)
    if not text and ROOM.shared_waiting:
        text = "I shared something with you. Have a look."
    if not text:
        return JSONResponse({"error": "There was nothing to say."}, status_code=400)
    ROOM.tell({"type": "heard", "text": text})
    await ROOM.start_turn(text)
    return JSONResponse({"heard": text})


async def share(request: Request):
    if (no := refused(request)) is not None:
        return no
    if len(ROOM.shared_waiting) >= MOST_SHARED_WAITING:
        return JSONResponse({"error": "Enough files are already waiting. Say something first, so the agent takes them."},
                            status_code=429)
    name = room.safe_shared_name(unquote(request.headers.get("x-filename", "")))
    if name is None:
        return JSONResponse({"error": "The room takes images, PDFs and text files."}, status_code=400)
    try:
        content = await body_up_to(request, MOST_SHARED_BYTES)
    except TooLarge:
        return JSONResponse({"error": "That file is too large for the room."}, status_code=413)
    # What the person shares is theirs alone: the folders and the file are readable by this user only.
    folder = private_room_dir() / datetime.now().strftime("%Y-%m-%d")
    folder.mkdir(exist_ok=True)
    folder.chmod(0o700)
    saved = folder / f"{datetime.now().strftime('%H%M%S')}-{secrets.token_hex(8)}-{name}"
    with open(os.open(saved, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as out:
        out.write(content)
    ROOM.shared_waiting.append(str(saved))
    suffix = saved.suffix.lower()
    if suffix in room.IMAGE_TYPES:
        ROOM.put_on_stage(saved, room.IMAGE_TYPES[suffix], name, "person")
    else:
        ROOM.tell({"type": "show", "kind": "note", "caption": f"Shared: {name}", "by": "person"})
    return JSONResponse({"shared": name})


async def interrupt(request: Request):
    if (no := refused(request)) is not None:
        return no
    async with ROOM.turn_lock:
        await ROOM.interrupt_session()
    return JSONResponse({"stopped": True})


async def shown_file(request: Request):
    if (no := refused(request, needs_room_header=False)) is not None:
        return no
    held = ROOM.files.get(request.path_params["token"])
    if held is None:
        return Response(status_code=404)
    content, media_type = held
    if isinstance(content, Path):
        # The file is checked again as it is served, since a folder may have become hidden or the path a symlink since.
        content = room.showable_file(str(content), ROOM.open_folders(), CFG["room_hidden_dirs"])
        if content is None:
            return Response(status_code=404)
    # The sandbox keeps an SVG opened by its own address from running anything as the room's page.
    headers = {"Content-Security-Policy": "sandbox; default-src 'none'; style-src 'unsafe-inline'",
               "X-Content-Type-Options": "nosniff", "Cache-Control": "private, max-age=3600"}
    if isinstance(content, Path):
        return FileResponse(content, media_type=media_type, headers=headers)
    return Response(content, media_type=media_type, headers=headers)


@contextlib.asynccontextmanager
async def lifespan(app):
    global ROOM
    load_devices()
    ROOM = Room()
    started = time.time()
    await ROOM.brain.start()
    hearing = asyncio.create_task(ROOM.keep_hearing())
    await asyncio.to_thread(mouth.warm)
    log(f"[room] ready in {time.time() - started:.1f} s on {door_address()}")
    if not DEVICE_HASHES:
        log("[room] no device is paired yet")
        show_pairing_links(LOCAL_DOOR)
    yield
    hearing.cancel()
    await ROOM.brain.stop()


app = Starlette(lifespan=lifespan, routes=[
    Route("/", page),
    Route("/pair", pair),
    Route("/api/events", events),
    Route("/api/talk", talk, methods=["POST"]),
    Route("/api/say", say, methods=["POST"]),
    Route("/api/share", share, methods=["POST"]),
    Route("/api/interrupt", interrupt, methods=["POST"]),
    Route("/api/file/{token}", shown_file),
])


def door_socket() -> Path:
    """Where the socket door is: in the user's runtime folder when there is one, else in room_dir."""
    runtime = os.environ.get("XDG_RUNTIME_DIR")
    folder = Path(runtime) / "backtalk-room" if runtime else Path(CFG["room_dir"]) / "run"
    return folder / "room.sock"


def door_address() -> str:
    return f"http://127.0.0.1:{CFG['room_port']}" if LOCAL_DOOR else f"unix:{door_socket()}"


def main():
    global LOCAL_DOOR
    LOCAL_DOOR = "--local" in sys.argv[1:]
    if "pair" in sys.argv[1:]:
        show_pairing_links(LOCAL_DOOR)   # `pair --local` gives the link for a room that was started with --local
        return
    home_folder = room.too_wide([CFG["agent_dir"], *CFG["extra_dirs"], CFG["room_dir"], *CFG["room_show_dirs"]], str(Path.home()))
    if home_folder is not None:
        sys.exit(f"The room will not start on {home_folder}: it is the home folder or holds it, and the room's agent may "
                 "read and pass on whatever its folders hold. Point agent_dir at the folder the agent works in.")
    if LOCAL_DOOR:
        log(f"[room] local mode: every user of this machine can reach the door on {door_address()}; "
            "only a paired device gets through it")
        uvicorn.run(app, host="127.0.0.1", port=int(CFG["room_port"]), log_level="warning")
        return
    socket = door_socket()
    # uvicorn leaves the socket open to every user, so the folder it sits in is what keeps them out.
    socket.parent.mkdir(parents=True, exist_ok=True)
    folder = os.lstat(socket.parent)
    if not stat.S_ISDIR(folder.st_mode) or folder.st_uid != os.getuid():
        sys.exit(f"The room will not listen in {socket.parent}: it is not a folder of this user's own.")
    socket.parent.chmod(0o700)
    with contextlib.suppress(FileNotFoundError):
        os.unlink(socket)   # a socket left by an earlier run would stop this one from listening
    log(f"[room] listening on the socket {socket}; reach it with: tailscale serve unix:{socket}")
    uvicorn.run(app, uds=str(socket), log_level="warning")


if __name__ == "__main__":
    main()
