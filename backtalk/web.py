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
  POST /api/permission  {"id": ..., "allow": true or false}, the answer to an ask
  GET  /api/file/TOKEN  an image the stage shows

The ears, the brain and the mouth are backtalk's own, unchanged: speech goes
through ears.transcribe, the conversation is a WarmBrain, and every spoken
sentence is rendered by mouth.synth_stream. The room adds two tools the agent
calls to put things on the stage.

The agent has real tools, so the room's door is the whole defence. By default
the server opens no TCP port: it listens on the Unix socket room.sock, in a
folder only this user may enter, and another device reaches it through
`tailscale serve unix:<that socket>`, which gives it HTTPS and names the
visitor. `python -m backtalk.web --local` listens on 127.0.0.1:room_port
instead, for trying the room on this machine; every user of the machine can
reach that port. room.py decides who may come in at each door.
"""
import asyncio
import base64
import contextlib
import json
import os
import secrets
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
from starlette.responses import (FileResponse, JSONResponse, Response,
                                 StreamingResponse)
from starlette.routing import Route

from backtalk import ears, mouth, room
from backtalk.brain import WarmBrain
from backtalk.config import CFG
from backtalk.permission_words import human_what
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
ASK_TIMEOUT_S = 120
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
    "file the person shares arrives as a path: look at it with Read. The "
    "voice console phrases do not apply in the room. Permission asks are "
    "answered with the Allow and Deny buttons on the page, never by voice."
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
    """One conversation, its listeners, its stage and its pending asks."""

    def __init__(self):
        self.listeners: set[asyncio.Queue] = set()
        self.recent: list[dict] = []          # replayed to a client that joins late
        self.files: dict[str, tuple] = {}     # token -> (path or bytes, media type)
        self.asks: dict[str, asyncio.Future] = {}
        self.shared_waiting: list[str] = []   # shared files not yet handed to the agent
        self.turn: asyncio.Task | None = None
        self.turn_lock = asyncio.Lock()
        self.brain = WarmBrain(
            can_use_tool=self.permission_gate,
            resume_id=CFG.get("room_resume_id") or None,
            extra_prompt=ROOM_PROMPT,
            extra_options={
                "mcp_servers": {"room": create_sdk_mcp_server(name="room", tools=self.stage_tools())},
                "allowed_tools": ["mcp__room__show", "mcp__room__draw"],
            })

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
                # A page that stopped reading must not grow the room's memory; dropping it ends its stream.
                self.listeners.discard(listener)

    def state(self, word: str):
        self.tell({"type": "state", "state": word}, keep=False)

    # ---- the stage ------------------------------------------------------------------------

    def show_folders(self) -> list[str]:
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
            path = room.showable_file(target, self.show_folders(), CFG["room_hidden_dirs"])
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

    # ---- permission -----------------------------------------------------------------------

    async def permission_gate(self, tool_name, tool_input, context):
        """Ask the person on the page, in plain words, and wait for Allow or Deny. No answer means no."""
        ask_id = secrets.token_hex(6)
        answer = asyncio.get_running_loop().create_future()
        what = human_what(tool_name, tool_input, context)
        ask = {"type": "ask", "id": ask_id, "what": what, "detail": room.literal_ask(tool_name, tool_input)}
        # The ask is held with its answer, so a page that reconnects while it is open is shown it again.
        self.asks[ask_id] = (answer, ask)
        log(f"[room] asking: {what}")
        self.tell(ask, keep=False)
        try:
            # The spoken line is inside the try, so a turn cancelled while it is spoken still closes its ask.
            await self.speak(f"I want to {what}. Allow or deny on the page.")
            allowed, reason = await asyncio.wait_for(answer, ASK_TIMEOUT_S)
        except asyncio.TimeoutError:
            allowed, reason = False, "No answer on the page within the timeout; the action was not approved."
        finally:
            self.asks.pop(ask_id, None)
            self.tell({"type": "ask_done", "id": ask_id}, keep=False)
        log(f"[room] {'allowed' if allowed else 'denied'}: {what}")
        if allowed:
            return PermissionResultAllow(behavior="allow")
        return PermissionResultDeny(behavior="deny", message=reason, interrupt=False)

    def deny_open_asks(self, reason: str):
        for answer, _ in self.asks.values():
            if not answer.done():
                answer.set_result((False, reason))

    # ---- speaking -------------------------------------------------------------------------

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
        self.tell({"type": "say", "text": words, "audio": audio})

    # ---- turns ----------------------------------------------------------------------------

    async def start_turn(self, text: str):
        """Begin a turn with what the person said, ending any turn still running."""
        async with self.turn_lock:
            await self.stop_turn("The person said something new, so the turn was interrupted.")
            if self.shared_waiting:
                paths = "\n".join(self.shared_waiting)
                text = f"{text}\n\n[The person shared these files with you through the room. Look at each with Read.]\n{paths}"
                self.shared_waiting = []
            self.turn = asyncio.create_task(self.run_turn(text))

    async def stop_turn(self, reason: str):
        self.deny_open_asks(reason)
        if self.turn and not self.turn.done():
            self.turn.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self.turn
        self.turn = None

    async def run_turn(self, text: str):
        self.state("thinking")
        try:
            await self.brain.reset_turn()
            first, waiting = True, []
            # The first sentence goes alone for a fast start; the rest go in pairs, which the voice reads better.
            async for sentence in self.brain.ask_stream(text):
                if first:
                    self.state("speaking")
                    await self.speak(sentence)
                    first = False
                else:
                    waiting.append(sentence)
                    if len(waiting) >= 2:
                        await self.speak(" ".join(waiting))
                        waiting = []
            if waiting:
                await self.speak(" ".join(waiting))
        except asyncio.CancelledError:
            with contextlib.suppress(Exception):
                await self.brain.interrupt()
            raise
        except Exception as error:
            log(f"[room] the turn failed ({str(error)[:200]})")
            self.tell({"type": "error", "text": "The turn failed. Say it again in a moment."}, keep=False)
        finally:
            self.tell({"type": "turn_end"}, keep=False)
            self.state("idle")


ROOM: Room | None = None


def refused(request: Request, needs_room_header: bool = True) -> Response | None:
    reason = room.refusal_of_request(
        {name.lower(): value for name, value in request.headers.items()}, CFG["room_port"],
        CFG["room_hosts"], CFG["room_allowed_logins"], needs_room_header, LOCAL_DOOR)
    if reason is None:
        return None
    log(f"[room] refused {request.method} {request.url.path}: {reason}")
    return JSONResponse({"error": reason}, status_code=403)


async def page(request: Request):
    return refused(request, needs_room_header=False) or FileResponse(PAGE, headers=PAGE_HEADERS)


async def events(request: Request):
    if (no := refused(request)) is not None:
        return no
    listener: asyncio.Queue = asyncio.Queue(maxsize=LISTENER_EVENTS_KEPT)

    async def lines():
        for event in [*ROOM.recent, *(ask for _, ask in ROOM.asks.values())]:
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
    ROOM.state("listening")
    heard = await asyncio.to_thread(ears.transcribe, samples)
    if not heard:
        ROOM.state("idle")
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
    folder = Path(CFG["room_dir"]) / datetime.now().strftime("%Y-%m-%d")
    for made in (folder.parent, folder):
        made.mkdir(parents=True, exist_ok=True)
        made.chmod(0o700)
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
        await ROOM.stop_turn("The person interrupted, so the turn was cancelled.")
    return JSONResponse({"stopped": True})


async def permission(request: Request):
    if (no := refused(request)) is not None:
        return no
    try:
        answer = json.loads(await body_up_to(request, MOST_TEXT_BYTES))
        ask_id, allow = str(answer["id"]), answer["allow"] is True
    except (TooLarge, ValueError, KeyError, TypeError):
        return JSONResponse({"error": "That answer could not be read."}, status_code=400)
    waiting = ROOM.asks.get(ask_id, (None, None))[0]
    if waiting is None or waiting.done():
        return JSONResponse({"error": "That ask is no longer open."}, status_code=404)
    waiting.set_result((allow, "Allowed on the page." if allow else "Denied on the page by the person."))
    return JSONResponse({"answered": True})


async def shown_file(request: Request):
    if (no := refused(request, needs_room_header=False)) is not None:
        return no
    held = ROOM.files.get(request.path_params["token"])
    if held is None:
        return Response(status_code=404)
    content, media_type = held
    if isinstance(content, Path):
        # The file is checked again as it is served, since a folder may have become hidden or the path a symlink since.
        content = room.showable_file(str(content), ROOM.show_folders(), CFG["room_hidden_dirs"])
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
    ROOM = Room()
    started = time.time()
    await ROOM.brain.start()
    await asyncio.to_thread(mouth.warm)
    log(f"[room] ready in {time.time() - started:.1f} s on {door_address()}")
    yield
    await ROOM.stop_turn("The room is closing.")
    await ROOM.brain.stop()


app = Starlette(lifespan=lifespan, routes=[
    Route("/", page),
    Route("/api/events", events),
    Route("/api/talk", talk, methods=["POST"]),
    Route("/api/say", say, methods=["POST"]),
    Route("/api/share", share, methods=["POST"]),
    Route("/api/interrupt", interrupt, methods=["POST"]),
    Route("/api/permission", permission, methods=["POST"]),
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
    if LOCAL_DOOR:
        log(f"[room] local mode: every user of this machine can reach the room on {door_address()}")
        uvicorn.run(app, host="127.0.0.1", port=int(CFG["room_port"]), log_level="warning")
        return
    socket = door_socket()
    # uvicorn leaves the socket open to every user, so the folder it sits in is what keeps them out.
    socket.parent.mkdir(parents=True, exist_ok=True)
    socket.parent.chmod(0o700)
    with contextlib.suppress(FileNotFoundError):
        os.unlink(socket)   # a socket left by an earlier run would stop this one from listening
    log(f"[room] listening on the socket {socket}; reach it with: tailscale serve unix:{socket}")
    uvicorn.run(app, uds=str(socket), log_level="warning")


if __name__ == "__main__":
    main()
