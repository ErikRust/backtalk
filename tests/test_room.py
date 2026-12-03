"""These prove the room's decisions: who may come in, which device is paired, what the agent may do, which files may be shown, and how audio and names are read."""
import io
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

from backtalk import permission_words, room

PORT = 8765
TAILNET_HOST = "desk.example.ts.net"
ERIK = "erik@example.com"
LOCAL_HOST = f"127.0.0.1:{PORT}"


def refusal(headers, needs_room_header=True, hosts=(TAILNET_HOST,), logins=(ERIK,), local_door=False):
    return room.refusal_of_request(headers, PORT, hosts, logins, needs_room_header, local_door)


def through_the_socket(**extra):
    """A request as tailscale serve hands it to the socket door, from Erik's phone on the room's own page."""
    return {"host": TAILNET_HOST, "origin": f"https://{TAILNET_HOST}", "x-backtalk-room": "1",
            "tailscale-user-login": ERIK, **extra}


def wav(rate, samples, channels=1, width=2):
    clip = io.BytesIO()
    with wave.open(clip, "wb") as out:
        out.setnchannels(channels)
        out.setsampwidth(width)
        out.setframerate(rate)
        out.writeframes(np.asarray(samples, dtype=np.int16 if width == 2 else np.int8).tobytes())
    return clip.getvalue()


class WhoMayComeInBySocket(unittest.TestCase):
    """The default door: every visitor arrives through tailscale serve and must carry an allowed login."""

    def test_an_allowed_login_on_the_tailnet_name_comes_in(self):
        self.assertIsNone(refusal(through_the_socket()))
        self.assertIsNone(refusal(through_the_socket(host=f"{TAILNET_HOST}:443")), "the HTTPS port may be named")
        self.assertIsNone(refusal(through_the_socket(host=TAILNET_HOST.upper(), origin=f"https://{TAILNET_HOST.upper()}",
                                                     **{"tailscale-user-login": ERIK.upper()})),
                          "the Host, the Origin and the login are compared without case")
        page_load = through_the_socket()
        del page_load["origin"], page_load["x-backtalk-room"]
        self.assertIsNone(refusal(page_load, needs_room_header=False), "a page load sends neither")

    def test_the_tailnet_name_is_read_from_serves_forwarded_host(self):
        unix_proxy = through_the_socket(host="localhost", **{"x-forwarded-host": TAILNET_HOST})
        self.assertIsNone(refusal(unix_proxy), "serve gives a Unix socket the Host localhost")
        self.assertIsNone(refusal(through_the_socket(host="localhost", **{"x-forwarded-host": f"{TAILNET_HOST}:443"})))
        self.assertIn("address", refusal(through_the_socket(host="localhost", **{"x-forwarded-host": "evil.example"})))
        self.assertIn("address", refusal(through_the_socket(host="localhost")),
                      "localhost alone, with no forwarded name, is no way in")
        self.assertIn("address", refusal(through_the_socket(host="localhost", **{"x-forwarded-host": TAILNET_HOST}),
                                         local_door=True), "the local door never reads the forwarded name")

    def test_a_visitor_without_a_login_is_refused(self):
        visitor = through_the_socket()
        del visitor["tailscale-user-login"]
        self.assertIn("login", refusal(visitor))
        self.assertIn("login", refusal(through_the_socket(**{"tailscale-user-login": ""})))

    def test_someone_elses_login_is_refused(self):
        self.assertIn("login", refusal(through_the_socket(**{"tailscale-user-login": "someone@example.com"})))

    def test_nobody_comes_in_until_a_login_is_allowed(self):
        self.assertIn("login", refusal(through_the_socket(), logins=()))

    def test_a_local_host_is_refused_even_with_an_allowed_login(self):
        for host in (LOCAL_HOST, f"localhost:{PORT}"):
            self.assertIn("address", refusal(through_the_socket(host=host, origin=f"http://{host}")), host)
            self.assertIn("address", refusal(through_the_socket(host=host, origin=f"http://{host}"),
                                             needs_room_header=False), host)
            self.assertIsNotNone(refusal({"host": host, "x-backtalk-room": "1"}),
                                 f"{host} with no login is no way in at the socket door")

    def test_a_host_the_room_does_not_answer_on_is_refused(self):
        self.assertIn("address", refusal(through_the_socket(host="evil.example", origin="https://evil.example")))
        self.assertIn("address", refusal(through_the_socket(), hosts=()))
        visitor = through_the_socket()
        del visitor["host"]
        self.assertIn("address", refusal(visitor), "a request with no Host is refused")

    def test_an_origin_that_is_not_the_rooms_https_page_is_refused(self):
        for origin in ("null", f"http://{TAILNET_HOST}", "https://evil.example", ""):
            self.assertIn("another site", refusal(through_the_socket(origin=origin)), origin)

    def test_a_call_without_the_rooms_header_is_refused_and_a_page_load_is_not(self):
        visitor = through_the_socket()
        del visitor["x-backtalk-room"]
        self.assertIn("own page", refusal(visitor))
        self.assertIsNone(refusal(visitor, needs_room_header=False))


class WhoMayComeInByLocalPort(unittest.TestCase):
    """The --local door: a browser on this machine, and never a visitor sent through tailscale serve."""

    def local_refusal(self, headers, needs_room_header=True):
        return refusal(headers, needs_room_header, local_door=True)

    def test_the_local_browser_comes_in_with_the_rooms_header(self):
        self.assertIsNone(self.local_refusal({"host": LOCAL_HOST, "x-backtalk-room": "1"}))
        self.assertIsNone(self.local_refusal({"host": f"localhost:{PORT}", "x-backtalk-room": "1",
                                              "origin": f"http://localhost:{PORT}"}))
        self.assertIsNone(self.local_refusal({"host": LOCAL_HOST}, needs_room_header=False))

    def test_any_login_header_is_refused(self):
        for login in (ERIK, "someone@example.com", ""):
            self.assertIn("socket", self.local_refusal({"host": LOCAL_HOST, "x-backtalk-room": "1",
                                                        "tailscale-user-login": login}), login)

    def test_the_tailnet_name_is_refused(self):
        self.assertIn("address", self.local_refusal({"host": TAILNET_HOST, "x-backtalk-room": "1",
                                                     "origin": f"https://{TAILNET_HOST}"}))
        self.assertIn("address", self.local_refusal({"host": f"evil.example:{PORT}", "x-backtalk-room": "1"}))

    def test_an_origin_that_is_not_the_local_page_is_refused(self):
        for origin in ("null", f"https://{LOCAL_HOST}", "https://evil.example"):
            self.assertIn("another site", self.local_refusal({"host": LOCAL_HOST, "x-backtalk-room": "1",
                                                              "origin": origin}), origin)

    def test_a_call_without_the_rooms_header_is_refused(self):
        self.assertIn("own page", self.local_refusal({"host": LOCAL_HOST}))


class WhichDeviceIsPaired(unittest.TestCase):
    def setUp(self):
        self.token = "the-token-this-phone-was-given"
        self.hashes = [room.secret_hash("another device"), room.secret_hash(self.token)]

    def test_a_device_holding_a_token_the_room_gave_is_paired(self):
        self.assertTrue(room.is_paired(f"theme=dark; {room.DEVICE_COOKIE}={self.token}", self.hashes))

    def test_a_device_with_no_token_or_another_token_is_not_paired(self):
        self.assertFalse(room.is_paired("", self.hashes))
        self.assertFalse(room.is_paired(None, self.hashes))
        self.assertFalse(room.is_paired(f"{room.DEVICE_COOKIE}=", self.hashes))
        self.assertFalse(room.is_paired(f"{room.DEVICE_COOKIE}=a-guess", self.hashes))
        self.assertFalse(room.is_paired(f"other={self.token}", self.hashes), "the token under another cookie's name")
        self.assertFalse(room.is_paired(f"{room.DEVICE_COOKIE}={self.token}", []), "no device is paired yet")

    def test_the_stored_hash_itself_does_not_pair_a_device(self):
        self.assertFalse(room.is_paired(f"{room.DEVICE_COOKIE}={self.hashes[1]}", self.hashes))

    def test_a_pairing_link_pairs_only_with_its_key_and_only_in_time(self):
        pairing = {"hash": room.secret_hash("the key"), "expires": 1000.0}
        self.assertIsNone(room.pairing_refusal("the key", pairing, now=999.0))
        self.assertIn("run out", room.pairing_refusal("the key", pairing, now=1000.5))
        self.assertIn("wrong", room.pairing_refusal("a guess", pairing, now=999.0))
        self.assertIn("wrong", room.pairing_refusal("", pairing, now=999.0))
        self.assertIn("no pairing link", room.pairing_refusal("the key", None, now=999.0))
        self.assertIsNotNone(room.pairing_refusal("the key", {"hash": room.secret_hash("the key")}, now=999.0),
                             "a link with no end time has run out")


class WhatTheAgentMayDo(unittest.TestCase):
    def setUp(self):
        self.folder = Path(tempfile.mkdtemp())
        self.vault, self.hidden, self.outside = self.folder / "vault", self.folder / "vault" / "hidden", self.folder / "outside"
        for made in (self.hidden, self.outside):
            made.mkdir(parents=True)

        self.notes = self.vault / "notes"
        self.notes.mkdir()

    def refusal(self, tool_name, **tool_input):
        return room.tool_refusal(tool_name, tool_input, [str(self.vault)], [str(self.hidden)], session_dir=str(self.vault))

    def test_nothing_that_changes_anything_is_allowed(self):
        for tool_name in ("Bash", "Write", "Edit", "MultiEdit", "NotebookEdit", "WebFetch", "Agent", "Skill",
                          "mcp__claude_ai_Gmail__send_message", "mcp__claude-in-chrome__navigate", "SomeToolNotYetMade"):
            self.assertEqual(self.refusal(tool_name, command="ls", file_path=str(self.vault / "a.md")), room.HAND_OVER, tool_name)

    def test_the_room_may_show_search_and_message(self):
        for tool_name in ("mcp__room__show", "mcp__room__draw", "WebSearch", "ListAgents", "SendMessage"):
            self.assertIsNone(self.refusal(tool_name), tool_name)

    def test_reading_is_allowed_inside_the_rooms_folders(self):
        self.assertIsNone(self.refusal("Read", file_path=str(self.vault / "note.md")))
        self.assertIsNone(self.refusal("Grep", pattern="amplitude", path=str(self.notes)))
        self.assertIsNone(self.refusal("Glob", pattern="*.md", path=str(self.notes)))
        self.assertIsNone(self.refusal("Glob", pattern=f"{self.notes}/**/*.md"))

    def test_a_search_whose_root_holds_a_hidden_folder_is_refused(self):
        self.assertIn("does not read", self.refusal("Grep", pattern=".", path=str(self.vault)))
        self.assertIn("does not read", self.refusal("Grep", pattern="."), "a search with no path looks through the session's whole folder")
        self.assertIn("does not read", self.refusal("Glob", pattern="**/*.md"))
        self.assertIn("does not read", self.refusal("Glob", pattern=f"{self.vault}/**"))

    def test_a_path_that_is_not_from_the_root_or_a_pattern_that_climbs_is_refused(self):
        self.assertIn("outside", self.refusal("Read", file_path="notes/a.md"), "a relative path is read against a folder the room cannot see")
        self.assertIn("outside", self.refusal("Read"))
        self.assertIn("outside", self.refusal("Grep", pattern="key", path="notes"))
        self.assertIn("outside", self.refusal("Glob", pattern=f"{self.notes}/../../outside/*"))
        self.assertIn("outside", self.refusal("Glob", pattern=f"{self.notes}/{{../hidden,x}}/*"))

    def test_the_session_is_told_to_stay_out_of_each_hidden_folder(self):
        hidden = self.hidden.resolve()
        self.assertEqual(room.deny_rules([str(self.hidden), ""]),
                         [f"Read(/{hidden}/**)", f"Glob(/{hidden}/**)", f"Grep(/{hidden}/**)"])
        self.assertEqual(room.deny_rules([]), [])

    def test_the_room_does_not_open_on_a_home_folder(self):
        home = self.folder / "home" / "erik"
        (home / "vault").mkdir(parents=True)
        self.assertIsNone(room.too_wide([str(home / "vault"), str(self.outside)], str(home)))
        self.assertEqual(room.too_wide([str(home / "vault"), str(home)], str(home)), str(home))
        self.assertEqual(room.too_wide([str(home.parent)], str(home)), str(home.parent), "a folder that holds the home folder")
        self.assertEqual(room.too_wide(["~"], str(Path.home())), "~")

    def test_reading_is_refused_outside_them_and_inside_a_hidden_one(self):
        self.assertIn("outside", self.refusal("Read", file_path=str(self.outside / "secret.txt")))
        self.assertIn("outside", self.refusal("Read", file_path=str(self.vault / ".." / "outside" / "secret.txt")))
        self.assertIn("outside", self.refusal("Read", file_path=str(self.hidden / "private.md")))
        self.assertIn("outside", self.refusal("Grep", pattern="key", path="/etc"))
        self.assertIn("outside", self.refusal("Glob", pattern="/etc/**/*.conf"))
        self.assertIn("outside", self.refusal("Glob", pattern="~/.ssh/*"))

    def test_a_symlink_out_of_the_rooms_folders_is_refused(self):
        link = self.vault / "link.txt"
        (self.outside / "secret.txt").write_text("secret")
        link.symlink_to(self.outside / "secret.txt")
        self.assertIn("outside", self.refusal("Read", file_path=str(link)))


class SentencesForTheVoice(unittest.TestCase):
    def test_text_that_streams_in_comes_back_a_sentence_at_a_time(self):
        sentences = room.Sentences()
        self.assertEqual(sentences.add("On it. Let me"), ["On it."])
        self.assertEqual(sentences.add(" look"), [])
        self.assertEqual(sentences.add(" at that! Right? Then"), ["Let me look at that!", "Right?"])
        self.assertEqual(sentences.rest(), ["Then"])
        self.assertEqual(sentences.rest(), [], "what was given back is not given back again")

    def test_a_number_with_a_point_is_not_cut_in_two(self):
        sentences = room.Sentences()
        self.assertEqual(sentences.add("It is 2.5 mm wide. "), ["It is 2.5 mm wide."])

    def test_the_words_of_an_echoed_utterance_are_read_from_text_or_from_blocks(self):
        class Block:
            def __init__(self, text):
                self.text = text
        self.assertEqual(room.utterance_text("  what is the time?  "), "what is the time?")
        self.assertEqual(room.utterance_text([Block("what is "), Block("the time?")]), "what is the time?")
        self.assertEqual(room.utterance_text([object()]), "", "a block with no text, such as a tool's result, has no words")
        self.assertEqual(room.utterance_text(None), "")


class TheWordsOfAnAskInTheTerminal(unittest.TestCase):
    """The terminal voice loop still asks before it acts; permission_words gives it the words."""

    def setUp(self):
        self.saved_extra_dirs = permission_words.CFG.get("extra_dirs")
        permission_words.CFG["extra_dirs"] = ["/home/erik/vault"]

    def tearDown(self):
        permission_words.CFG["extra_dirs"] = self.saved_extra_dirs

    def test_a_command_with_a_newline_or_a_lone_ampersand_is_worded_as_chained(self):
        for command in ("ls\nrm -r ~/work", "sleep 1 & rm -r ~/work"):
            self.assertIn("chained", permission_words.human_what("Bash", {"command": command}, None), command)
            self.assertIn("chained", permission_words.full_detail("Bash", {"command": command}, None), command)
        self.assertNotIn("chained", permission_words.human_what("Bash", {"command": "ls -la"}, None))

    def test_a_path_that_climbs_out_of_the_vault_is_not_called_a_vault_note(self):
        self.assertIn("note in your vault", permission_words.human_what("Write", {"file_path": "/home/erik/vault/a.md"}, None))
        self.assertNotIn("vault", permission_words.human_what("Write", {"file_path": "/home/erik/vault/../outside/a.md"}, None))


class WhatMayBeShown(unittest.TestCase):
    def setUp(self):
        self.folder = Path(tempfile.mkdtemp())
        self.allowed = self.folder / "allowed"
        self.hidden = self.allowed / "hidden"
        self.outside = self.folder / "outside"
        for made in (self.hidden, self.outside):
            made.mkdir(parents=True)
        for image in (self.allowed / "render.png", self.hidden / "secret.png", self.outside / "other.png"):
            image.write_bytes(b"image")
        (self.allowed / "notes.md").write_text("words")

    def shown(self, target):
        return room.showable_file(str(target), [str(self.allowed)], [str(self.hidden)])

    def test_an_image_inside_an_allowed_folder_is_shown(self):
        self.assertEqual(self.shown(self.allowed / "render.png"), (self.allowed / "render.png").resolve())

    def test_a_file_outside_the_allowed_folders_is_not_shown(self):
        self.assertIsNone(self.shown(self.outside / "other.png"))
        self.assertIsNone(self.shown(self.allowed / ".." / "outside" / "other.png"), "a path that climbs out is resolved first")

    def test_a_symlink_out_of_the_allowed_folder_is_not_shown(self):
        link = self.allowed / "link.png"
        link.symlink_to(self.outside / "other.png")
        self.assertIsNone(self.shown(link))

    def test_a_hidden_folder_wins_over_an_allowed_one(self):
        self.assertIsNone(self.shown(self.hidden / "secret.png"))

    def test_only_images_are_shown_and_a_missing_file_is_not(self):
        self.assertIsNone(self.shown(self.allowed / "notes.md"))
        self.assertIsNone(self.shown(self.allowed / "missing.png"))
        self.assertIsNone(self.shown(self.allowed))

    def test_a_web_link_is_http_or_https_only(self):
        self.assertTrue(room.is_web_link("https://example.com/page"))
        self.assertFalse(room.is_web_link("javascript:alert(1)"))
        self.assertFalse(room.is_web_link("file:///etc/passwd"))
        self.assertFalse(room.is_web_link("/home/erik/render.png"))


class HowAudioAndNamesAreRead(unittest.TestCase):
    def test_a_clip_at_the_speech_rate_is_read_as_it_is(self):
        samples = np.arange(-50, 50, dtype=np.int16)
        np.testing.assert_array_equal(room.speech_from_wav(wav(room.SPEECH_RATE, samples)), samples)

    def test_a_clip_at_another_rate_is_resampled_to_the_speech_rate(self):
        one_second = np.zeros(48000, dtype=np.int16)
        self.assertEqual(room.speech_from_wav(wav(48000, one_second)).size, room.SPEECH_RATE)

    def test_a_stereo_clip_keeps_its_first_channel(self):
        interleaved = np.array([1, 9, 2, 9, 3, 9], dtype=np.int16)
        np.testing.assert_array_equal(room.speech_from_wav(wav(room.SPEECH_RATE, interleaved, channels=2)), [1, 2, 3])

    def test_what_is_not_16_bit_wav_is_refused(self):
        with self.assertRaises(ValueError):
            room.speech_from_wav(b"not a wav file")
        with self.assertRaises(ValueError):
            room.speech_from_wav(wav(room.SPEECH_RATE, [1, 2, 3], width=1))

    def test_a_clip_rate_outside_what_a_recording_has_is_refused(self):
        for rate in (7999, 96001, 1):
            with self.assertRaises(ValueError, msg=rate):
                room.speech_from_wav(wav(rate, [1, 2, 3]))
        for rate in (8000, 96000):
            self.assertGreater(room.speech_from_wav(wav(rate, np.zeros(rate // 10, dtype=np.int16))).size, 0, rate)

    def test_a_clip_longer_than_a_minute_is_refused(self):
        with self.assertRaises(ValueError):
            room.speech_from_wav(wav(8000, np.zeros(8000 * 61, dtype=np.int16)))
        self.assertEqual(room.speech_from_wav(wav(8000, np.zeros(8000 * 60, dtype=np.int16))).size, 60 * room.SPEECH_RATE)

    def test_speech_written_as_wav_reads_back_the_same(self):
        samples = np.array([0, 1000, -1000, 32767, -32768], dtype=np.int16)
        np.testing.assert_array_equal(room.speech_from_wav(room.wav_from_speech(room.SPEECH_RATE, samples)), samples)

    def test_a_spoken_sentence_counts_as_voice_even_when_quiet(self):
        spoken = room.speech_from_wav((Path(__file__).parent / "fixtures" / "spoken-sentence.wav").read_bytes())
        self.assertGreater(room.seconds_of_voice(spoken), 1.0)
        self.assertGreater(room.seconds_of_voice((spoken * 0.1).astype(np.int16)), 1.0)

    def test_silence_a_click_and_a_hum_do_not_count_as_voice(self):
        second = np.arange(room.SPEECH_RATE)
        click = np.concatenate([np.zeros(8000), np.full(400, 20000), np.zeros(8000)]).astype(np.int16)
        hum = (8000 * np.sin(2 * np.pi * 100 * np.concatenate([second, second]) / room.SPEECH_RATE)).astype(np.int16)
        self.assertEqual(room.seconds_of_voice(np.zeros(2 * room.SPEECH_RATE, dtype=np.int16)), 0.0)
        self.assertLess(room.seconds_of_voice(click), 0.3)
        self.assertLess(room.seconds_of_voice(hum), 0.3)
        self.assertEqual(room.seconds_of_voice(np.zeros(100, dtype=np.int16)), 0.0, "a clip shorter than one frame has no voice")

    def test_a_shared_name_loses_its_folders_and_odd_characters(self):
        self.assertEqual(room.safe_shared_name("../../etc/My Photo (1).JPG"), "My-Photo-1.jpg")
        self.assertEqual(room.safe_shared_name("C:\\Users\\erik\\scan.pdf"), "scan.pdf")
        self.assertEqual(room.safe_shared_name("....png"), "shared.png")

    def test_a_shared_file_of_another_type_is_refused(self):
        for name in ("run.sh", "page.html", "noextension", "", "archive.tar.gz"):
            self.assertIsNone(room.safe_shared_name(name), name)

    def test_speech_loses_what_a_voice_cannot_say(self):
        self.assertEqual(room.words_for_speech("Run `pio  run`  now, **please**."), "Run pio run now, please.")
        self.assertEqual(room.words_for_speech("  ``  "), "")
        self.assertEqual(room.words_for_speech("See SITE_PILOT_FIRMWARE.md."), "See SITE PILOT FIRMWARE.md.")


if __name__ == "__main__":
    unittest.main()
