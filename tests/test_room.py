"""These prove the room's decisions: who may come in, which files may be shown, and how audio and names are read."""
import io
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

from backtalk import room

PORT = 8765
TAILNET_HOST = "desk.example.ts.net"
ERIK = "erik@example.com"


def refusal(headers, needs_room_header=True, hosts=(TAILNET_HOST,), logins=(ERIK,)):
    return room.refusal_of_request(headers, PORT, hosts, logins, needs_room_header)


def wav(rate, samples, channels=1, width=2):
    clip = io.BytesIO()
    with wave.open(clip, "wb") as out:
        out.setnchannels(channels)
        out.setsampwidth(width)
        out.setframerate(rate)
        out.writeframes(np.asarray(samples, dtype=np.int16 if width == 2 else np.int8).tobytes())
    return clip.getvalue()


class WhoMayComeIn(unittest.TestCase):
    def test_the_local_browser_comes_in_with_the_rooms_header(self):
        self.assertIsNone(refusal({"host": f"127.0.0.1:{PORT}", "x-backtalk-room": "1"}))
        self.assertIsNone(refusal({"host": f"localhost:{PORT}", "x-backtalk-room": "1",
                                   "origin": f"http://localhost:{PORT}"}))

    def test_an_allowed_tailscale_login_comes_in_through_the_tailnet_name(self):
        self.assertIsNone(refusal({"host": TAILNET_HOST, "x-backtalk-room": "1",
                                   "origin": f"https://{TAILNET_HOST}", "tailscale-user-login": ERIK}))
        self.assertIsNone(refusal({"host": TAILNET_HOST, "x-backtalk-room": "1",
                                   "tailscale-user-login": ERIK.upper()}), "a login is compared without case")

    def test_another_tailscale_login_is_refused(self):
        self.assertIn("login", refusal({"host": TAILNET_HOST, "x-backtalk-room": "1",
                                        "tailscale-user-login": "someone@example.com"}))

    def test_nobody_arrives_through_tailscale_until_a_login_is_allowed(self):
        self.assertIn("login", refusal({"host": TAILNET_HOST, "x-backtalk-room": "1",
                                        "tailscale-user-login": ERIK}, logins=()))

    def test_a_visitor_on_the_tailnet_name_with_no_login_is_refused(self):
        self.assertIn("Tailscale", refusal({"host": TAILNET_HOST, "x-backtalk-room": "1"}))

    def test_a_host_the_room_does_not_answer_on_is_refused(self):
        self.assertIn("address", refusal({"host": f"evil.example:{PORT}", "x-backtalk-room": "1"}))
        self.assertIn("address", refusal({"host": TAILNET_HOST, "x-backtalk-room": "1",
                                          "tailscale-user-login": ERIK}, hosts=()))
        self.assertIn("address", refusal({"x-backtalk-room": "1"}), "a request with no Host is refused")

    def test_another_sites_page_is_refused_by_its_origin(self):
        self.assertIn("another site", refusal({"host": f"127.0.0.1:{PORT}", "x-backtalk-room": "1",
                                               "origin": "https://evil.example"}))

    def test_a_call_without_the_rooms_header_is_refused_and_a_page_load_is_not(self):
        self.assertIn("own page", refusal({"host": f"127.0.0.1:{PORT}"}))
        self.assertIsNone(refusal({"host": f"127.0.0.1:{PORT}"}, needs_room_header=False))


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


if __name__ == "__main__":
    unittest.main()
