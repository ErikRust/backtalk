"""These prove the room's door and its pairing on the served routes themselves, without starting the room.

The test client is never entered as a context, so the lifespan, and with it the
voice model and the Claude session, never starts. Every request here is either
refused at the door, pairs a device, or is the page itself, so no route reaches
the room. The room's folder is a temporary one, so no real device is touched.
"""
import tempfile
import time
import unittest

from starlette.testclient import TestClient

from backtalk import room, web

TAILNET_HOST = "desk.example.ts.net"
ERIK = "erik@example.com"
FROM_ERIK = {"host": TAILNET_HOST, "tailscale-user-login": ERIK}
PAGE_POLICY = ("default-src 'self'; script-src 'unsafe-inline' blob:; style-src 'unsafe-inline'; img-src 'self'; "
               "media-src blob:; connect-src 'self'; worker-src blob:; frame-ancestors 'none'; base-uri 'none'; "
               "form-action 'none'")


class TheSocketDoor(unittest.TestCase):
    def setUp(self):
        self.saved = {key: web.CFG[key] for key in ("room_hosts", "room_allowed_logins", "room_dir")}
        self.saved_door, self.saved_devices = web.LOCAL_DOOR, list(web.DEVICE_HASHES)
        web.CFG.update(room_hosts=[TAILNET_HOST], room_allowed_logins=[ERIK], room_dir=tempfile.mkdtemp())
        web.LOCAL_DOOR = False
        web.DEVICE_HASHES[:] = []
        self.client = TestClient(web.app, follow_redirects=False)

    def tearDown(self):
        web.CFG.update(self.saved)
        web.LOCAL_DOOR = self.saved_door
        web.DEVICE_HASHES[:] = self.saved_devices

    def pair_a_device(self) -> str:
        """Pair through a fresh link and return the Cookie header the device then sends."""
        answer = self.client.get(f"/pair?key={web.open_pairing()}", headers=FROM_ERIK)
        self.assertEqual(answer.status_code, 303)
        return f"{room.DEVICE_COOKIE}={answer.cookies[room.DEVICE_COOKIE]}"

    def every_route(self):
        """Each served path with the methods it answers, a token standing in for a path parameter."""
        for route in web.app.routes:
            yield route.path.replace("{token}", "sometoken"), sorted(route.methods - {"HEAD"})

    def test_every_route_refuses_a_visitor_without_a_login(self):
        cookie = self.pair_a_device()
        for host in (f"127.0.0.1:{web.CFG['room_port']}", f"localhost:{web.CFG['room_port']}", TAILNET_HOST):
            for path, methods in self.every_route():
                for method in methods:
                    answer = self.client.request(method, path, headers={"host": host, "x-backtalk-room": "1", "cookie": cookie})
                    self.assertEqual(answer.status_code, 403, f"{method} {path} on {host}")

    def test_every_route_refuses_erik_on_a_device_that_is_not_paired(self):
        self.pair_a_device()   # another of his devices is paired; this one is not
        for path, methods in self.every_route():
            for method in methods:
                answer = self.client.request(method, path, headers={**FROM_ERIK, "x-backtalk-room": "1"})
                self.assertEqual(answer.status_code, 403, f"{method} {path}")

    def test_a_paired_device_gets_the_page_with_headers_that_keep_it_from_being_framed(self):
        answer = self.client.get("/", headers={**FROM_ERIK, "cookie": self.pair_a_device()})
        self.assertEqual(answer.status_code, 200)
        self.assertEqual(answer.headers["x-frame-options"], "DENY")
        self.assertEqual(answer.headers["referrer-policy"], "no-referrer")
        self.assertEqual(answer.headers["x-content-type-options"], "nosniff")
        self.assertEqual(answer.headers["content-security-policy"], PAGE_POLICY)

    def test_the_cookie_a_pairing_sets_is_kept_from_scripts_and_from_other_sites(self):
        answer = self.client.get(f"/pair?key={web.open_pairing()}", headers=FROM_ERIK)
        cookie = answer.headers["set-cookie"].lower()
        for part in ("httponly", "samesite=lax", "secure", "path=/"):
            self.assertIn(part, cookie)

    def test_a_pairing_link_pairs_one_device_once(self):
        key = web.open_pairing()
        self.assertEqual(self.client.head(f"/pair?key={key}", headers=FROM_ERIK).status_code, 405, "a link preview does not use the link up")
        self.assertEqual(self.client.get(f"/pair?key={key}", headers=FROM_ERIK).status_code, 303)
        self.assertEqual(self.client.get(f"/pair?key={key}", headers=FROM_ERIK).status_code, 403, "the same link again")
        self.assertEqual(len(web.DEVICE_HASHES), 1)

    def test_a_wrong_key_a_run_out_link_and_a_visitor_without_a_login_do_not_pair(self):
        key = web.open_pairing()
        self.assertEqual(self.client.get("/pair?key=a-guess", headers=FROM_ERIK).status_code, 403)
        self.assertEqual(self.client.get("/pair", headers=FROM_ERIK).status_code, 403)
        self.assertEqual(self.client.get(f"/pair?key={key}", headers={"host": TAILNET_HOST}).status_code, 403)
        web.write_private(web.private_room_dir() / "pairing.json", {"hash": room.secret_hash(key), "expires": time.time() - 1})
        run_out = self.client.get(f"/pair?key={key}", headers=FROM_ERIK)
        self.assertEqual(run_out.status_code, 403)
        self.assertEqual(run_out.text, self.client.get("/pair?key=a-guess", headers=FROM_ERIK).text,
                         "a visitor is not told whether a link is open, run out or wrong")
        self.assertEqual(web.DEVICE_HASHES, [])

    def test_the_room_keeps_a_devices_hash_and_never_its_token(self):
        token = self.pair_a_device().split("=", 1)[1]
        stored = web.devices_file().read_text()
        self.assertNotIn(token, stored)
        self.assertIn(room.secret_hash(token), stored)

    def test_a_device_paired_at_one_door_does_not_open_the_other(self):
        cookie = self.pair_a_device()
        local_host = f"127.0.0.1:{web.CFG['room_port']}"
        web.LOCAL_DOOR = True
        web.load_devices()   # as the room does when it starts at the local door
        self.assertEqual(self.client.get("/", headers={"host": local_host, "cookie": cookie}).status_code, 403)
        local_pairing = self.client.get(f"/pair?key={web.open_pairing()}", headers={"host": local_host})
        local_cookie = f"{room.DEVICE_COOKIE}={local_pairing.cookies[room.DEVICE_COOKIE]}"
        self.assertEqual(self.client.get("/", headers={"host": local_host, "cookie": local_cookie}).status_code, 200)
        web.LOCAL_DOOR = False
        web.load_devices()
        self.assertEqual(self.client.get("/", headers={**FROM_ERIK, "cookie": local_cookie}).status_code, 403)
        self.assertEqual(self.client.get("/", headers={**FROM_ERIK, "cookie": cookie}).status_code, 200)

    def test_a_pairing_link_is_given_only_for_the_door_the_room_listens_at(self):
        self.assertEqual(web.pairing_links("K", local_door=False), [f"https://{TAILNET_HOST}/pair?key=K"])
        self.assertEqual(web.pairing_links("K", local_door=True), [f"http://127.0.0.1:{web.CFG['room_port']}/pair?key=K"])

    def test_nothing_is_left_to_approve_an_action_with(self):
        self.assertNotIn("/api/permission", [route.path for route in web.app.routes])


if __name__ == "__main__":
    unittest.main()
