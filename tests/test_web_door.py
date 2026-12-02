"""These prove the room's door on the served routes themselves, without starting the room.

The test client is never entered as a context, so the lifespan, and with it the
voice model and the Claude session, never starts. Every request here is either
refused at the door or is the page itself, so no route reaches the room.
"""
import unittest

from starlette.testclient import TestClient

from backtalk import web

TAILNET_HOST = "desk.example.ts.net"
ERIK = "erik@example.com"
PAGE_POLICY = ("default-src 'self'; script-src 'unsafe-inline' blob:; style-src 'unsafe-inline'; img-src 'self'; "
               "media-src blob:; connect-src 'self'; worker-src blob:; frame-ancestors 'none'; base-uri 'none'; "
               "form-action 'none'")


class TheSocketDoor(unittest.TestCase):
    def setUp(self):
        self.saved = {key: web.CFG[key] for key in ("room_hosts", "room_allowed_logins")}
        self.saved_door = web.LOCAL_DOOR
        web.CFG["room_hosts"] = [TAILNET_HOST]
        web.CFG["room_allowed_logins"] = [ERIK]
        web.LOCAL_DOOR = False
        self.client = TestClient(web.app)

    def tearDown(self):
        web.CFG.update(self.saved)
        web.LOCAL_DOOR = self.saved_door

    def every_route(self):
        """Each served path with the methods it answers, a token standing in for a path parameter."""
        for route in web.app.routes:
            yield route.path.replace("{token}", "sometoken"), sorted(route.methods - {"HEAD"})

    def test_every_route_refuses_a_visitor_without_a_login(self):
        for host in (f"127.0.0.1:{web.CFG['room_port']}", f"localhost:{web.CFG['room_port']}", TAILNET_HOST):
            for path, methods in self.every_route():
                for method in methods:
                    answer = self.client.request(method, path, headers={"host": host, "x-backtalk-room": "1"})
                    self.assertEqual(answer.status_code, 403, f"{method} {path} on {host}")

    def test_the_page_comes_with_headers_that_keep_it_from_being_framed(self):
        answer = self.client.get("/", headers={"host": TAILNET_HOST, "tailscale-user-login": ERIK})
        self.assertEqual(answer.status_code, 200)
        self.assertEqual(answer.headers["x-frame-options"], "DENY")
        self.assertEqual(answer.headers["referrer-policy"], "no-referrer")
        self.assertEqual(answer.headers["x-content-type-options"], "nosniff")
        self.assertEqual(answer.headers["content-security-policy"], PAGE_POLICY)


if __name__ == "__main__":
    unittest.main()
