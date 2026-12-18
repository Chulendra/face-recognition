import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from facerec.api import create_app
from facerec.config import Settings
from facerec.fetch import ImageFetcher, ImageFetchError, check_ip

from .conftest import make_jpeg

ALICE = (200, 120, 60)
IMG = make_jpeg(ALICE)


class _Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        port = self.server.server_address[1]
        routes = {
            "/face.png": (200, {"Content-Type": "image/png"}, IMG),
            "/big.png": (200, {}, b"x" * 5000),
            "/missing.png": (404, {}, b""),
            "/hop": (302, {"Location": "/face.png"}, b""),
            "/loop": (302, {"Location": "/loop"}, b""),
            "/to-metadata": (302, {"Location": "http://169.254.169.254/latest/meta-data/"}, b""),
            "/to-localhost-name": (302, {"Location": f"http://localhost:{port}/face.png"}, b""),
        }
        status, headers, body = routes.get(self.path, (404, {}, b""))
        self.send_response(status)
        for k, v in headers.items():
            self.send_header(k, v)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@pytest.fixture(scope="module")
def server():
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()


@pytest.mark.parametrize("ip", ["127.0.0.1", "10.1.2.3", "192.168.0.10", "172.16.0.1", "169.254.169.254",
                                "0.0.0.0", "::1", "fe80::1", "fc00::1", "::ffff:127.0.0.1", "224.0.0.1"])
def test_non_public_ips_blocked(ip):
    with pytest.raises(ImageFetchError, match="non-public"):
        check_ip(ip, allow_private=False)


def test_public_ip_allowed():
    check_ip("8.8.8.8", allow_private=False)
    check_ip("2606:4700:4700::1111", allow_private=False)


@pytest.mark.parametrize("url,msg", [
    ("file:///etc/passwd", "http and https"),
    ("ftp://example.com/a.jpg", "http and https"),
    ("http://user:pw@example.com/a.jpg", "credentials"),
    ("http:///nohost", "no host"),
])
def test_bad_urls_rejected(url, msg):
    with pytest.raises(ImageFetchError, match=msg):
        ImageFetcher(1000).fetch(url)


def test_default_blocks_loopback_server(server):
    with pytest.raises(ImageFetchError, match="non-public"):
        ImageFetcher(1_000_000).fetch(f"{server}/face.png")
    with pytest.raises(ImageFetchError, match="non-public"):   # by hostname too, vetted at connect time
        ImageFetcher(1_000_000).fetch(server.replace("127.0.0.1", "localhost") + "/face.png")


def test_allowlist():
    with pytest.raises(ImageFetchError, match="not in the allowed"):
        ImageFetcher(1000, allowed_hosts=["cdn.example.com"]).fetch("https://evil.com/a.jpg")


def test_fetch_redirects_and_limits(server):
    f = ImageFetcher(1_000_000, allow_private=True)   # loopback test server needs this
    assert f.fetch(f"{server}/face.png") == IMG
    assert f.fetch(f"{server}/hop") == IMG
    with pytest.raises(ImageFetchError, match="HTTP 404"):
        f.fetch(f"{server}/missing.png")
    with pytest.raises(ImageFetchError, match="redirects"):
        f.fetch(f"{server}/loop")
    with pytest.raises(ImageFetchError, match="exceeds"):
        ImageFetcher(1000, allow_private=True).fetch(f"{server}/big.png")
    f.close()


def test_redirect_to_private_blocked_even_when_origin_allowed(server):
    # origin passes the allowlist, the redirect target does not
    f = ImageFetcher(1_000_000, allowed_hosts=["127.0.0.1"], allow_private=True)
    with pytest.raises(ImageFetchError, match="not in the allowed"):
        f.fetch(f"{server}/to-localhost-name")
    with pytest.raises(ImageFetchError, match="not in the allowed"):
        f.fetch(f"{server}/to-metadata")


def _client(service, **kw):
    s = Settings(admin_api_key=SecretStr("k"), _env_file=None, **kw)
    return TestClient(create_app(service=service, settings=s))


def test_enroll_by_url_end_to_end(service, server):
    hdr = {"X-API-Key": "k"}
    with _client(service, url_fetch_allow_private=True) as c:
        r = c.post("/enroll", headers=hdr, data={"person_id": "alice", "image_urls": [f"{server}/face.png",
                                                                                     f"{server}/hop"]})
        assert r.status_code == 200, r.text
        assert r.json()["images_used"] == 2
        # files + URLs mixed
        r = c.post("/enroll", headers=hdr, data={"person_id": "alice2", "image_urls": f"{server}/face.png"},
                   files=[("images", ("a.png", IMG))])
        assert r.status_code == 200 and r.json()["images_used"] == 2
        q = c.post("/recognize", files={"image": ("q.png", IMG)}).json()
        assert q["faces"][0]["match"]["person_id"] in {"alice", "alice2"}

        r = c.post("/enroll", headers=hdr, data={"person_id": "x", "image_urls": f"{server}/missing.png"})
        assert r.status_code == 422 and "image_urls[0]" in r.json()["detail"]
        assert c.post("/enroll", headers=hdr, data={"person_id": "x"}).status_code == 422
        assert c.post("/enroll", data={"person_id": "x", "image_urls": f"{server}/face.png"}).status_code == 401

    with _client(service) as c:   # defaults: loopback server is refused
        r = c.post("/enroll", headers=hdr, data={"person_id": "x", "image_urls": f"{server}/face.png"})
        assert r.status_code == 422 and "non-public" in r.json()["detail"]
    with _client(service, url_fetch_enabled=False) as c:
        r = c.post("/enroll", headers=hdr, data={"person_id": "x", "image_urls": f"{server}/face.png"})
        assert r.status_code == 422 and "disabled" in r.json()["detail"]
    with _client(service, url_fetch_max_urls=1) as c:
        r = c.post("/enroll", headers=hdr, data={"person_id": "x", "image_urls": [f"{server}/a", f"{server}/b"]})
        assert r.status_code == 422 and "at most 1" in r.json()["detail"]
