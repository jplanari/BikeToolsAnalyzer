"""The phone API on a shared server: riders sign in with their account and the API accepts only account sessions."""
import io
import json

import pytest

from src.api import app as api
from src.data import db
from src.data.db import accounts as acc
from tests.test_accounts_core import quick, signed_up, verified  # noqa: F401 (fixtures and helpers)
from tests.test_db import temp_db  # noqa: F401 (fixture quick needs)
from tests.test_api import Client


@pytest.fixture
def server(quick, monkeypatch):
    monkeypatch.setenv("BIKETOOLS_SERVER_MODE", "1")
    monkeypatch.setattr(api, "_throttle", api.Throttle())
    return quick


def post(path, body=None, token=None, remote="10.0.0.1", raw=None):
    data = raw if raw is not None else (json.dumps(body).encode() if body is not None else b"")
    env = {"REQUEST_METHOD": "POST", "PATH_INFO": path, "QUERY_STRING": "", "REMOTE_ADDR": remote,
           "CONTENT_LENGTH": str(len(data)), "CONTENT_TYPE": "application/json", "wsgi.input": io.BytesIO(data)}
    if token:
        env["HTTP_AUTHORIZATION"] = f"Bearer {token}"
    out = {}

    def start(status, hdrs):
        out["code"], out["headers"] = int(status.split()[0]), dict(hdrs)
    body_out = b"".join(api.application(env, start))
    out["json"] = json.loads(body_out) if body_out else None
    return out


def sign_in(email="nuria@example.com", password="a long password"):
    return post("/api/v1/login", {"email": email, "password": password})


def test_ping_tells_the_phone_which_kind_of_server_it_is(server, monkeypatch):
    assert Client().get("/api/v1/ping", token=None)["json"]["mode"] == "server"
    monkeypatch.delenv("BIKETOOLS_SERVER_MODE")
    assert Client().get("/api/v1/ping", token=None)["json"]["mode"] == "desktop"


def test_sign_in_gives_a_phone_session_that_reads_the_riders_data(server):
    verified(server)
    r = sign_in()
    assert r["code"] == 200 and r["json"]["rider"] == "Nuria" and r["json"]["token"]
    assert r["headers"]["Cache-Control"] == "no-store"
    phone = Client(r["json"]["token"])
    assert phone.get("/api/v1/me")["json"]["name"] == "Nuria"
    assert phone.get("/api/v1/rides")["json"]["total"] == 0
    with db.connect() as c:
        assert c.execute("SELECT label FROM sessions").fetchall() == [("phone",)]


def test_sign_in_errors_are_told_apart_without_revealing_accounts(server):
    signed_up(server)                                                     # not confirmed yet
    assert sign_in()["code"] == 403 and sign_in()["json"]["error"] == "unverified"
    assert sign_in(password="not the password")["code"] == 401
    assert sign_in(email="nobody@example.com")["json"] == {"error": "wrong"}


def test_sign_in_is_throttled_like_the_website(server):
    verified(server)
    for _ in range(10):
        sign_in(password="wrong password")
    assert sign_in()["code"] == 429                                       # even the right password, for a while


def test_bad_sign_in_bodies_are_refused(server):
    assert post("/api/v1/login", raw=b"")["code"] == 400
    assert post("/api/v1/login", raw=b"not json")["code"] == 400
    assert post("/api/v1/login", raw=b"[1]")["code"] == 400
    assert post("/api/v1/login", {"email": "a@b.co"})["code"] == 400
    assert post("/api/v1/login", raw=b"x" * (api.MAX_BODY + 1))["code"] == 400
    assert Client().get("/api/v1/login", token=None)["code"] == 405


def test_signing_out_ends_the_session_and_so_does_sign_out_everywhere(server):
    verified(server)
    token = sign_in()["json"]["token"]
    assert post("/api/v1/logout", token=token)["code"] == 200
    assert Client(token).get("/api/v1/me")["code"] == 401
    token = sign_in()["json"]["token"]
    acc.logout_everywhere("Nuria")
    assert Client(token).get("/api/v1/me")["code"] == 401


def test_pairing_tokens_are_not_accepted_on_a_server(server):
    verified(server)
    pairing, _ = db.create_api_token("Nuria", "old phone")
    assert Client(pairing).get("/api/v1/me")["code"] == 401


def test_a_desktop_has_no_sign_in_and_accepts_pairing_tokens(quick, monkeypatch):
    monkeypatch.delenv("BIKETOOLS_SERVER_MODE", raising=False)
    monkeypatch.setattr(api, "_throttle", api.Throttle())
    db.save_user("Rider", 250, 170, 70.0, 180.0)
    assert post("/api/v1/login", {"email": "a@b.co", "password": "x"})["code"] == 404
    token, _ = db.create_api_token("Rider", "phone")
    assert Client(token).get("/api/v1/me")["json"]["name"] == "Rider"


def test_other_writes_stay_refused(server):
    verified(server)
    token = sign_in()["json"]["token"]
    assert post("/api/v1/rides", {}, token=token)["code"] == 405
    assert post("/api/v1/me", {}, token=token)["code"] == 405


def test_the_proxy_address_counts_only_when_trusted(server, monkeypatch):
    env = {"REMOTE_ADDR": "172.18.0.5", "HTTP_X_FORWARDED_FOR": "203.0.113.9, 172.18.0.1"}
    monkeypatch.delenv("BIKETOOLS_TRUST_PROXY", raising=False)
    monkeypatch.delenv("BIKETOOLS_API_TRUST_PROXY", raising=False)
    assert api._client(env) == "172.18.0.5"
    monkeypatch.setenv("BIKETOOLS_TRUST_PROXY", "1")
    assert api._client(env) == "203.0.113.9"
