import base64

import pytest
from werkzeug.security import generate_password_hash

from authgate.auth import LoginLimiter, decode_password_hash
from authgate.tests.conftest import PASSWORD, csrf_from


def login_page(client, next_path=None):
    return client.get("/login", query_string={"next": next_path} if next_path else None)


def attempt_login(client, password, csrf=None, next_path=None):
    resp = login_page(client, next_path)
    token = csrf if csrf is not None else csrf_from(resp.data)
    return client.post(
        "/login",
        data={"password": password, "csrf_token": token},
        query_string={"next": next_path} if next_path else None,
    )


# --- password hash encoding ------------------------------------------------
# Werkzeug's raw hash format (method$salt$hash) breaks under Docker Compose's
# .env variable interpolation, which truncates a value at a literal `$` it
# can't resolve. hash_password.py base64-wraps the hash to avoid that.


def test_decode_password_hash_round_trips():
    raw = generate_password_hash(PASSWORD)
    assert "$" in raw  # otherwise this test wouldn't be exercising anything
    encoded = base64.urlsafe_b64encode(raw.encode()).decode()
    assert decode_password_hash(encoded) == raw


def test_decode_password_hash_rejects_garbage():
    with pytest.raises(ValueError, match="not valid base64"):
        decode_password_hash("not base64 at all $$$")


# --- index: the whole point of this app -------------------------------------


def test_index_redirects_to_datasette(client):
    resp = client.get("/")
    assert resp.status_code == 302
    assert resp.headers["Location"] == "/datasette/"


# --- /_authcheck (Caddy forward_auth gate for Datasette) --------------------


def test_authcheck_denies_when_unauthenticated_and_points_back_at_the_request(client):
    resp = client.get(
        "/_authcheck", headers={"X-Forwarded-Uri": "/datasette/traffic/get_wind_forecast_spots"}
    )
    assert resp.status_code == 302
    assert resp.headers["Location"] == (
        "/auth/login?next=/datasette/traffic/get_wind_forecast_spots"
    )


def test_authcheck_allows_when_authenticated(client):
    attempt_login(client, PASSWORD)
    resp = client.get("/_authcheck", headers={"X-Forwarded-Uri": "/datasette/traffic"})
    assert resp.status_code == 204


def test_authcheck_falls_back_to_default_destination_without_the_header(client):
    resp = client.get("/_authcheck")
    assert resp.headers["Location"] == "/auth/login?next=/datasette/"


def test_authcheck_rejects_protocol_relative_next(client):
    resp = client.get("/_authcheck", headers={"X-Forwarded-Uri": "//evil.example/phish"})
    assert resp.headers["Location"] == "/auth/login?next=/datasette/"


# --- bad password ------------------------------------------------------------


def test_wrong_password_is_rejected(client):
    resp = attempt_login(client, "not the password")
    assert resp.status_code == 401
    assert b"Wrong password" in resp.data

    # No session was granted.
    assert client.get("/logout").status_code == 302


def test_correct_password_grants_a_session(client):
    resp = attempt_login(client, PASSWORD)
    assert resp.status_code == 302
    assert resp.headers["Location"] == "/datasette/"
    assert client.get("/_authcheck").status_code == 204


def test_correct_password_honors_next(client):
    resp = attempt_login(client, PASSWORD, next_path="/datasette/traffic")
    assert resp.headers["Location"] == "/datasette/traffic"


def test_already_authenticated_login_redirects_instead_of_reprompting(client):
    attempt_login(client, PASSWORD)
    resp = client.get("/login", query_string={"next": "/datasette/traffic"})
    assert resp.status_code == 302
    assert resp.headers["Location"] == "/datasette/traffic"


def test_login_requires_a_valid_csrf_token(client):
    resp = attempt_login(client, PASSWORD, csrf="not-the-real-token")
    assert resp.status_code == 400
    assert client.get("/_authcheck").status_code != 204  # still logged out


# --- lockout ------------------------------------------------------------


def test_repeated_failures_lock_out_further_attempts(client):
    for _ in range(5):
        resp = attempt_login(client, "wrong")
        assert resp.status_code == 401

    # The 6th attempt is locked out even though the password is now correct.
    resp = attempt_login(client, PASSWORD)
    assert resp.status_code == 429
    assert b"Too many attempts" in resp.data
    assert client.get("/_authcheck").status_code != 204


def test_lockout_is_keyed_by_address_and_expires():
    limiter = LoginLimiter(max_failures=2, lockout_seconds=0)
    limiter.record_failure("1.2.3.4")
    limiter.record_failure("1.2.3.4")
    assert limiter.retry_after("1.2.3.4") == 0  # lockout window already elapsed
    assert limiter.retry_after("9.9.9.9") == 0  # unaffected address

    limiter = LoginLimiter(max_failures=2, lockout_seconds=300)
    limiter.record_failure("1.2.3.4")
    limiter.record_failure("1.2.3.4")
    assert limiter.retry_after("1.2.3.4") > 0

    limiter.record_success("1.2.3.4")
    assert limiter.retry_after("1.2.3.4") == 0


# --- logout ------------------------------------------------------------


def test_logout_page_requires_login(client):
    resp = client.get("/logout")
    assert resp.status_code == 302
    assert resp.headers["Location"].startswith("/login")


def test_logout_clears_the_session(client):
    attempt_login(client, PASSWORD)
    page = client.get("/logout")
    assert page.status_code == 200
    token = csrf_from(page.data)

    resp = client.post("/logout", data={"csrf_token": token})
    assert resp.status_code == 302
    assert client.get("/_authcheck").status_code != 204


def test_logout_requires_csrf_token(client):
    attempt_login(client, PASSWORD)
    resp = client.post("/logout", data={"csrf_token": "bogus"})
    assert resp.status_code == 400
    assert client.get("/_authcheck").status_code == 204  # still logged in
