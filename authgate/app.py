"""Login gate for Datasette.

This app has no database access and no dashboard of its own -- it exists
only to say yes or no to a password, remember that in a signed session
cookie, and answer Caddy's forward_auth check for /datasette*. A bug here
can lock someone out or (worst case) leak a session; it can never touch
the traffic log, because it never opens it.
"""

import os
from datetime import timedelta
from urllib.parse import quote

from flask import Flask, abort, redirect, render_template, request, session, url_for
from werkzeug.middleware.proxy_fix import ProxyFix

from authgate.auth import (
    Config,
    LoginLimiter,
    csrf_token,
    csrf_valid,
    decode_password_hash,
    verify_password,
)

PUBLIC_ENDPOINTS = {"index", "login", "login_submit", "authcheck", "static"}

# Caddy's forward_auth calls /_authcheck directly, container-to-container,
# bypassing the /auth route entirely -- so unlike every other redirect in
# this app it can't recover the public login path from SCRIPT_NAME.
GATEWAY_LOGIN_PATH = "/auth/login"

# The only thing this whole app is a gate in front of.
DEFAULT_DESTINATION = "/datasette/"


def _config_from_env() -> Config:
    encoded_hash = os.environ.get("AUTHGATE_PASSWORD_HASH", "").strip()
    secret_key = os.environ.get("AUTHGATE_SECRET_KEY", "").strip()
    if not encoded_hash or not secret_key:
        raise RuntimeError(
            "AUTHGATE_PASSWORD_HASH and AUTHGATE_SECRET_KEY must both be set. "
            "Generate a hash with `python -m authgate.hash_password`."
        )
    return Config(
        password_hash=decode_password_hash(encoded_hash),
        secret_key=secret_key,
        secure_cookies=os.environ.get("AUTHGATE_SECURE_COOKIES", "true").strip().lower()
        != "false",
        session_hours=float(os.environ.get("AUTHGATE_SESSION_HOURS", "12")),
    )


def _safe_next(value: str | None) -> str:
    """Same-origin only: reject protocol-relative ("//host/...") and
    absolute URLs, which a "next" param could otherwise use to redirect a
    just-authenticated user off-site."""
    if not value or not value.startswith("/") or value.startswith("//"):
        return DEFAULT_DESTINATION
    return value


def create_app(config: Config | None = None) -> Flask:
    config = config or _config_from_env()

    app = Flask(__name__)
    # x_prefix reads X-Forwarded-Prefix (set by Caddy's handle_path /auth*)
    # into SCRIPT_NAME, so url_for() and redirects keep the /auth prefix.
    app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1, x_host=1, x_prefix=1)
    app.config.update(
        SECRET_KEY=config.secret_key,
        SESSION_COOKIE_HTTPONLY=True,
        SESSION_COOKIE_SECURE=config.secure_cookies,
        SESSION_COOKIE_SAMESITE="Strict",
        PERMANENT_SESSION_LIFETIME=timedelta(hours=config.session_hours),
    )
    limiter = LoginLimiter()

    @app.before_request
    def enforce_auth():
        if request.endpoint in PUBLIC_ENDPOINTS:
            return None
        if not session.get("authenticated"):
            next_target = request.script_root + request.path
            return redirect(url_for("login", next=next_target))
        return None

    @app.get("/")
    def index():
        return redirect(DEFAULT_DESTINATION)

    @app.get("/_authcheck")
    def authcheck():
        """Gate for Caddy's forward_auth in front of Datasette.

        204 when the session is authenticated; otherwise a redirect to the
        login page, which Caddy relays to the browser unmodified (any
        non-2xx response from a forward_auth check passes straight
        through). `X-Forwarded-Uri` is the URI the browser actually
        requested (Caddy sets it), so login can send them back to it.
        """
        if session.get("authenticated"):
            return "", 204
        original = _safe_next(request.headers.get("X-Forwarded-Uri"))
        return redirect(f"{GATEWAY_LOGIN_PATH}?next={quote(original, safe='/')}")

    @app.get("/login")
    def login():
        if session.get("authenticated"):
            return redirect(_safe_next(request.args.get("next")))
        return render_template("login.html", csrf_token=csrf_token(), error=None)

    @app.post("/login")
    def login_submit():
        key = request.remote_addr or "unknown"
        retry_after = limiter.retry_after(key)
        if retry_after:
            return (
                render_template(
                    "login.html",
                    csrf_token=csrf_token(),
                    error=f"Too many attempts. Try again in {retry_after}s.",
                ),
                429,
            )

        if not csrf_valid(request.form.get("csrf_token")):
            abort(400, description="Invalid or expired form. Reload and try again.")

        if verify_password(config.password_hash, request.form.get("password", "")):
            limiter.record_success(key)
            session.clear()
            session.permanent = True
            session["authenticated"] = True
            return redirect(_safe_next(request.args.get("next")))

        limiter.record_failure(key)
        return (
            render_template("login.html", csrf_token=csrf_token(), error="Wrong password."),
            401,
        )

    @app.get("/logout")
    def logout():
        return render_template("logout.html", csrf_token=csrf_token())

    @app.post("/logout")
    def logout_submit():
        if not csrf_valid(request.form.get("csrf_token")):
            abort(400, description="Invalid or expired form. Reload and try again.")
        session.clear()
        return redirect(url_for("login"))

    return app


if __name__ == "__main__":
    create_app().run(host="0.0.0.0", port=8000)
