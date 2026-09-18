import re

import pytest
from werkzeug.security import generate_password_hash

from authgate.app import create_app
from authgate.auth import Config

PASSWORD = "correct horse battery staple"


@pytest.fixture
def config():
    return Config(
        password_hash=generate_password_hash(PASSWORD),
        secret_key="test-secret-key",
        secure_cookies=False,  # the test client talks plain HTTP
        session_hours=12,
    )


@pytest.fixture
def app(config):
    return create_app(config)


@pytest.fixture
def client(app):
    return app.test_client()


def csrf_from(html: bytes) -> str:
    match = re.search(rb'name="csrf_token" value="([^"]+)"', html)
    assert match, "no csrf token in response"
    return match.group(1).decode()
