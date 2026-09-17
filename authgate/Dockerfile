# Build context is the repo root (see compose.yaml), matching the other
# services' Dockerfiles, even though this image only needs authgate/.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1

WORKDIR /app

RUN useradd --system --create-home authgate

COPY authgate/requirements.txt requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY --chown=authgate:authgate authgate/ authgate/

USER authgate

EXPOSE 8000

# One worker: the login lockout counter lives in process memory. This
# service never touches the traffic log -- no volume mount, no sqlite
# import, nothing to read even if it wanted to.
CMD ["gunicorn", "--bind", "0.0.0.0:8000", "--workers", "1", "--threads", "4", "authgate.app:create_app()"]
