# Build context is the repo root (see compose.yaml), matching the other
# services' Dockerfiles, even though this image only needs datasette/.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1

WORKDIR /app

RUN useradd --system --create-home datasette

COPY datasette/requirements.txt requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

USER datasette

EXPOSE 8001

# base_url tells Datasette it's mounted at /datasette/ behind Caddy, so the
# links it generates (table pages, CSV/JSON export, facets) carry that
# prefix instead of pointing at the site root.
CMD ["datasette", "serve", "/var/lib/wind/traffic.db", \
     "--host", "0.0.0.0", "--port", "8001", \
     "--setting", "base_url", "/datasette/"]
