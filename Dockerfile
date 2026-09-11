FROM python:3.12-slim

# Logs to stdout
ENV PYTHONUNBUFFERED=1

WORKDIR /app

# Traffic log volume, owned before Docker seeds it.
RUN useradd --system --create-home wind \
    && mkdir -p /var/lib/wind \
    && chown wind:wind /var/lib/wind

# Dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Code
COPY --chown=wind:wind app/ app/
COPY --chown=wind:wind data/ data/

USER wind

EXPOSE 9463

CMD ["python", "-m", "app.server"]
