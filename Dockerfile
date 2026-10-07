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
# The chat page borrows the eval harness's model providers and trajectory
# format. Named one by one on purpose: the rest of that package is the harness
# itself, and its recordings and graded runs have no business in a server image.
COPY --chown=wind:wind agent_evals/__init__.py agent_evals/providers.py \
     agent_evals/openai_chat.py agent_evals/trajectory.py agent_evals/

USER wind

EXPOSE 9463

CMD ["python", "-m", "app.server"]
