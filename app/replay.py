"""Recorded forecasts, served instead of Open-Meteo.

Live wind moves. A task cannot say "the right answer is: too light" while the
numbers change under it, and the same run on two days grades two different
worlds. A recording fixes both: one file holds Open-Meteo's own responses for a
set of spots, taken at one moment.

It also fixes the clock, without any clock. `fetch_forecast` reads "now" out of
the payload it was handed, and nothing else in a run knows the date -- not the
system prompt, not the agent -- so replaying a recording makes that moment the
present for everything downstream.

The recording is served at the HTTP boundary, so parsing, the hourly slice and
the `hours` argument all still run for real. Coordinates that were never
recorded are an error, never a quiet trip to the network: a replayed run that
sometimes reaches the internet is not a replayed run.
"""

import json
import pathlib

import httpx

# Coordinates reach Open-Meteo as text; a key is that text, to the precision a
# spot is stored with.
PLACES = 4


def key_for(lat, lon) -> str:
    return f"{float(lat):.{PLACES}f},{float(lon):.{PLACES}f}"


class Recording:
    """One moment, as Open-Meteo answered it."""

    def __init__(self, path: pathlib.Path | str):
        self.path = pathlib.Path(path)
        data = json.loads(self.path.read_text())
        self.name = data.get("name") or self.path.stem
        self.recorded_at = data.get("recorded_at", "")
        self.note = data.get("note", "")
        self.responses: dict[str, dict] = data["responses"]

    def payload(self, lat, lon) -> dict | None:
        return self.responses.get(key_for(lat, lon))

    def transport(self) -> httpx.MockTransport:
        """An httpx transport that answers from this recording."""

        def handle(request: httpx.Request) -> httpx.Response:
            params = request.url.params
            payload = self.payload(params.get("latitude"), params.get("longitude"))
            if payload is None:
                raise httpx.TransportError(
                    f"no forecast recorded for "
                    f"{key_for(params.get('latitude'), params.get('longitude'))} "
                    f"in {self.path.name}"
                )
            return httpx.Response(200, json=payload)

        return httpx.MockTransport(handle)

    def as_dict(self) -> dict:
        """What a run should remember about the data it was graded against."""
        return {"name": self.name, "recorded_at": self.recorded_at, "spots": len(self.responses)}


def write(path: pathlib.Path | str, *, name: str, recorded_at: str, note: str, responses: dict) -> None:
    """Save a recording."""
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {"name": name, "recorded_at": recorded_at, "note": note, "responses": responses},
            indent=1,
        )
        + "\n"
    )
