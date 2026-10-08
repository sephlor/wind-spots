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

A recording answers one request, not any request for those coordinates. What
was asked for is kept beside each response, and a request that asks for
something else -- more days, other units -- is refused, saying what differed,
rather than handed numbers recorded for a different question.

Forecasts are not the only thing a run fetches. A name the gazetteer does not
know goes to Open-Meteo's geocoder, and a run that replays the weather but
looks places up live is still reaching the internet, and still not repeatable.
`GeocodeRecording` is the same idea keyed by name: Open-Meteo's own responses,
replayed. A name with no recording is answered as "no results", because an
unrecorded name is a place this run does not know, which is an answer the
resolver already has to handle; it is not an error.
"""

import functools
import json
import os
import pathlib

import httpx

# Coordinates reach Open-Meteo as text; a key is that text, to the precision a
# spot is stored with.
PLACES = 4


# Where a request is for, as opposed to what it asks about that place.
WHERE = ("latitude", "longitude")

# What every forecast recorded before recordings kept their requests was asked
# for. It is a fact about those files, not a copy of the client's parameters:
# when the client changes what it asks, this stays, and those files stop
# fitting until they are recorded again.
LEGACY_REQUEST = {
    "current": "wind_speed_10m,wind_gusts_10m,wind_direction_10m,temperature_2m",
    "hourly": "wind_speed_10m,wind_gusts_10m,wind_direction_10m",
    "wind_speed_unit": "kn",
    "temperature_unit": "fahrenheit",
    "timezone": "auto",
    "forecast_days": "2",
}


def key_for(lat, lon) -> str:
    return f"{float(lat):.{PLACES}f},{float(lon):.{PLACES}f}"


def asked_for(params) -> dict[str, str]:
    """The part of a forecast request that decides what comes back, as text:
    everything but where."""
    return {name: str(value) for name, value in dict(params).items() if name not in WHERE}


class RecordingMismatch(httpx.TransportError):
    """A recording holds an answer for these coordinates, but to another question."""


def replay_path() -> str | None:
    """The forecast recording the environment names, if it names one."""
    recorded = os.environ.get("FORECAST_REPLAY", "").strip()
    return recorded if recorded and recorded.lower() != "off" else None


class Recording:
    """One moment, as Open-Meteo answered it."""

    def __init__(self, path: pathlib.Path | str):
        self.path = pathlib.Path(path)
        data = json.loads(self.path.read_text())
        self.name = data.get("name") or self.path.stem
        self.recorded_at = data.get("recorded_at", "")
        self.note = data.get("note", "")
        self.responses: dict[str, dict] = data["responses"]
        # What each response was the answer to. Files from before this was
        # kept have none, and were all asked the same thing.
        self.requests: dict[str, dict] = data.get("requests") or {}

    def payload(self, lat, lon) -> dict | None:
        return self.responses.get(key_for(lat, lon))

    def request(self, lat, lon) -> dict[str, str]:
        """What the response for these coordinates was asked for."""
        return self.requests.get(key_for(lat, lon), LEGACY_REQUEST)

    def transport(self) -> httpx.MockTransport:
        """An httpx transport that answers from this recording."""

        def handle(request: httpx.Request) -> httpx.Response:
            params = request.url.params
            where = params.get("latitude"), params.get("longitude")
            payload = self.payload(*where)
            if payload is None:
                raise httpx.TransportError(
                    f"no forecast recorded for {key_for(*where)} in {self.path.name}"
                )
            asked, recorded = asked_for(params), self.request(*where)
            if asked != recorded:
                differs = "; ".join(
                    f"{name} was {recorded.get(name, 'not sent')!r}, now {asked.get(name, 'not sent')!r}"
                    for name in sorted(asked.keys() | recorded.keys())
                    if asked.get(name) != recorded.get(name)
                )
                raise RecordingMismatch(
                    f"{self.path.name} holds {key_for(*where)}, but recorded for a different "
                    f"request ({differs}). Record it again for this one."
                )
            return httpx.Response(200, json=payload)

        return httpx.MockTransport(handle)

    def as_dict(self) -> dict:
        """What a run should remember about the data it was graded against."""
        return {"name": self.name, "recorded_at": self.recorded_at, "spots": len(self.responses)}


def write(
    path: pathlib.Path | str,
    *,
    name: str,
    recorded_at: str,
    note: str,
    responses: dict,
    requests: dict | None = None,
) -> None:
    """Save a recording. `requests` says what each response was asked for, by
    the same key; a response without one is taken to be from before that was kept."""
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {"name": name, "recorded_at": recorded_at, "note": note, "responses": responses}
    if requests:
        data["requests"] = requests
    path.write_text(json.dumps(data, indent=1) + "\n")


# --- Geocodes ------------------------------------------------------------------


def _name_key(name: str) -> str:
    """Open-Meteo's search ignores case and outer spaces, so the lookup does too."""
    return name.strip().casefold()


class GeocodeRecording:
    """Open-Meteo's geocoder, as it answered for a set of names.

    The file is a JSON object from the name searched for to the response it
    got, the shape evals/resolver keeps its own geocoder recordings in.
    """

    def __init__(self, path: pathlib.Path | str | None = None):
        self.path = pathlib.Path(path) if path else None
        recorded = json.loads(self.path.read_text(encoding="utf-8")) if self.path else {}
        self.responses: dict[str, dict] = {_name_key(name): response for name, response in recorded.items()}
        # Names asked for and not found, in the order they were first asked.
        # Each was answered as "no results"; whoever ran the replay may want
        # to record them.
        self.unrecorded: list[str] = []

    def payload(self, name: str) -> dict:
        found = self.responses.get(_name_key(name))
        if found is None:
            if name not in self.unrecorded:
                self.unrecorded.append(name)
            return {}
        return found

    def transport(self) -> httpx.MockTransport:
        """An httpx transport that answers from this recording, and never raises."""

        def handle(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json=self.payload(request.url.params.get("name", "")))

        return httpx.MockTransport(handle)


@functools.lru_cache(maxsize=None)
def geocode_recording(path: str | None) -> GeocodeRecording:
    """The geocode recording at a path, read once, so what it was asked and
    could not answer adds up over a run. With no path it knows no names."""
    return GeocodeRecording(path)


def geocode_replay() -> GeocodeRecording | None:
    """The geocode recording to answer from, or None to use the network.

    Geocoding is replayed whenever forecasts are: a run that replays one and
    fetches the other is not a replayed run. GEOCODE_REPLAY names the file;
    left unset during a replay, every name is unknown, which is still not a
    trip to the network.
    """
    if replay_path() is None:
        return None
    named = os.environ.get("GEOCODE_REPLAY", "").strip()
    return geocode_recording(named if named and named.lower() != "off" else None)
