# Resolver evals

Unit tests (`tests/test_resolver.py`) pin down how the resolver behaves on a
small fixed corpus. This measures how good its answers are on the real corpus
in `data/`. Run it before and after changing the data, the fuzzy scorer or a
geocoder backend, and compare the output.

```bash
.venv/bin/python evals/resolver/run_eval.py                          # score, show in a web page
.venv/bin/python evals/resolver/run_eval.py --cli                    # score, print to the terminal
.venv/bin/python evals/resolver/run_eval.py --cli --update-baseline  # score, then save as baseline
.venv/bin/python evals/resolver/run_eval.py --cli --live-geocode      # score against the real geocoder (network)
```

## The geocoder in the eval

The resolver under test has its real geocoder, `OpenMeteoGeocoder`. By default
it is answered from `geocode_fixtures.json` instead of the network: Open-Meteo's
own responses, recorded once and replayed by name, so parsing, the landform
filter and the resolver's choice all run for real while the score stays put and
needs no connection. A name with no recording is answered as "no results".

`--live-geocode` (with `--cli`) asks Open-Meteo instead. Use it to check that the
recordings still match the world.

Only rows with a `bias` reach the geocoder, and only when nothing in `data/`
matched, so a new row of that kind needs a recording. Record one by saving the
raw response under the utterance:

```bash
curl -s 'https://geocoding-api.open-meteo.com/v1/search?name=Sausalito&count=20&language=en&format=json'
```

The web page (http://127.0.0.1:8002, `--port N` to change; local development
only, no auth) shows the current run beside `baseline.json`, with every changed
row highlighted. Two buttons:

- **Rerun eval** scores again in a fresh process, picking up edits to the eval
  set, the data or the resolver code.
- **Update baseline** saves the results on screen as `baseline.json`.

The baseline only changes when you update it, so the loop is: add rows or change
the resolver or data, rerun to see what moved, and update the baseline once the
result is what you want.

Exit codes (`--cli`): `0` every row passed; `1` a row failed; `2` the eval set is
malformed, and nothing was scored.

Each line is parsed into an `EvalRow` (in `run_eval.py`), which rejects: invalid
JSON, unknown or missing fields, a `match` or `layer` that doesn't exist, the
wrong number of gold ids for the `match`, `layer` on a non-`top` row, a `near`
row without `expect_near`, `no_extras` on a row with no gold ids, a `min_score` outside (0, 1], a `min_score` or `confirm` on a `none` row, out-of-range coordinates, a `within_km` that isn't
positive, a `limit` below 1, and a duplicate row. Every bad line is listed with
its line number.

## eval_set.jsonl

One JSON object per line. Entries are what reaches `Resolver.resolve()`: a spot
reference, not a full sentence.

```json
{"utterance": "3rd ave", "gold_spot_ids": ["spot_…", "spot_…"], "match": "all", "notes": "…"}
```

`match` says what the resolver's candidate list must look like. `layer` and
`expect_near` (below) can add a check on the first candidate:

| `match` | gold ids | passes when |
|---|---|---|
| `top` | exactly 1 | that spot is the first candidate |
| `all` | 1 or more | every gold spot is among the candidates |
| `none` | 0 | there are no candidates |
| `near` | 0 | the first candidate is within `expect_near` of a point, whatever produced it |

The set is meant to cover:

- **each layer**: `top` rows with `layer` set to `exact`, `alias` and `fuzzy`;
- **homonyms**: `all` rows (every same-named place comes back, whatever the
  order), and `top` rows with a `bias` (the local one comes first);
- **not a spot**: `none` rows for real places that aren't wind spots and for
  nonsense;
- **places with no spot id**: `near` rows, asserting where the answer lands
  rather than which spot it is. These are what the geocoder is judged on: the
  same name asked from two places (Point Richmond, California and Wisconsin), and
  a real town with no spot in `data/`;
- **things a geocoder must not answer with**: `none` rows for a mountain (Mount
  Diablo), a place only far from the caller (Secret Cove), and a real place asked
  with no bias at all (Sausalito).

TODO: expand the set with edge cases: names close to a real spot that aren't
one, non-Latin names, names that differ only by an accent, and more homonyms.

Gold answers are spot ids, not slugs: ids never change, slugs can be renamed.
Use gold ids only for spots that are in `data/`. For a place that isn't, use
`match: near` with its coordinates, so the row can be added before (or without)
the spot. A `near` row can stay as it is once its spot is added to `data/`: it
keeps passing as long as the first candidate lands near the point, so there's no
need to switch it to a gold id. A gold id that isn't in `data/` is an error in
the eval set, but it doesn't stop the run: the row is still scored, and fails
with "gold spot not in the corpus".

A row is identified by its utterance plus its bias, so the same utterance can
appear once per bias.

Optional fields:

- `layer`: on `top` rows, the resolver layer the first candidate must come
  from: `exact`, `alias` or `fuzzy`. The right spot from the wrong layer fails.
- `bias`: `{"lat", "lon", "radius_km"?}`, the `near` hint the caller would send.
  Keep it coarse (one decimal place).
- `expect_near`: `{"lat", "lon", "within_km"?}`, where the top hit must land
  (default 25 km). Required for `near`; an extra check on any other row.
- `no_extras`: on rows with gold ids, `true` fails the row if the candidates
  include any other spot (homonyms of a gold spot excepted, as under **extra
  candidates returned** below). Turn it on for rows that are already clean, so
  noise creeping back in fails a row instead of only moving a count.
- `min_score`: the first candidate must score at least this (0 to 1). For
  fuzzy matches the score is the resolver's confidence, so this is how a row
  says a typo of a known spot should not read as a coin flip.
- `confirm`: `true` if the first candidate is too weak to act on, so the caller
  should ask the user (`needs_confirmation` in `app/resolver.py`); `false` if it
  is safe to act on. A `false` row guards a confirmation bar against asking
  about a fair typo.
- `limit`: how many candidates to ask for (default 5, the resolver's default).
  A `match: all` row with more gold ids than this can never pass.

## Output

Most counts are of rows; retrieval recall counts gold spot ids.

- **rows passed**: rows whose `match` rule (plus `layer` and `expect_near`, if
  set) held, out of every row in the file.
- **by match**: rows passed, per `match`.
- **by layer (top rows)**: `top` rows passed, per expected `layer`.
- **top-hit layer**: rows, by the resolver layer that produced their first
  candidate (`none` when nothing came back).
- **retrieval recall**: gold spot ids found anywhere in their row's
  candidates. Counted per gold id, so an `all` row with four ids counts four. A
  gold id found but not first is a ranking problem; not found at all is a data
  or matching problem.
- **extra candidates returned**: rows with gold ids whose candidates include
  other spots too, out of all rows with gold ids, each listed with those spots. Places with the same name as a
  gold spot (homonyms) don't count. A row can pass and still be listed here;
  this is where a noisy fuzzy scorer shows up.
- **MISSES**: every failing row and why.
- **vs baseline**: changes since `baseline.json` in the counts above, and every
  row whose result changed. Commit an updated baseline with any change that
  moves these numbers, so the diff shows the effect.

Look up gold ids with:

```bash
grep -n '"name"' data/*.json | grep -i "<name>"
```
