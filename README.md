# acm-showcase

A runnable exercise of every feature in
[aiohttp-client-middlewares](https://github.com/aio-libs/aiohttp-client-middlewares),
written to find problems rather than to look good in a screenshot.

Each scenario stands up a real `aiohttp` server on a free port, drives the
middleware against it over a real socket, and asserts something specific. A
scenario that fails prints its name and traceback, so a regression in the
library surfaces as `digest / a nonce that ages out is refreshed and retried`
rather than a stack trace in the middle of a demo.

```console
$ python -m acm_showcase

digest
  ok    every algorithm RFC 7616 defines
        8 algorithms authenticated
  ok    qop=auth, qop=auth-int, and no qop (RFC 2069)
        auth, auth-int, absent
  ...

24/24 scenarios passed
```

The process exits non-zero if anything fails, so it works as a smoke test in
CI as well as by hand.

## Running it

```console
python -m venv .venv && . .venv/bin/activate
pip install -e .
python -m acm_showcase            # everything
python -m acm_showcase digest     # one group: digest, rate-limit, bearer, combined
```

`pyproject.toml` and `requirements.txt` pin the library to `master`, not to a
release: nothing is released yet, and the point of this repository is to
exercise the API as it stands. The rate-limiting scenarios below track
[aio-libs/aiohttp-client-middlewares#25][pr25], which made `acquire()` a
coroutine and left a single `RateLimiter` base class. Repoint at a tag once
one exists.

[pr25]: https://github.com/aio-libs/aiohttp-client-middlewares/pull/25

`mypy --strict` runs over the package as part of CI. That is not decoration:
`acm_showcase/typing_usage.py` exists only to be type-checked, because the
library's annotations can be wrong in ways no amount of running catches --
an inherited `clone()` returning the base type works perfectly at runtime
and only bites a caller who annotated something. Where a claim there is
about what mypy *rejects*, the `type: ignore` is the assertion: `--strict`
fails on an unused one, so the claim cannot quietly stop being true.

## What it covers

**Digest authentication** — all eight algorithms RFC 7616 defines, including
the `-sess` variants; `qop=auth`, `qop=auth-int` (with a body, so the body
hash actually participates) and the no-`qop` RFC 2069 form; preemptive auth
on and off, counting challenges to prove the difference; a nonce ageing out
mid-session; a wrong password terminating instead of looping; and credentials
staying scoped to the origin they were first used against.

**Rate limiting** — burst then throttle; `per_domain` on and off; the
caller's own limiter being used rather than a copy; a limiter that is
`acquire()` and `clone()` **and nothing else**, with `wait()` and `release()`
inherited unchanged from the base; an I/O-backed limiter that awaits a real
HTTP round trip *inside* `acquire()` and is driven end to end through the
middleware; the Redis sketch from the library's own docs run against a fake
Redis, in global mode and then under `per_domain`, where `clone(host)` keys
each host on the one backend; the timeout contract three ways — time spent acquiring charged against
the caller's budget, a delay past that budget refused up front instead of
slept, and a hanging `acquire()` that no timeout handed to `wait()` can stop;
a half-migrated synchronous `acquire()` passing the ABC and failing on first
use; `release()` returning a slot cancelled mid-sleep; `clone()` yielding
independent state and a fresh instance of the caller's own class, including
through `per_domain`; and every invalid configuration rejected up front.

**Bearer tokens** — against a token endpoint that rotates refresh tokens and
revokes the whole grant when one is used twice: concurrent requests sharing
one refresh; renewal before expiry; bodies resent whole after a 401, or the
401 returned when they cannot be; no token on a redirect to another origin;
WebSocket handshakes; a refused refresh token; a soak with timeouts,
revocations and short lifetimes at once; a token endpoint outage while the
current token is still valid; and values from a JSON answer that cannot be a
token. This branch pins the library to the branch of
[aio-libs/aiohttp-client-middlewares#42][pr42]; go back to `master` once it
is merged.

[pr42]: https://github.com/aio-libs/aiohttp-client-middlewares/pull/42

**Together** — digest or bearer with rate limiting. Digest is listed first, so
an authentication replay is throttled too, which is the ordering the library's
own docs recommend.

## Two things this turned up

**A `stale=true` on the very first exchange is not retried.** The middleware
allows two attempts per request. A first exchange spends both on
"unauthenticated → challenge → authenticated", so a `stale` challenge
arriving on that second attempt is stored but never used, and the caller sees
a 401. The next request succeeds, because the refreshed challenge was kept.
In practice a server ages a nonce out only after some successful requests, by
which point a challenge is cached and the retry is available — which is the
case `a nonce that ages out is refreshed and retried` covers. The edge is
pinned separately in `stale on the very first exchange is not retried` so
that a change in either direction is visible.

**Per-domain limiters are keyed on the host string alone.** `127.0.0.1` and
`localhost` get separate buckets even when they are the same server, and two
ports on one host share one. That is documented, and worth knowing before
relying on `per_domain=True` to isolate anything. The scenario asserts the
limiter registry rather than timing the requests, because connection latency
to `localhost` varies by machine and would otherwise masquerade as
throttling — which is exactly how it first failed on CI.

## Layout

| file | what it is |
| --- | --- |
| `acm_showcase/digest_server.py` | A configurable RFC 7616 digest server. Algorithm, `qop`, `realm`, `domain` and nonce expiry are all constructor arguments. |
| `acm_showcase/token_server.py` | An API with an OAuth 2.0 token endpoint: rotation, reuse detection, outages. |
| `acm_showcase/checks.py` | The scenarios, one function each, registered with a decorator. |
| `acm_showcase/typing_usage.py` | Typed usage nothing imports, there to be checked by `mypy --strict`. |
| `acm_showcase/__main__.py` | Runs them and reports. |

Adding a scenario is one decorated coroutine that returns a short string on
success and raises on failure.
