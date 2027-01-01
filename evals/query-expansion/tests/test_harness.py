"""Behavioral tests for the portable query expansion harness.

Only the HTTP opener and the monotonic clock are replaced; every other path is the real
fixture loader, arm runner, spend ledger, CLI and report. No sockets are opened.
"""

import contextlib
import email.message
import io
import json
import os
import subprocess
import sys
import tempfile
import shutil
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from collections.abc import Callable, Iterator
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request
from unittest.mock import patch

# A failing test can print its environment, and pytest then writes it into the log. Only these names stay, so a key from
# the shell that starts the suite cannot get there. This suite runs without tests/conftest.py, so it has its own copy.
_KEPT_NAMES = frozenset((
    "PATH", "HOME", "TMPDIR", "LANG", "TERM", "TZ", "USER", "LOGNAME", "SHELL", "VIRTUAL_ENV", "CI", "GITHUB_ACTIONS",
    "SSL_CERT_FILE", "SSL_CERT_DIR", "HERMES_AGENT_REPO", "HERMES_HOME",
    "LC_ALL", "LC_CTYPE", "LC_COLLATE", "LC_MESSAGES", "LC_MONETARY", "LC_NUMERIC", "LC_TIME",
    "PYTHONPATH", "PYTHONHOME", "PYTHONHASHSEED", "PYTHONUTF8", "PYTHONIOENCODING", "PYTHONUNBUFFERED", "PYTHONWARNINGS",
    "PYTHONDONTWRITEBYTECODE", "PYTHONPYCACHEPREFIX",
    "PYTEST_ADDOPTS", "PYTEST_PLUGINS", "PYTEST_DISABLE_PLUGIN_AUTOLOAD", "PYTEST_DEBUG_TEMPROOT", "PYTEST_VERSION",
    "PYTEST_CURRENT_TEST", "PYTEST_XDIST_WORKER", "PYTEST_XDIST_WORKER_COUNT", "PYTEST_XDIST_TESTRUNUID",
    # The host's conftest and runner hand these over.
    "HERMES_SCRATCH_DIR", "HERMES_GATEWAY_LOCK_DIR", "HERMES_DISABLE_LAZY_INSTALLS", "HERMES_TEST_POOLED_REPORT",
    "HERMES_TEST_SHUFFLE_SEED",
    # Windows cannot start a process or find its folders without these.
    "SYSTEMROOT", "SYSTEMDRIVE", "WINDIR", "COMSPEC", "PATHEXT", "TEMP", "TMP", "USERPROFILE", "USERNAME", "APPDATA",
    "LOCALAPPDATA", "PROGRAMDATA", "PROGRAMFILES",
))
for _name in list(os.environ):
    if _name.upper() not in _KEPT_NAMES:
        del os.environ[_name]

HARNESS_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HARNESS_DIR))

import harness  # noqa: E402
import metrics  # noqa: E402
import rewriters  # noqa: E402
import routes  # noqa: E402
from fixtures import Case, FixtureError, Message, TemporalBoundaries, load_cases  # noqa: E402

PUBLIC_CASES = HARNESS_DIR / "fixtures" / "public" / "cases.jsonl"
PUBLIC_CONFIG = HARNESS_DIR / "fixtures" / "public" / "config.json"
SECRET = "sk-neutral-credential-value"


class NativeHermesTests(unittest.TestCase):
    def test_offline_admission_and_exhausted_native_lanes(self) -> None:
        import httpx
        import native_hermes
        from agent import auxiliary_client
        from agent.secret_scope import set_multiplex_active
        from hermes_constants import (
            set_hermes_home_override,
            reset_hermes_home_override,
        )
        from hermes_cli import plugins

        case = load_cases(PUBLIC_CASES, TemporalBoundaries(None, None)).cases[0]
        messages = (Message("user", case.current_message),)
        primary = {
            "provider": "custom",
            "model": "primary",
            "base_url": "http://127.0.0.1:9/primary/v1",
            "api_key": "fixture-only",
        }
        backup = {
            **primary,
            "model": "backup",
            "base_url": "http://127.0.0.1:9/backup/v1",
        }
        main = {
            "provider": "custom",
            "default": "main",
            "base_url": "http://127.0.0.1:9/main/v1",
            "api_key": "fixture-only",
        }
        calls: list[dict[str, object]] = []

        def exhausted(
            transport: httpx.HTTPTransport, request: httpx.Request
        ) -> httpx.Response:
            calls.append({"url": str(request.url), "body": json.loads(request.content)})
            return httpx.Response(
                400, json={"error": {"message": "unsupported model"}}, request=request
            )

        cases = (
            ("missing-main", {"model": {}}, {}, "fixture main model", []),
            (
                "remote-main",
                {"model": {**main, "base_url": "http://192.0.2.1/v1"}},
                {},
                "loopback",
                [],
            ),
            (
                "main-key",
                {"model": {**main, "api_key": "not-fixture"}},
                {},
                "fixture-only",
                [],
            ),
            (
                "extra-fallback",
                {"fallback_providers": [backup]},
                {},
                "extra provider",
                [],
            ),
            ("legacy-fallback", {"fallback_model": backup}, {}, "extra provider", []),
            (
                "endpoint-override",
                {},
                {"CUSTOM_BASE_URL": "http://192.0.2.1/v1"},
                "CUSTOM_BASE_URL",
                [],
            ),
            ("route-provider", {}, {}, "configured primary", []),
            ("route-model", {}, {}, "configured primary", []),
            ("route-url", {}, {}, "configured primary", []),
            ("task-exhausted", {}, {}, None, ["primary", "backup"]),
            (
                "main-exhausted",
                {
                    "auxiliary": {
                        "memory_query_rewrite": {**primary, "fallback_chain": []}
                    }
                },
                {},
                None,
                ["primary", "main"],
            ),
        )
        set_multiplex_active(False)
        try:
            with (
                tempfile.TemporaryDirectory() as temporary,
                patch.dict(
                    os.environ,
                    {"OPENROUTER_API_KEY": "ambient-fixture-not-a-credential"},
                ),
                patch.object(httpx.HTTPTransport, "handle_request", exhausted),
            ):
                for name, overrides, environment, refusal, expected in cases:
                    with self.subTest(name=name), patch.dict(os.environ, environment):
                        home = Path(temporary) / name
                        target = home / "plugins/hermes-query-expansion"
                        target.mkdir(parents=True)
                        for filename in (
                            "__init__.py",
                            "expansion.py",
                            "history.py",
                            "plugin.yaml",
                            "requirements.txt",
                        ):
                            shutil.copyfile(
                                HARNESS_DIR.parents[1] / filename,
                                target / filename,
                            )
                        config = {
                            "plugins": {"enabled": ["hermes-query-expansion"]},
                            "model": main,
                            "auxiliary": {
                                "memory_query_rewrite": {
                                    **primary,
                                    "fallback_chain": [backup],
                                }
                            },
                            **overrides,
                        }
                        (home / "config.yaml").write_text(json.dumps(config))
                        route = routes.parse_routes(
                            [
                                http_route(
                                    provider="wrong"
                                    if name == "route-provider"
                                    else "custom",
                                    model="wrong"
                                    if name == "route-model"
                                    else "primary",
                                    base_url="http://127.0.0.1:9/wrong/v1"
                                    if name == "route-url"
                                    else primary["base_url"],
                                )
                            ]
                        )["route-a"]
                        token = set_hermes_home_override(home)
                        before = len(calls)
                        try:
                            if refusal:
                                with self.assertRaisesRegex(ValueError, refusal):
                                    native_hermes.adapter(messages, case, route)
                            else:
                                with self.assertRaisesRegex(
                                    Exception, "unsupported model"
                                ):
                                    native_hermes.adapter(messages, case, route)
                            self.assertEqual(
                                [call["body"]["model"] for call in calls[before:]],
                                expected,
                            )
                            for call in calls[before:]:
                                native_hermes.require_loopback(call["url"])
                            self.assertFalse((home / "auth.json").exists())
                        finally:
                            auxiliary_client.shutdown_cached_clients()
                            reset_hermes_home_override(token)
                print(
                    json.dumps(
                        {
                            "exhausted_native_physical_requests": calls,
                            "ambient_key": "fixture-only",
                            "multiplex": False,
                        }
                    )
                )
        finally:
            plugins._reset_plugin_managers_for_tests()

    def test_native_profiles_retry_fallback_and_offline_refusals(self) -> None:
        from agent import auxiliary_client
        from agent.secret_scope import (
            set_multiplex_active,
            set_secret_scope,
            reset_secret_scope,
        )
        from hermes_constants import (
            set_hermes_home_override,
            reset_hermes_home_override,
        )
        from hermes_cli import plugins
        import native_hermes

        calls: list[dict[str, object]] = []
        replies: list[tuple[int, str]] = []
        provenance: list[str] = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                calls.append({"path": self.path, "body": body})
                status, content = replies.pop(0)
                value = (
                    {
                        "error": {
                            "message": "unsupported model"
                            if status == 400
                            else "offline fixture"
                        }
                    }
                    if status != 200
                    else {
                        "id": "fixture",
                        "object": "chat.completion",
                        "created": 0,
                        "model": body["model"],
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": content},
                                "finish_reason": "stop",
                            }
                        ],
                    }
                )
                if body["model"] == "omitted-model":
                    value.pop("model", None)
                encoded = json.dumps(value).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

            def log_message(self, format: str, *args: object) -> None:
                return None

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.addCleanup(server.server_close)
        worker = threading.Thread(target=server.serve_forever)
        worker.start()
        self.addCleanup(worker.join)
        self.addCleanup(server.shutdown)
        endpoint = f"http://127.0.0.1:{server.server_port}"
        case = load_cases(PUBLIC_CASES, TemporalBoundaries(None, None)).cases[0]
        messages = (Message("user", case.current_message),)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            set_multiplex_active(True)
            try:
                for name in (
                    "a",
                    "b",
                    "a",
                    "retry",
                    "fallback",
                    "malformed",
                    "omitted-model",
                    "missing",
                ):
                    route = routes.parse_routes(
                        [
                            http_route(
                                provider="custom",
                                model=name,
                                base_url=endpoint + "/" + name + "/v1",
                            )
                        ]
                    )["route-a"]
                    home = root / name
                    if not home.exists():
                        target = home / "plugins/hermes-query-expansion"
                        target.mkdir(parents=True)
                        for filename in (
                            "__init__.py",
                            "expansion.py",
                            "history.py",
                            "plugin.yaml",
                            "requirements.txt",
                        ):
                            shutil.copyfile(
                                HARNESS_DIR.parents[1] / filename,
                                target / filename,
                            )
                        entry = {
                            "provider": "custom",
                            "model": name,
                            "base_url": endpoint + "/" + name + "/v1",
                            "api_key": "fixture-only",
                        }
                        if name == "missing":
                            del entry["api_key"]
                        entry["fallback_chain"] = [
                            {
                                "provider": "custom",
                                "model": "backup",
                                "base_url": endpoint + "/backup/v1",
                                "api_key": "fixture-only",
                            }
                        ]
                        (home / "config.yaml").write_text(
                            json.dumps(
                                {
                                    "plugins": {"enabled": ["hermes-query-expansion"]},
                                    "model": {
                                        "provider": "custom",
                                        "default": "main",
                                        "base_url": endpoint + "/main/v1",
                                        "api_key": "fixture-only",
                                    },
                                    "auxiliary": {
                                        "transient_retries": 1,
                                        "memory_query_rewrite": entry,
                                    },
                                }
                            )
                        )
                    ht = set_hermes_home_override(home)
                    st = set_secret_scope({}, profile_home=str(home))
                    before = len(calls)
                    try:
                        if name == "missing":
                            with self.assertRaisesRegex(ValueError, "fixture-only"):
                                native_hermes.adapter(messages, case, route)
                            self.assertEqual(len(calls), before)
                            continue
                        replies.extend(
                            [(503, "")]
                            if name == "retry"
                            else [(400, "")]
                            if name == "fallback"
                            else []
                        )
                        replies.append(
                            (
                                200,
                                "not-json"
                                if name == "malformed"
                                else json.dumps({"query": name}),
                            )
                        )
                        module = native_hermes.retrieval_plugin()
                        parser = sys.modules[module.__name__ + ".expansion"].parse_query
                        arm = rewriters.RewriteArm(
                            "native",
                            lambda *args: [],
                            parser,
                            rewriters.NativeTransport(native_hermes.adapter, route),
                            False,
                        )
                        runtime = harness.Runtime(
                            lambda *args: self.fail("direct route used"),
                            __import__("time").monotonic,
                            {},
                            False,
                            (),
                        )
                        result = harness.run_rewrite(arm, case, messages, {}, runtime)
                        self.assertEqual(
                            result.status,
                            "parse_failure" if name == "malformed" else "valid",
                        )
                        if name != "malformed":
                            self.assertEqual(result.query, name)
                            self.assertIn(str(home), result.evidence.response_provider)
                            provenance.append(result.evidence.response_provider)
                        self.assertEqual(
                            result.evidence.response_model,
                            "unknown"
                            if name == "omitted-model"
                            else "backup"
                            if name == "fallback"
                            else name,
                        )
                        expected = (
                            [name, name]
                            if name == "retry"
                            else [name, "backup"]
                            if name == "fallback"
                            else [name]
                        )
                        self.assertEqual(
                            [call["body"]["model"] for call in calls[before:]], expected
                        )
                        for call in calls[before:]:
                            self.assertEqual(
                                call["body"]["messages"],
                                [message.as_dict() for message in messages],
                            )
                            self.assertEqual(call["body"]["temperature"], 0)
                            self.assertEqual(
                                call["body"]["response_format"], {"type": "json_object"}
                            )
                        config = harness.Config((arm,), {route.name: route}, None, None)
                        row = harness.make_row(case, arm, result, config, runtime)
                        self.assertEqual(row["provider"], "custom")
                        self.assertEqual(row["model"], name)
                        self.assertEqual(
                            row["provider_evidence"]["response_model"],
                            result.evidence.response_model,
                        )
                        refusals, _ = harness.preflight(config, {}, True, {})
                        self.assertEqual(
                            refusals[0]["reason"], "native_paid_mode_unaccounted"
                        )
                    finally:
                        reset_secret_scope(st)
                        reset_hermes_home_override(ht)
                with self.assertRaises(ValueError):
                    native_hermes.require_loopback("https://paid.invalid/v1")
                print(
                    json.dumps(
                        {"native_physical_requests": calls, "loaded_paths": provenance}
                    )
                )
            finally:
                auxiliary_client.shutdown_cached_clients()
                plugins._reset_plugin_managers_for_tests()
                set_multiplex_active(False)


def case_record(case_id: str, **overrides: object) -> dict[str, object]:
    record: dict[str, object] = {
        "case_id": case_id,
        "group_id": f"group-{case_id}",
        "project_id": f"project-{case_id}",
        "split": "dev",
        "created_at": "2026-09-01T12:00:00+00:00",
        "input": {
            "current_message": f"lookup alpha-7 for {case_id}",
            "authored_history": [{"role": "user", "content": "earlier neutral turn"}],
            "history_status": "complete",
        },
        "labels": {
            "must_keep": ["alpha-7"],
            "gold_doc_ids": ["doc-a", "doc-b"],
            "useful_skills": ["skill-a"],
            "resolvable_from_inputs": True,
        },
        "retrieval": {"document_ids": ["doc-a", "doc-x"], "skill_ids": ["skill-z"]},
    }
    record.update(overrides)
    return record


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


class FakeResponse:
    """A streaming body whose every read advances the fake clock by one second."""

    def __init__(self, chunks: list[bytes], clock: FakeClock) -> None:
        self._chunks = list(chunks)
        self._clock = clock

    def read(self, size: int = -1) -> bytes:
        if not self._chunks:
            return b""
        self._clock.now += 1.0
        if size < 0:
            body = b"".join(self._chunks)
            self._chunks.clear()
            return body
        return self._chunks.pop(0)

    def __enter__(self) -> "FakeResponse":
        return self

    def __exit__(self, *_exc: object) -> None:
        return None


class FakeOpener:
    """Records every outbound request; replies from a queue of chunk lists or exceptions."""

    def __init__(
        self, replies: list[list[bytes] | Exception], clock: FakeClock | None = None
    ) -> None:
        self.replies = list(replies)
        self.clock = clock or FakeClock()
        self.requests: list[tuple[str, dict[str, str], dict[str, object], float]] = []

    def __call__(self, request: Request, timeout: float) -> FakeResponse:
        body = request.data
        assert isinstance(body, bytes)
        self.requests.append(
            (request.full_url, dict(request.header_items()), json.loads(body), timeout)
        )
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return FakeResponse(reply, self.clock)


def sse(*events: object, done: bool = True) -> list[bytes]:
    frames = [b"data: " + json.dumps(event).encode() + b"\n\n" for event in events]
    if done:
        frames.append(b"data: [DONE]\n\n")
    return frames


def nonstream(
    content: str, usage: dict[str, object] | None = None, **extra: object
) -> list[bytes]:
    body: dict[str, object] = {
        "choices": [
            {
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ]
    }
    if usage is not None:
        body["usage"] = usage
    body.update(extra)
    return [json.dumps(body).encode()]


USAGE = {
    "prompt_tokens": 100,
    "prompt_tokens_details": {"cached_tokens": 40},
    "completion_tokens": 30,
    "completion_tokens_details": {"reasoning_tokens": 20},
}

BUILDER_SOURCE = """
import json

def build(current_message, history, history_status, planning_evidence=None):
    return [{"role": "user", "content": json.dumps({
        "current_message": current_message, "history": history,
        "history_status": history_status, "planning_evidence": planning_evidence})}]

def parse(text):
    value = json.loads(text)
    if not isinstance(value, dict) or set(value) != {"query"} or not isinstance(value["query"], str):
        raise ValueError("InvalidExpansionResponse")
    return value["query"]

def documents(query, case):
    return ["doc-a", "doc-b"] if "alpha-7" in query else ["doc-x"]

def skills(query, case):
    return ["skill-a"]
"""


def http_route(**overrides: object) -> dict[str, object]:
    route: dict[str, object] = {
        "name": "route-a",
        "provider": "provider-a",
        "model": "model-a",
        "base_url": "https://provider.invalid/v1/chat/completions",
        "streaming": False,
        "timeout_seconds": 5,
        "key_env": "TEST_KEY",
        "extra_body": {},
        "pricing": {
            "input_per_million": 1.0,
            "cached_input_per_million": 0.5,
            "output_per_million": 2.0,
        },
        "input_token_bound": 100000,
        "output_token_bound": 1000,
        "bounds_provenance": "neutral fixture: provider-enforced limits as documented",
        "reservation_usd": 10.0,
        "retries": 0,
    }
    route.update(overrides)
    return route


class Workspace:
    """Disposable case/config/module files for one test."""

    counter = 0

    def __init__(self, directory: Path) -> None:
        Workspace.counter += 1
        self.dir = directory
        self.module = f"neutral_rewriter_{os.getpid()}_{Workspace.counter}"
        (directory / f"{self.module}.py").write_text(BUILDER_SOURCE, encoding="utf-8")
        self.cases = directory / "cases.jsonl"
        self.config = directory / "config.json"
        self.rows = directory / "out" / "rows.jsonl"
        self.report = directory / "out" / "report.json"

    def write_cases(self, *records: dict[str, object]) -> None:
        self.cases.write_text(
            "".join(json.dumps(record) + "\n" for record in records), encoding="utf-8"
        )

    def rewrite_arm(
        self, name: str, transport: dict[str, object], **extra: object
    ) -> dict[str, object]:
        arm: dict[str, object] = {
            "name": name,
            "kind": "rewrite",
            "builder": f"{self.module}:build",
            "parser": f"{self.module}:parse",
            "transport": transport,
        }
        arm.update(extra)
        return arm

    def write_config(
        self,
        arms: list[dict[str, object]],
        route_list: list[dict[str, object]] | None = None,
        **extra: object,
    ) -> None:
        config: dict[str, object] = {
            "import_paths": ["."],
            "routes": route_list or [],
            "arms": arms,
        }
        config.update(extra)
        self.config.write_text(json.dumps(config), encoding="utf-8")

    def rows_data(self) -> list[dict[str, object]]:
        return [
            json.loads(line)
            for line in self.rows.read_text(encoding="utf-8").splitlines()
        ]


def run_main(
    argv: list[str],
    opener: Callable[[Request, float], FakeResponse] | None = None,
    clock: Callable[[], float] | None = None,
    environ: dict[str, str] | None = None,
) -> tuple[int, str, str]:
    stdout, stderr = io.StringIO(), io.StringIO()
    unused = FakeOpener([])
    with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
        code = harness.main(
            argv,
            opener=opener or unused,
            clock=clock or FakeClock(),
            environ=environ if environ is not None else {"TEST_KEY": SECRET},
        )
    return code, stdout.getvalue(), stderr.getvalue()


@contextlib.contextmanager
def workspace() -> Iterator[Workspace]:
    with tempfile.TemporaryDirectory() as directory:
        yield Workspace(Path(directory))


class FixtureValidationTests(unittest.TestCase):
    def load(
        self,
        *records: dict[str, object],
        raw: str | None = None,
        boundaries: TemporalBoundaries | None = None,
    ) -> tuple[Case, ...]:
        with workspace() as ws:
            if raw is None:
                ws.write_cases(*records)
            else:
                ws.cases.write_text(raw, encoding="utf-8")
            return load_cases(
                ws.cases, boundaries or TemporalBoundaries(None, None)
            ).cases

    def test_valid_neutral_cases_become_immutable_typed_cases(self) -> None:
        case_set = load_cases(PUBLIC_CASES, TemporalBoundaries(None, None))
        self.assertEqual(
            {case.split for case in case_set.cases}, {"dev", "validation", "heldout"}
        )
        first = case_set.cases[0]
        self.assertEqual(first.authored_history[0].role, "user")
        with self.assertRaises(AttributeError):
            setattr(first, "case_id", "changed")
        self.assertEqual(case_set.checks["temporal_boundaries"], "not_supplied")
        self.assertEqual(case_set.checks["cases"], len(case_set.cases))

    def test_duplicate_case_ids_refused(self) -> None:
        second = case_record("c1", group_id="group-other", project_id="project-other")
        second["input"] = {
            "current_message": "different text",
            "authored_history": [],
            "history_status": "complete",
        }
        with self.assertRaisesRegex(FixtureError, "duplicate case_id"):
            self.load(case_record("c1"), second)

    def test_group_reuse_across_splits_refused(self) -> None:
        with self.assertRaisesRegex(FixtureError, "group_id .* crosses splits"):
            self.load(
                case_record("c1"),
                case_record("c2", group_id="group-c1", split="heldout"),
            )

    def test_project_reuse_across_splits_refused(self) -> None:
        with self.assertRaisesRegex(FixtureError, "project_id .* crosses splits"):
            self.load(
                case_record("c1"),
                case_record("c2", project_id="project-c1", split="validation"),
            )

    def test_same_split_group_and_project_reuse_allowed(self) -> None:
        cases = self.load(
            case_record("c1"),
            case_record("c2", group_id="group-c1", project_id="project-c1"),
        )
        self.assertEqual(len(cases), 2)

    def test_normalized_input_duplicate_across_splits_refused(self) -> None:
        twin = case_record("c2", split="heldout")
        twin["input"] = {
            "current_message": "  LOOKUP   alpha-7 for c1 ",
            "authored_history": [{"role": "user", "content": "Earlier  neutral turn"}],
            "history_status": "complete",
        }
        with self.assertRaisesRegex(FixtureError, "normalized input .* crosses splits"):
            self.load(case_record("c1"), twin)

    def test_future_evidence_refused(self) -> None:
        record = case_record(
            "c1",
            evidence=[{"doc_id": "doc-a", "available_at": "2026-09-01T12:00:01+00:00"}],
        )
        with self.assertRaisesRegex(FixtureError, "future evidence"):
            self.load(record)

    def test_past_evidence_accepted_and_reported(self) -> None:
        record = case_record(
            "c1", evidence=[{"doc_id": "doc-a", "available_at": "2026-08-31T00:00:00Z"}]
        )
        with workspace() as ws:
            ws.write_cases(record, case_record("c2"))
            checks = load_cases(ws.cases, TemporalBoundaries(None, None)).checks
        self.assertEqual(
            checks["future_evidence"],
            {"cases_with_evidence": 1, "cases_without_evidence": 1},
        )

    def test_bad_json_names_line(self) -> None:
        raw = json.dumps(case_record("c1")) + "\n{not json\n"
        with self.assertRaisesRegex(FixtureError, "line 2: invalid JSON"):
            self.load(raw=raw)

    def test_naive_timestamp_and_unknown_field_refused(self) -> None:
        with self.assertRaisesRegex(FixtureError, "timezone"):
            self.load(case_record("c1", created_at="2026-09-01T12:00:00"))
        with self.assertRaisesRegex(FixtureError, "unexpected field"):
            self.load(case_record("c1", surprise=True))

    def test_temporal_boundaries_are_caller_supplied_and_enforced_without_gap(
        self,
    ) -> None:
        boundary = TemporalBoundaries.parse(
            "2026-09-10T00:00:00+00:00", "2026-09-20T00:00:00+00:00"
        )
        records = [
            case_record("c1", created_at="2026-09-09T23:59:59+00:00"),
            case_record(
                "c2", split="validation", created_at="2026-09-10T00:00:00+00:00"
            ),
            case_record("c3", split="heldout", created_at="2026-09-20T00:00:00+00:00"),
        ]
        self.assertEqual(len(self.load(*records, boundaries=boundary)), 3)
        late_dev = case_record("c4", created_at="2026-09-10T00:00:00+00:00")
        with self.assertRaisesRegex(FixtureError, "c4 .* validation_start"):
            self.load(late_dev, boundaries=boundary)
        early_heldout = case_record(
            "c5", split="heldout", created_at="2026-09-19T00:00:00+00:00"
        )
        with self.assertRaisesRegex(FixtureError, "c5 .* heldout_start"):
            self.load(early_heldout, boundaries=boundary)
        with self.assertRaisesRegex(
            FixtureError, "validation_start must not follow heldout_start"
        ):
            TemporalBoundaries.parse(
                "2026-09-21T00:00:00+00:00", "2026-09-20T00:00:00+00:00"
            )


class ScoringTests(unittest.TestCase):
    def test_document_and_skill_scores_are_independent_and_gold_absent_is_unscored(
        self,
    ) -> None:
        documents = metrics.score_ranked(
            ("doc-a", "doc-x"), ("doc-a", "doc-b"), has_query=True
        )
        self.assertEqual(
            (
                documents.status,
                documents.recall,
                documents.precision,
                documents.ranked_count,
            ),
            ("scored", 0.5, 0.5, 2),
        )
        no_gold = metrics.score_ranked(("skill-a",), (), has_query=True)
        self.assertEqual(
            (no_gold.status, no_gold.recall, no_gold.precision), ("no_gold", None, None)
        )
        no_ranking = metrics.score_ranked(None, ("doc-a",), has_query=True)
        self.assertEqual(no_ranking.status, "no_ranking")
        no_query = metrics.score_ranked(("doc-a",), ("doc-a",), has_query=False)
        self.assertEqual((no_query.status, no_query.recall), ("no_query", None))

    def test_must_keep_is_exact_and_absent_terms_are_unscored(self) -> None:
        kept = metrics.must_keep("lookup alpha-7 now", ("alpha-7", "Beta_9"))
        self.assertEqual(
            (kept.total, kept.kept, kept.recall, kept.missing_indexes),
            (2, 1, 0.5, (1,)),
        )
        self.assertEqual(metrics.must_keep("ALPHA-7", ("alpha-7",)).kept, 0)
        self.assertIsNone(metrics.must_keep("anything", ()).recall)
        self.assertIsNone(metrics.must_keep(None, ("alpha-7",)).recall)


class ImportedArmTests(unittest.TestCase):
    def test_builder_receives_validated_case_inputs(self) -> None:
        calls: list[tuple[object, ...]] = []

        def builder(
            current: object, history: object, status: object, evidence: object = None
        ) -> list[dict[str, str]]:
            calls.append((current, history, status, evidence))
            return [{"role": "user", "content": "x"}]

        record = case_record("c1")
        record["input"] = {
            "current_message": "lookup alpha-7",
            "authored_history": [
                {"role": "user", "content": "one"},
                {"role": "assistant", "content": "two"},
            ],
            "history_status": "after_compaction",
            "planning_evidence": {"notes": ["n1"]},
        }
        with workspace() as ws:
            ws.write_cases(record)
            case = load_cases(ws.cases, TemporalBoundaries(None, None)).cases[0]
        messages = rewriters.build_messages(builder, case)
        self.assertEqual(messages, (Message("user", "x"),))
        self.assertEqual(
            calls,
            [
                (
                    "lookup alpha-7",
                    [
                        {"role": "user", "content": "one"},
                        {"role": "assistant", "content": "two"},
                    ],
                    "after_compaction",
                    {"notes": ["n1"]},
                )
            ],
        )

    def test_invalid_builder_result_and_parser_failures_are_typed(self) -> None:
        with workspace() as ws:
            ws.write_cases(case_record("c1"))
            case = load_cases(ws.cases, TemporalBoundaries(None, None)).cases[0]
        with self.assertRaisesRegex(rewriters.RewriteError, "InvalidBuilderResult"):
            rewriters.build_messages(lambda *_args: [{"role": "user"}], case)
        with self.assertRaisesRegex(rewriters.RewriteError, "ValueError"):
            rewriters.parse_query(
                lambda _text: (_ for _ in ()).throw(ValueError("x")), "text"
            )
        with self.assertRaisesRegex(rewriters.RewriteError, "InvalidParserResult"):
            rewriters.parse_query(lambda _text: "   ", "text")


class StreamingTests(unittest.TestCase):
    def parse(self, chunks: list[bytes]) -> routes.Completion:
        clock = FakeClock()
        return routes.parse_sse(FakeResponse(chunks, clock), clock, started=0.0)

    def test_fragmented_frames_multiline_data_and_timing(self) -> None:
        chunks = [
            b'data: {"choices":[{"delta":{"role":"assistant"}}]}\n\n',
            b': keep-alive comment\r\ndata: {"choices":[{"delta":{"reasoning_content":"th',
            b'ink"}}]}\r\n\r\ndata: {"choices":\ndata: [{"delta":{"content":"hel"}}]}\n',
            b'\ndata: {"choices":[{"delta":{"content":"lo","reasoning":""}}],"model":"served-model","provider":"upstream-x"}\n\n',
            b'data: {"choices":[],"usage":' + json.dumps(USAGE).encode() + b"}\n\n",
            b"data: [DONE]\n\n",
        ]
        completion = self.parse(chunks)
        self.assertEqual((completion.content, completion.reasoning), ("hello", "think"))
        self.assertEqual(completion.timing.first_event_s, 1.0)
        self.assertEqual(completion.timing.first_reasoning_s, 3.0)
        self.assertEqual(completion.timing.first_content_s, 4.0)
        self.assertEqual(completion.timing.response_s, 6.0)
        self.assertEqual(completion.usage, routes.Usage(100, 40, 30, 20, None))
        self.assertEqual(
            (completion.evidence.response_model, completion.evidence.response_provider),
            ("served-model", "upstream-x"),
        )

    def test_usage_only_stream_is_parsed_and_last_usage_wins(self) -> None:
        completion = self.parse(
            sse(
                {"choices": [], "usage": {"prompt_tokens": 1, "completion_tokens": 1}},
                {"choices": [], "usage": {"prompt_tokens": 5, "completion_tokens": 0}},
            )
        )
        self.assertEqual(completion.content, "")
        self.assertIsNone(completion.timing.first_content_s)
        self.assertEqual(completion.usage, routes.Usage(5, None, 0, None, None))

    def test_malformed_error_and_eof_streams_fail_with_kinds(self) -> None:
        cases = {
            "malformed_stream": [b"data: {broken\n\n", b"data: [DONE]\n\n"],
            "provider_error": sse({"error": {"message": "echo " + SECRET}}),
            "stream_incomplete": sse(
                {"choices": [{"delta": {"content": "partial"}}]}, done=False
            ),
            "stream_incomplete_frame": [
                b'data: {"choices":[{"delta":{"content":"x"}}]}\n\n',
                b'data: {"choi',
            ],
        }
        for kind, chunks in cases.items():
            with (
                self.subTest(kind=kind),
                self.assertRaises(routes.RouteError) as raised,
            ):
                self.parse(chunks)
            self.assertEqual(raised.exception.kind, kind.removesuffix("_frame"))
            self.assertNotIn(SECRET, str(raised.exception))

    def test_nonstream_parsing_ttft_null_and_malformed(self) -> None:
        clock = FakeClock()
        completion = routes.parse_nonstream(
            FakeResponse(
                nonstream("text", USAGE, model="m-served", system_fingerprint="fp-1"),
                clock,
            ),
            clock,
            started=0.0,
        )
        self.assertEqual(completion.content, "text")
        self.assertIsNone(completion.timing.first_event_s)
        self.assertIsNone(completion.timing.first_content_s)
        self.assertEqual(completion.timing.response_s, 1.0)
        self.assertEqual(
            (
                completion.evidence.response_model,
                completion.evidence.system_fingerprint,
                completion.evidence.finish_reason,
            ),
            ("m-served", "fp-1", "stop"),
        )
        for body in (
            b"not json",
            b'{"choices": []}',
            b'{"choices": [{"message": {"content": 5}}]}',
        ):
            with (
                self.subTest(body=body),
                self.assertRaises(routes.RouteError) as raised,
            ):
                routes.parse_nonstream(FakeResponse([body], clock), clock, started=0.0)
            self.assertEqual(raised.exception.kind, "malformed_response")


class UsageTests(unittest.TestCase):
    def test_cache_and_reasoning_normalization_without_double_count(self) -> None:
        usage = routes.normalize_usage(USAGE)
        self.assertEqual(
            usage,
            routes.Usage(
                prompt_total=100,
                prompt_cached=40,
                completion_total=30,
                completion_reasoning=20,
                provider_cost_usd=None,
            ),
        )
        pricing = routes.Pricing(1.0, 0.5, 2.0)
        status, cost = routes.usage_cost(pricing, usage)
        self.assertEqual(status, "estimated_from_usage")
        self.assertAlmostEqual(
            cost or 0.0, (60 * 1.0 + 40 * 0.5 + 30 * 2.0) / 1_000_000
        )

    def test_alternate_cache_field_measured_cost_and_unknowns(self) -> None:
        usage = routes.normalize_usage(
            {
                "prompt_tokens": 10,
                "prompt_cache_hit_tokens": 4,
                "completion_tokens": 2,
                "cost": 0.25,
            }
        )
        self.assertEqual(usage, routes.Usage(10, 4, 2, None, 0.25))
        self.assertEqual(
            routes.usage_cost(routes.Pricing(1.0, 1.0, 1.0), usage),
            ("measured_provider", 0.25),
        )
        cached_unknown = routes.normalize_usage(
            {"prompt_tokens": 10, "completion_tokens": 0}
        )
        self.assertEqual(cached_unknown, routes.Usage(10, None, 0, None, None))
        self.assertAlmostEqual(
            routes.usage_cost(routes.Pricing(1.0, 3.0, 1.0), cached_unknown)[1] or 0.0,
            30 / 1_000_000,
        )
        self.assertEqual(
            routes.usage_cost(
                routes.Pricing(1.0, 1.0, 1.0), routes.Usage(None, None, 3, None, None)
            ),
            ("unknown_conservative_charge", None),
        )
        self.assertIsNone(routes.normalize_usage(None))

    def test_inconsistent_usage_refused(self) -> None:
        for raw in (
            {"prompt_tokens": 5, "prompt_tokens_details": {"cached_tokens": 6}},
            {
                "completion_tokens": 1,
                "completion_tokens_details": {"reasoning_tokens": 2},
            },
            {"prompt_tokens": True},
        ):
            with self.subTest(raw=raw), self.assertRaises(routes.RouteError) as raised:
                routes.normalize_usage(raw)
            self.assertEqual(raised.exception.kind, "invalid_usage")


class RouteConfigTests(unittest.TestCase):
    def test_extra_body_cannot_override_route_identity_or_stream(self) -> None:
        for key in ("model", "models", "route", "messages", "stream", "stream_options"):
            with (
                self.subTest(key=key),
                self.assertRaisesRegex(routes.RouteConfigError, "extra_body"),
            ):
                routes.parse_routes([http_route(extra_body={key: "other"})])

    def test_url_userinfo_and_bad_values_refused(self) -> None:
        with self.assertRaisesRegex(routes.RouteConfigError, "userinfo"):
            routes.parse_routes(
                [http_route(base_url="https://user:pw@provider.invalid/v1")]
            )
        with self.assertRaisesRegex(routes.RouteConfigError, "retries"):
            routes.parse_routes([http_route(retries=-1)])
        with self.assertRaisesRegex(routes.RouteConfigError, "duplicate route"):
            routes.parse_routes([http_route(), http_route()])

    def test_attempt_ceiling_uses_declared_provider_bounds_not_a_prompt_estimate(
        self,
    ) -> None:
        route = routes.parse_routes(
            [
                http_route(
                    retries=2,
                    pricing={
                        "input_per_million": 1.0,
                        "cached_input_per_million": 4.0,
                        "output_per_million": 2.0,
                    },
                )
            ]
        )["route-a"]
        self.assertAlmostEqual(
            routes.attempt_ceiling_usd(route),
            (100000 * 4.0 + 1000 * 2.0) / 1_000_000,
        )

    def test_bounds_provenance_must_be_declared(self) -> None:
        route = http_route()
        del route["bounds_provenance"]
        with self.assertRaisesRegex(routes.RouteConfigError, "bounds_provenance"):
            routes.parse_routes([route])
        with self.assertRaisesRegex(routes.RouteConfigError, "bounds_provenance"):
            routes.parse_routes([http_route(bounds_provenance=" ")])


class RunTests(unittest.TestCase):
    def run_http(
        self,
        ws: Workspace,
        opener: FakeOpener,
        *flags: str,
        environ: dict[str, str] | None = None,
    ) -> tuple[int, str, str]:
        return run_main(
            [
                "run",
                "--cases",
                str(ws.cases),
                "--config",
                str(ws.config),
                "--output",
                str(ws.rows),
                *flags,
            ],
            opener=opener,
            clock=opener.clock,
            environ=environ,
        )

    def test_preflight_refusals_make_zero_http_calls(self) -> None:
        scenarios: dict[
            str, tuple[dict[str, object], tuple[str, ...], dict[str, str]]
        ] = {
            "paid_network_disabled": (http_route(), (), {"TEST_KEY": SECRET}),
            "pricing_unknown": (
                http_route(pricing=None),
                ("--enable-paid-network",),
                {"TEST_KEY": SECRET},
            ),
            "output_bound_unknown": (
                http_route(output_token_bound=None),
                ("--enable-paid-network",),
                {"TEST_KEY": SECRET},
            ),
            "input_bound_unknown": (
                http_route(input_token_bound=None),
                ("--enable-paid-network",),
                {"TEST_KEY": SECRET},
            ),
            "bounds_provenance_unknown": (
                http_route(bounds_provenance=None),
                ("--enable-paid-network",),
                {"TEST_KEY": SECRET},
            ),
            "reservation_not_positive": (
                http_route(reservation_usd=0),
                ("--enable-paid-network",),
                {"TEST_KEY": SECRET},
            ),
            "reservation_insufficient": (
                http_route(reservation_usd=0.000001),
                ("--enable-paid-network",),
                {"TEST_KEY": SECRET},
            ),
            "credential_missing": (http_route(), ("--enable-paid-network",), {}),
        }
        for reason, (route, flags, environ) in scenarios.items():
            with self.subTest(reason=reason), workspace() as ws:
                ws.write_cases(case_record("c1"), case_record("c2"))
                ws.write_config(
                    [
                        {"name": "original", "kind": "original"},
                        ws.rewrite_arm("http", {"kind": "http", "route": "route-a"}),
                    ],
                    [route],
                )
                opener = FakeOpener([nonstream('{"query": "q"}', USAGE)] * 2)
                code, out, _err = self.run_http(ws, opener, *flags, environ=environ)
                self.assertEqual(code, 2)
                self.assertEqual(opener.requests, [])
                self.assertFalse(ws.rows.exists())
                refusal = json.loads(out)
                self.assertEqual(refusal["status"], "refused")
                self.assertIn(reason, [item["reason"] for item in refusal["refusals"]])

    def test_native_unavailable_is_explicit_and_blocks_all_http(self) -> None:
        with workspace() as ws:
            ws.write_cases(case_record("c1"))
            ws.write_config(
                [
                    ws.rewrite_arm("http", {"kind": "http", "route": "route-a"}),
                    ws.rewrite_arm("native", {"kind": "native"}),
                ],
                [http_route()],
            )
            opener = FakeOpener([nonstream('{"query": "q"}', USAGE)])
            code, out, _err = self.run_http(ws, opener, "--enable-paid-network")
        self.assertEqual(code, 2)
        self.assertEqual(opener.requests, [])
        self.assertEqual(
            json.loads(out)["refusals"],
            [{"arm": "native", "reason": "native_unavailable", "route": "native"}],
        )

    def test_supplied_native_adapter_is_refused_and_never_called(self) -> None:
        with workspace() as ws:
            marker = ws.dir / "native-called"
            (ws.dir / f"{ws.module}_native.py").write_text(
                "from pathlib import Path\n"
                "from rewriters import NativeResult\n"
                "def adapter(messages, case):\n"
                f"    Path({str(marker)!r}).write_text('called')\n"
                "    return NativeResult('{\"query\": \"alpha-7\"}', None, None, 'caller route')\n",
                encoding="utf-8",
            )
            ws.write_cases(case_record("c1"))
            ws.write_config(
                [
                    ws.rewrite_arm("http", {"kind": "http", "route": "route-a"}),
                    ws.rewrite_arm(
                        "native",
                        {"kind": "native", "adapter": f"{ws.module}_native:adapter"},
                    ),
                ],
                [http_route()],
            )
            for flags in ((), ("--enable-paid-network",)):
                with self.subTest(flags=flags):
                    opener = FakeOpener([nonstream('{"query": "q"}', USAGE)])
                    code, out, _err = self.run_http(ws, opener, *flags)
                    self.assertEqual(code, 2)
                    self.assertEqual(opener.requests, [])
                    self.assertFalse(marker.exists())
                    self.assertFalse(ws.rows.exists())
                    self.assertIn(
                        {
                            "arm": "native",
                            "reason": "native_execution_unaccounted",
                            "route": "native",
                        },
                        json.loads(out)["refusals"],
                    )

    def test_native_success_uses_pinned_route_accounting_and_provenance(self) -> None:
        with workspace() as ws:
            (ws.dir / f"{ws.module}_native.py").write_text(
                "from rewriters import NativeResult\n"
                "from routes import Usage\n"
                "def adapter(messages, case, route):\n"
                "    assert route.name == 'route-a'\n"
                "    return NativeResult('{\"query\": \"native-q\"}', Usage(100, 20, 10, 3, 0.001), None, 'native-provider-path')\n",
                encoding="utf-8",
            )
            ws.write_cases(case_record("c1"))
            ws.write_config(
                [
                    ws.rewrite_arm(
                        "native",
                        {
                            "kind": "native",
                            "route": "route-a",
                            "adapter": f"{ws.module}_native:adapter",
                        },
                    )
                ],
                [http_route()],
            )
            code, out, _err = self.run_http(ws, FakeOpener([]), "--enable-paid-network")
            self.assertEqual(code, 0, out)
            row = ws.rows_data()[0]
            self.assertEqual(row["query_status"], "valid")
            self.assertEqual(row["route"], "route-a")
            self.assertEqual(row["provider"], "provider-a")
            self.assertEqual(
                row["provider_evidence"]["response_provider"], "native-provider-path"
            )
            self.assertEqual(json.loads(out)["status"], "completed")

    def test_native_unknown_result_usage_stops_and_does_not_retry(self) -> None:
        with workspace() as ws:
            marker = ws.dir / "native-calls"
            (ws.dir / f"{ws.module}_native.py").write_text(
                "from pathlib import Path\n"
                "from rewriters import NativeResult\n"
                f"def adapter(messages, case, route):\n    p=Path({str(marker)!r}); p.write_text((p.read_text() if p.exists() else '')+'x')\n    raise RuntimeError('callback failed')\n",
                encoding="utf-8",
            )
            ws.write_cases(case_record("c1"))
            ws.write_config(
                [
                    ws.rewrite_arm(
                        "native",
                        {
                            "kind": "native",
                            "route": "route-a",
                            "adapter": f"{ws.module}_native:adapter",
                        },
                    )
                ],
                [http_route(retries=2)],
            )
            code, out, _err = self.run_http(ws, FakeOpener([]), "--enable-paid-network")
            self.assertEqual(code, 1, out)
            self.assertEqual(marker.read_text(), "x")
            row = ws.rows_data()[0]
            self.assertEqual(row["query_status"], "transport_failure")
            self.assertEqual(row["cost"]["status"], "unknown_conservative_charge")
            self.assertEqual(json.loads(out)["status"], "stopped")

    def test_native_stop_blocks_later_cases_on_shared_route(self) -> None:
        with workspace() as ws:
            marker = ws.dir / "native-calls"
            (ws.dir / f"{ws.module}_native.py").write_text(
                "from pathlib import Path\n"
                "from rewriters import NativeResult\n"
                f"def adapter(messages, case, route):\n    p=Path({str(marker)!r}); p.write_text((p.read_text() if p.exists() else '')+'x')\n    raise RuntimeError('callback failed')\n",
                encoding="utf-8",
            )
            ws.write_cases(case_record("c1"), case_record("c2"))
            ws.write_config(
                [
                    ws.rewrite_arm(
                        "native",
                        {
                            "kind": "native",
                            "route": "route-a",
                            "adapter": f"{ws.module}_native:adapter",
                        },
                    ),
                    ws.rewrite_arm("http", {"kind": "http", "route": "route-a"}),
                ],
                [http_route()],
            )
            code, out, _err = self.run_http(
                ws,
                FakeOpener([nonstream('{"query": "q"}', USAGE)] * 2),
                "--enable-paid-network",
            )
            self.assertEqual(code, 1, out)
            self.assertEqual(marker.read_text(), "x")
            self.assertEqual(json.loads(out)["status"], "stopped")

    def test_native_invalid_usage_stops_with_conservative_charge(self) -> None:
        with workspace() as ws:
            (ws.dir / f"{ws.module}_native.py").write_text(
                "from rewriters import NativeResult\n"
                "from routes import Usage\n"
                "def adapter(messages, case, route):\n"
                "    return NativeResult('{\"query\": \"q\"}', Usage(-1, 0, 1, 0, 0.0), None, 'native')\n",
                encoding="utf-8",
            )
            ws.write_cases(case_record("c1"))
            ws.write_config(
                [
                    ws.rewrite_arm(
                        "native",
                        {
                            "kind": "native",
                            "route": "route-a",
                            "adapter": f"{ws.module}_native:adapter",
                        },
                    )
                ],
                [http_route()],
            )
            code, out, _err = self.run_http(ws, FakeOpener([]), "--enable-paid-network")
            self.assertEqual(code, 1, out)
            row = ws.rows_data()[0]
            self.assertEqual(row["query_status"], "transport_failure")
            self.assertEqual(row["cost"]["status"], "unknown_conservative_charge")

    def test_native_invalid_timing_is_recorded_as_failure(self) -> None:
        with workspace() as ws:
            (ws.dir / f"{ws.module}_native.py").write_text(
                "from rewriters import NativeResult\n"
                "from routes import Usage\n"
                "def adapter(messages, case, route):\n"
                "    return NativeResult('{\"query\": \"q\"}', Usage(1, 0, 1, 0, 0.0), {}, 'native')\n",
                encoding="utf-8",
            )
            ws.write_cases(case_record("c1"))
            ws.write_config(
                [
                    ws.rewrite_arm(
                        "native",
                        {
                            "kind": "native",
                            "route": "route-a",
                            "adapter": f"{ws.module}_native:adapter",
                        },
                    )
                ],
                [http_route()],
            )
            code, out, _err = self.run_http(ws, FakeOpener([]), "--enable-paid-network")
            self.assertEqual(code, 1, out)
            row = ws.rows_data()[0]
            self.assertEqual(row["query_status"], "transport_failure")
            self.assertEqual(row["cost"]["status"], "unknown_conservative_charge")

    def test_http_run_accounts_actual_usage_and_sends_pinned_request(self) -> None:
        with workspace() as ws:
            ws.write_cases(case_record("c1"))
            ws.write_config(
                [ws.rewrite_arm("http", {"kind": "http", "route": "route-a"})],
                [http_route(extra_body={"temperature": 0})],
            )
            opener = FakeOpener(
                [
                    nonstream(
                        '{"query": "alpha-7 records"}',
                        USAGE,
                        model="model-a-2026",
                        provider="upstream-x",
                    )
                ]
            )
            code, out, err = self.run_http(ws, opener, "--enable-paid-network")
            self.assertEqual(code, 0, err)
            row = ws.rows_data()[0]
        url, headers, body, timeout = opener.requests[0]
        self.assertEqual(
            (url, timeout), ("https://provider.invalid/v1/chat/completions", 5.0)
        )
        self.assertEqual(headers["Authorization"], f"Bearer {SECRET}")
        self.assertEqual(
            (body["model"], body["stream"], body["temperature"]), ("model-a", False, 0)
        )
        self.assertNotIn("max_tokens", body)
        self.assertEqual(
            (
                row["query_status"],
                row["attempts"],
                row["route"],
                row["provider"],
                row["model"],
            ),
            ("valid", 1, "route-a", "provider-a", "model-a"),
        )
        self.assertEqual(
            row["usage"],
            {
                "prompt_total": 100,
                "prompt_cached": 40,
                "completion_total": 30,
                "completion_reasoning": 20,
                "provider_cost_usd": None,
            },
        )
        self.assertEqual(row["cost"]["status"], "estimated_from_usage")
        self.assertAlmostEqual(row["cost"]["usd"], 140 / 1_000_000)
        self.assertEqual(row["provider_evidence"]["response_provider"], "upstream-x")
        self.assertEqual(
            (row["retrieval"]["status"], row["retrieval"]["recall"]), ("scored", 0.5)
        )
        spend = json.loads(out)["spend"]["route-a"]
        self.assertAlmostEqual(spend["charged_usd"], 140 / 1_000_000)
        self.assertGreater(spend["reserved_usd"], spend["charged_usd"])

    def test_streaming_run_measures_timing_to_valid_query(self) -> None:
        with workspace() as ws:
            ws.write_cases(case_record("c1"))
            ws.write_config(
                [ws.rewrite_arm("http", {"kind": "http", "route": "route-a"})],
                [http_route(streaming=True)],
            )
            events = sse(
                {"choices": [{"delta": {"reasoning_content": "r"}}]},
                {"choices": [{"delta": {"content": '{"query": "alpha-7"}'}}]},
                {"choices": [], "usage": USAGE},
            )
            opener = FakeOpener([events])
            code, _out, err = self.run_http(ws, opener, "--enable-paid-network")
            self.assertEqual(code, 0, err)
            row = ws.rows_data()[0]
        self.assertEqual(
            opener.requests[0][2]["stream_options"], {"include_usage": True}
        )
        self.assertEqual(
            row["timing"],
            {
                "first_event_s": 1.0,
                "first_reasoning_s": 1.0,
                "first_content_s": 2.0,
                "response_s": 4.0,
                "valid_query_s": 4.0,
            },
        )

    def test_explicit_retries_are_reserved_and_accounted(self) -> None:
        with workspace() as ws:
            ws.write_cases(case_record("c1"))
            ws.write_config(
                [ws.rewrite_arm("http", {"kind": "http", "route": "route-a"})],
                [http_route(retries=1)],
            )
            opener = FakeOpener(
                [nonstream("not json", USAGE), nonstream('{"query": "alpha-7"}', USAGE)]
            )
            code, out, err = self.run_http(ws, opener, "--enable-paid-network")
            self.assertEqual(code, 0, err)
            row = ws.rows_data()[0]
        self.assertEqual(
            (row["attempts"], row["query_status"], len(opener.requests)),
            (2, "valid", 2),
        )
        self.assertEqual(row["usage"]["prompt_total"], 200)
        self.assertAlmostEqual(row["cost"]["usd"], 280 / 1_000_000)
        spend = json.loads(out)["spend"]["route-a"]
        self.assertAlmostEqual(
            spend["reserved_usd"], 2 * (100000 * 1.0 + 1000 * 2.0) / 1_000_000
        )

    def test_failure_retains_conservative_charge_and_stops_route(self) -> None:
        error = HTTPError(
            "https://provider.invalid",
            500,
            "server",
            email.message.Message(),
            io.BytesIO(SECRET.encode()),
        )
        with workspace() as ws:
            ws.write_cases(case_record("c1"), case_record("c2"))
            ws.write_config(
                [
                    ws.rewrite_arm(
                        "http",
                        {"kind": "http", "route": "route-a"},
                        fallback_original=True,
                    )
                ],
                [http_route(retries=1)],
            )
            opener = FakeOpener([error, nonstream('{"query": "q"}', USAGE)])
            code, out, err = self.run_http(ws, opener, "--enable-paid-network")
            rows = ws.rows_data()
            rows_text = ws.rows.read_text()
        self.assertEqual(code, 1, err)
        self.assertEqual(len(opener.requests), 1)
        first, second = rows
        self.assertEqual(
            (first["query_status"], first["query_error"], first["fallback"]),
            ("fallback_original", "transport:http_500", True),
        )
        self.assertEqual(first["cost"]["status"], "unknown_conservative_charge")
        self.assertGreater(first["cost"]["usd"], 0)
        self.assertEqual(
            (second["query_status"], second["query_error"], second["attempts"]),
            ("not_attempted", "accounting_unknown_stop", 0),
        )
        summary = json.loads(out)
        self.assertTrue(summary["spend"]["route-a"]["stopped"])
        self.assertAlmostEqual(
            summary["spend"]["route-a"]["charged_usd"], first["cost"]["usd"]
        )
        self.assertNotIn(SECRET, out + err + rows_text)

    def test_success_without_usage_is_charged_conservatively_and_stops(self) -> None:
        with workspace() as ws:
            ws.write_cases(case_record("c1"), case_record("c2"))
            ws.write_config(
                [ws.rewrite_arm("http", {"kind": "http", "route": "route-a"})],
                [http_route()],
            )
            opener = FakeOpener(
                [nonstream('{"query": "alpha-7"}'), nonstream('{"query": "q"}', USAGE)]
            )
            code, _out, _err = self.run_http(ws, opener, "--enable-paid-network")
            rows = ws.rows_data()
        self.assertEqual(code, 1)
        self.assertEqual(len(opener.requests), 1)
        self.assertEqual(
            (rows[0]["query_status"], rows[0]["cost"]["status"]),
            ("valid", "unknown_conservative_charge"),
        )
        self.assertEqual(rows[1]["query_status"], "not_attempted")

    def test_parse_failure_without_fallback_is_failure_and_fallback_is_labeled(
        self,
    ) -> None:
        with workspace() as ws:
            ws.write_cases(case_record("c1"))
            responses = {"c1": "not json"}
            ws.write_config(
                [
                    ws.rewrite_arm(
                        "strict", {"kind": "fixture", "responses": responses}
                    ),
                    ws.rewrite_arm(
                        "fallback",
                        {"kind": "fixture", "responses": responses},
                        fallback_original=True,
                    ),
                ]
            )
            code, _out, err = run_main(
                [
                    "run",
                    "--cases",
                    str(ws.cases),
                    "--config",
                    str(ws.config),
                    "--output",
                    str(ws.rows),
                ]
            )
            self.assertEqual(code, 0, err)
            strict, fallback = ws.rows_data()
        self.assertEqual(
            (
                strict["query_status"],
                strict["query_error"],
                strict["query_length"],
                strict["retrieval"]["status"],
            ),
            ("parse_failure", "JSONDecodeError", None, "no_query"),
        )
        self.assertEqual(
            (fallback["query_status"], fallback["query_error"], fallback["fallback"]),
            ("fallback_original", "JSONDecodeError", True),
        )
        self.assertEqual(fallback["query_length"], len("lookup alpha-7 for c1"))
        self.assertEqual(
            (strict["transport"], strict["cost"]),
            ("fixture", {"status": "offline_no_charge", "usd": None}),
        )

    def test_retrieval_and_skill_callables_score_separately(self) -> None:
        with workspace() as ws:
            ws.write_cases(case_record("c1"))
            ws.write_config(
                [{"name": "original", "kind": "original"}],
                retrieval={
                    "documents": f"{ws.module}:documents",
                    "skills": f"{ws.module}:skills",
                },
            )
            code, _out, err = run_main(
                [
                    "run",
                    "--cases",
                    str(ws.cases),
                    "--config",
                    str(ws.config),
                    "--output",
                    str(ws.rows),
                ]
            )
            self.assertEqual(code, 0, err)
            row = ws.rows_data()[0]
        self.assertEqual(
            (row["retrieval"]["recall"], row["retrieval"]["precision"]), (1.0, 1.0)
        )
        self.assertEqual(
            (row["skills"]["recall"], row["skills"]["precision"]), (1.0, 1.0)
        )
        self.assertEqual(
            (row["transport"], row["cost"]["status"], row["usage"]),
            ("none", "offline_no_charge", None),
        )

    def test_payloads_retained_only_by_explicit_flag_and_never_credentials(
        self,
    ) -> None:
        with workspace() as ws:
            ws.write_cases(case_record("c1"))
            ws.write_config(
                [ws.rewrite_arm("http", {"kind": "http", "route": "route-a"})],
                [http_route()],
            )
            environ = {"TEST_KEY": SECRET, "HARNESS_RETAIN_PAYLOADS": "1"}
            code, out, err = self.run_http(
                ws,
                FakeOpener(
                    [nonstream(json.dumps({"query": f"alpha-7 {SECRET}"}), USAGE)]
                ),
                "--enable-paid-network",
                environ=environ,
            )
            self.assertEqual(code, 0, err)
            default_row = ws.rows_data()[0]
            default_text = ws.rows.read_text()
            code, out2, err2 = self.run_http(
                ws,
                FakeOpener(
                    [nonstream(json.dumps({"query": f"alpha-7 {SECRET}"}), USAGE)]
                ),
                "--enable-paid-network",
                "--retain-payloads",
                environ=environ,
            )
            self.assertEqual(code, 0, err2)
            retained_row = ws.rows_data()[0]
            retained_text = ws.rows.read_text()
        self.assertNotIn("payload", default_row)
        self.assertNotIn("lookup alpha-7", default_text)
        payload = retained_row["payload"]
        self.assertEqual(
            set(payload),
            {"messages", "response_content", "response_reasoning", "query"},
        )
        self.assertEqual(payload["query"], "alpha-7 [REDACTED]")
        for text in (default_text, retained_text, out, err, out2, err2):
            self.assertNotIn(SECRET, text)
            self.assertNotIn("Authorization", text)

    def test_config_errors_fail_loud(self) -> None:
        with workspace() as ws:
            ws.write_cases(case_record("c1"))
            ws.write_config(
                [ws.rewrite_arm("fixture", {"kind": "fixture", "responses": {}})]
            )
            code, _out, err = run_main(
                [
                    "run",
                    "--cases",
                    str(ws.cases),
                    "--config",
                    str(ws.config),
                    "--output",
                    str(ws.rows),
                ]
            )
            self.assertEqual(code, 2)
            self.assertIn("fixture response missing for case c1", err)
            ws.write_config(
                [ws.rewrite_arm("http", {"kind": "http", "route": "absent"})]
            )
            code, _out, err = run_main(
                [
                    "run",
                    "--cases",
                    str(ws.cases),
                    "--config",
                    str(ws.config),
                    "--output",
                    str(ws.rows),
                ]
            )
            self.assertEqual(code, 2)
            self.assertIn("unknown route absent", err)
            code, _out, err = run_main(
                [
                    "run",
                    "--cases",
                    str(ws.cases),
                    "--config",
                    str(ws.config),
                    "--output",
                    str(HARNESS_DIR / "rows.jsonl"),
                ]
            )
            self.assertEqual(code, 2)
            self.assertIn("outside the harness source", err)
        self.assertFalse((HARNESS_DIR / "rows.jsonl").exists())


class ReportTests(unittest.TestCase):
    def test_grouped_metrics_keep_failure_denominators_and_reconcile(self) -> None:
        with workspace() as ws:
            ws.write_cases(case_record("c1"), case_record("c2", split="heldout"))
            ws.write_config(
                [
                    {"name": "original", "kind": "original"},
                    ws.rewrite_arm(
                        "rewrite",
                        {
                            "kind": "fixture",
                            "responses": {
                                "c1": '{"query": "alpha-7 docs"}',
                                "c2": "bad",
                            },
                        },
                    ),
                ]
            )
            self.assertEqual(
                run_main(
                    [
                        "run",
                        "--cases",
                        str(ws.cases),
                        "--config",
                        str(ws.config),
                        "--output",
                        str(ws.rows),
                    ]
                )[0],
                0,
            )
            code, _out, err = run_main(
                ["report", "--rows", str(ws.rows), "--output", str(ws.report)]
            )
            self.assertEqual(code, 0, err)
            report = json.loads(ws.report.read_text())
        self.assertEqual(report["schema"], "query-expansion-report-v1")
        self.assertEqual(report["rows"], 4)
        self.assertEqual(sum(group["rows"] for group in report["groups"]), 4)
        by_key = {(g["arm"], g["split"]): g for g in report["groups"]}
        failed = by_key[("rewrite", "heldout")]
        self.assertEqual(
            (failed["rows"], failed["valid_queries"], failed["valid_rate"]), (1, 0, 0.0)
        )
        self.assertEqual(failed["status_counts"], {"parse_failure": 1})
        self.assertEqual(
            failed["retrieval"],
            {
                "scored": 0,
                "unscored": {"no_query": 1},
                "mean_recall": None,
                "mean_precision": None,
            },
        )
        passed = by_key[("rewrite", "dev")]
        self.assertEqual(
            (passed["retrieval"]["scored"], passed["retrieval"]["mean_recall"]),
            (1, 0.5),
        )
        self.assertEqual(passed["must_keep"], {"scored": 1, "mean_recall": 1.0})
        self.assertEqual(
            report["overall"]["status_counts"], {"parse_failure": 1, "valid": 3}
        )

    def test_report_refuses_malformed_rows(self) -> None:
        with workspace() as ws:
            ws.rows.parent.mkdir()
            ws.rows.write_text('{"schema": "other"}\n', encoding="utf-8")
            code, _out, err = run_main(
                ["report", "--rows", str(ws.rows), "--output", str(ws.report)]
            )
        self.assertEqual(code, 2)
        self.assertIn("row 1", err)


class CliSubprocessTests(unittest.TestCase):
    def test_public_fixture_validate_run_report_in_clean_environment(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "home").mkdir()
            (root / "hermes").mkdir()
            env = {
                "PATH": "/usr/bin:/bin",
                "HOME": str(root / "home"),
                "HERMES_HOME": str(root / "hermes"),
                "TMPDIR": str(root),
                "PYTHONDONTWRITEBYTECODE": "1",
                "LANG": "C.UTF-8",
                "TZ": "UTC",
            }

            def cli(*args: str) -> subprocess.CompletedProcess[str]:
                return subprocess.run(
                    [sys.executable, "-B", str(HARNESS_DIR / "harness.py"), *args],
                    cwd=root,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=60,
                    check=False,
                )

            validated = cli(
                "validate",
                "--cases",
                str(PUBLIC_CASES),
                "--validation-start",
                "2026-09-02T00:00:00+00:00",
                "--heldout-start",
                "2026-09-03T00:00:00+00:00",
            )
            self.assertEqual(validated.returncode, 0, validated.stderr)
            summary = json.loads(validated.stdout)
            self.assertEqual(
                summary["splits"], {"dev": 1, "heldout": 1, "validation": 1}
            )
            self.assertEqual(
                summary["checks"]["temporal_boundaries"],
                {
                    "validation_start": "2026-09-02T00:00:00+00:00",
                    "heldout_start": "2026-09-03T00:00:00+00:00",
                },
            )

            rows_path, report_path = (
                root / "out" / "rows.jsonl",
                root / "out" / "report.json",
            )
            ran = cli(
                "run",
                "--cases",
                str(PUBLIC_CASES),
                "--config",
                str(PUBLIC_CONFIG),
                "--output",
                str(rows_path),
            )
            self.assertEqual(ran.returncode, 0, ran.stderr)
            rows = [json.loads(line) for line in rows_path.read_text().splitlines()]
            config = json.loads(PUBLIC_CONFIG.read_text())
            self.assertEqual(len(rows), 3 * len(config["arms"]))
            self.assertEqual({row["transport"] for row in rows}, {"none", "fixture"})
            self.assertNotIn("http", {row["transport"] for row in rows})

            reported = cli(
                "report", "--rows", str(rows_path), "--output", str(report_path)
            )
            self.assertEqual(reported.returncode, 0, reported.stderr)
            report = json.loads(report_path.read_text())
            self.assertEqual(report["rows"], len(rows))
            self.assertEqual(
                sum(group["rows"] for group in report["groups"]), len(rows)
            )
            self.assertEqual(list((root / "home").iterdir()), [])
            self.assertEqual(list((root / "hermes").iterdir()), [])


if __name__ == "__main__":
    unittest.main()
