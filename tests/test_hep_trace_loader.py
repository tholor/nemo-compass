# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""HEP fixtures follow the platform's run export: a Haystack trace around an Agent run."""

import copy
import json
import time
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from nooa.unifiedllm import FakeLLMClient

import compass.cli.main as cli
from compass.cli.main import _check_environment, _configured_trace_loader, get_config
from trace_ingest.loaders.helper.merge import assemble
from trace_ingest.loaders.hep import (
    HepFileTraceConfig,
    HepFileTraceLoader,
    HepTraceConfig,
    HepTraceLoader,
    HepTraceLoadError,
    _HepRun,
    _normalize_run,
    _record,
)
from trace_ingest.models import UNSET, Initiator, SpanKind, TurnRole
from trace_ingest.source_links import file_source_url

START = datetime(2026, 11, 1, tzinfo=timezone.utc)
END = datetime(2026, 11, 2, tzinfo=timezone.utc)
BASE = "https://hep.example.com"
LOOKUP_REPR = (
    "Tool(name='lookup', description='Find a record.', "
    "parameters={'type': 'object', 'properties': {'id': {'type': 'integer'}}}, "
    "function=<function lookup at 0x1>)"
)
CODE_TOOL = {
    "type": "pkg.CodeTool",
    "data": {"name": "calc", "description": "Add.", "parameters": {"type": "object"}},
}


def msg(role, *parts):
    return {"role": role, "meta": {}, "name": None, "content": list(parts)}


def text(value):
    return {"text": value}


def call(call_id, name, arguments):
    return {"tool_call": {"tool_name": name, "arguments": arguments, "id": call_id, "extra": None}}


def result(call_id, name, arguments, output, error=False):
    origin = {"tool_name": name, "arguments": arguments, "id": call_id, "extra": None}
    return {"tool_call_result": {"result": output, "origin": origin, "error": error}}


def span(key, parent, operation, start, end, **tags):
    return {
        "span_id": key,
        "parent_span_id": parent,
        "operation_name": operation,
        "component": None,
        "start_time": f"2026-11-01T00:00:{start:02d}Z",
        "end_time": f"2026-11-01T00:00:{end:02d}Z",
        "duration_ms": (end - start) * 1000,
        "tags": tags,
    }


def reply(*parts, finish="stop", usage=None):
    meta = {"model": "test-model", "finish_reason": finish, "usage": usage}
    return {"replies": [{"role": "assistant", "meta": meta, "name": None, "content": list(parts)}]}


def make_run(qid="run-1", session="session-1", history=(), question="What is 1?", t0=0):
    """A run whose agent calls ``lookup`` once, then answers; a harness tool ran first."""
    ctx_args = {"workspace": "w"}
    ctx = [
        msg("assistant", call("ctx-1", "context", ctx_args)),
        msg("tool", result("ctx-1", "context", ctx_args, '{"ok": true}')),
    ]
    given = [*ctx, *history, msg("user", text(question))]
    args = {"id": 1}
    answer = f"answer to {question}"
    produced = [
        msg("assistant", call("call-1", "lookup", args)),
        msg("tool", result("call-1", "lookup", args, '{"error": "boom"}', error=True)),
        msg("assistant", text(answer)),
    ]
    usage_1 = {
        "prompt_tokens": 100,
        "completion_tokens": 10,
        "cache_read_input_tokens": 60,
        "cache_write_input_tokens": 20,
        "cache_details": [{"ttl": "5m", "inputTokens": 12}, {"ttl": "1h", "inputTokens": 8}],
    }
    usage_2 = {"prompt_tokens": 110, "completion_tokens": 20}
    spans = [
        span(
            "root",
            None,
            "haystack.pipeline.run",
            t0,
            t0 + 9,
            **{"haystack.pipeline.input_data": {"ctx": {"question": question}}},
        ),
        span(
            "builder",
            "root",
            "haystack.component.run",
            t0,
            t0 + 1,
            **{
                "haystack.component.name": "SystemContextBuilder",
                "haystack.component.type": "Code",
                "haystack.component.input": {"messages": ctx},
                "haystack.component.output": {"messages": ctx},
            },
        ),
        span(
            "ctx-tool",
            "builder",
            "haystack.agent.step.tool",
            t0,
            t0 + 1,
            **{
                "haystack.tool.name": "context",
                "haystack.tool.description": "Context.",
                "haystack.agent.step.tool.input": ctx_args,
                "haystack.agent.step.tool.output": '{"ok": true}',
            },
        ),
        span(
            "agent",
            "root",
            "haystack.component.run",
            t0 + 1,
            t0 + 9,
            **{
                "haystack.component.name": "agent",
                "haystack.component.type": "Agent",
                "haystack.component.input": {"messages": given},
            },
        ),
        span(
            "agent-run",
            "agent",
            "haystack.agent.run",
            t0 + 1,
            t0 + 9,
            **{
                "haystack.agent.max_steps": 100,
                "haystack.agent.steps_taken": 2,
                "haystack.agent.input": {"messages": given},
                "haystack.agent.output": {"messages": [*given, *produced]},
            },
        ),
        span(
            "step-0",
            "agent-run",
            "haystack.agent.step",
            t0 + 1,
            t0 + 5,
            **{"haystack.agent.step": 0},
        ),
        span(
            "llm-0",
            "step-0",
            "haystack.agent.step.llm",
            t0 + 1,
            t0 + 3,
            **{
                "haystack.agent.step.llm.input": {
                    "messages": given,
                    "tools": [LOOKUP_REPR, CODE_TOOL],
                },
                "haystack.agent.step.llm.output": reply(
                    {"reasoning": {"reasoning_text": "Look it up.", "extra": {"signature": "s"}}},
                    call("call-1", "lookup", args),
                    finish="tool_calls",
                    usage=usage_1,
                ),
            },
        ),
        span(
            "tool-0",
            "step-0",
            "haystack.agent.step.tool",
            t0 + 3,
            t0 + 5,
            **{
                "haystack.tool.name": "lookup",
                "haystack.tool.description": "Find a record.",
                "haystack.agent.step.tool.input": args,
                "haystack.agent.step.tool.output": {"error": "boom"},
            },
        ),
        span(
            "step-1",
            "agent-run",
            "haystack.agent.step",
            t0 + 5,
            t0 + 9,
            **{"haystack.agent.step": 1},
        ),
        span(
            "llm-1",
            "step-1",
            "haystack.agent.step.llm",
            t0 + 5,
            t0 + 9,
            **{
                "haystack.agent.step.llm.input": {"messages": [], "tools": []},
                "haystack.agent.step.llm.output": reply(text(answer), usage=usage_2),
            },
        ),
    ]
    return {
        "query_id": qid,
        "query": question,
        "status": "success",
        "partial": False,
        "duration_s": 9.5,
        "created_at": f"2026-11-01T00:00:{t0:02d}Z",
        "search_session_id": session,
        "pipeline_id": "pipeline",
        "user_id": "user",
        "models": ["test-model"],
        "feedback": {
            "score": 0,
            "comment": "no",
            "bookmarked": False,
            "created_at": "2026-11-01T01:00:00Z",
        },
        "token_usage": {
            "prompt_tokens": 210,
            "completion_tokens": 30,
            "cache_read_tokens": 60,
            "cache_write_tokens": 20,
            "cost_status": "priced",
            "cost_total": 0.05,
            "by_model": [
                {"span_id": "llm-0", "cost_total": 0.02},
                {"span_id": "llm-1", "cost_total": 0.03},
            ],
        },
        "haystack_trace": {"traces": spans, "logs": [{"message": "x"}], "failure": None},
    }


def walk(root):
    pending = [root]
    while pending:
        item = pending.pop()
        yield item
        pending.extend(item.children)


def normalized(run):
    return assemble([_record(_HepRun.model_validate(run))])[0]


def test_run_maps_to_canonical_trace():
    trace = normalized(make_run(session=None))
    assert trace.id == "run-1" and trace.session_id is None
    (root,) = trace.root_spans
    assert root.kind is SpanKind.AGENT and root.attributes["subtype"] == "CHAIN"
    spans = {item.id: item for item in walk(root)}

    llm0, llm1 = spans["llm-0"], spans["llm-1"]
    assert llm0.kind is SpanKind.LLM and llm0.model == "test-model"
    assert llm0.token_counts.input_total == 100
    assert llm0.token_counts.cached_input_tokens == 60
    assert llm0.token_counts.cache_write_tokens == 20
    assert llm0.token_counts.cache_writes_by_ttl == {300: 12, 3600: 8}
    assert llm0.cost_usd == 0.02
    assert llm0.output["tool_calls"][0]["function"]["name"] == "lookup"
    assert llm0.output["reasoning"] == "Look it up."
    assert "signature" not in json.dumps(llm0.output)
    assert llm0.input is UNSET
    assert [d.name for d in llm0.tool_definitions] == ["lookup", "calc"]
    assert llm0.tool_definitions[0].description == "Find a record."
    assert llm0.tool_definitions[0].input_schema["properties"] == {"id": {"type": "integer"}}
    assert llm0.tool_definitions[0].raw == LOOKUP_REPR
    assert llm0.tool_definitions[1].raw == CODE_TOOL
    assert llm1.tool_definitions == [] and llm1.output["content"] == "answer to What is 1?"
    assert llm1.token_counts.cached_input_tokens is None

    tool, harness = spans["tool-0"], spans["ctx-tool"]
    assert tool.kind is SpanKind.TOOL and tool.tool_name == "lookup"
    assert tool.input == {"id": 1} and tool.error == "boom"
    assert tool.tool_call.call_id == "call-1"
    assert tool.tool_call.initiator is Initiator.MODEL
    assert tool.tool_call.results[0].is_error is True
    assert harness.tool_call.call_id == "ctx-1"
    assert harness.tool_call.initiator is Initiator.HARNESS
    assert harness.tool_call.results[0].is_error is False
    # Components that hold the agent or run tools repeat their messages; others keep them.
    assert spans["agent"].input is UNSET and spans["builder"].output is UNSET
    assert root.input == {"ctx": {"question": "What is 1?"}}

    assert [t.role for t in root.turns if t.role is TurnRole.USER] == [TurnRole.USER]
    assert root.turns[-1].content == "answer to What is 1?"
    assert any(
        t.tool_call_span_ids == ["tool-0"] and t.llm_span_ids == ["llm-0"] for t in root.turns
    )
    assert trace.aggregate.latency_ms == 9500
    assert trace.aggregate.cost_usd == 0.05
    assert trace.aggregate.token_counts.cache_write_tokens == 20
    assert trace.evaluator_results["hep/user_feedback"]["comment"] == "no"
    assert trace.attributes["source_pointer"] == {"provider": "hep", "trace_id": "run-1"}
    assert {loss.code for loss in trace.losses} == {
        "llm_input_messages_omitted",
        "agent_and_component_io_omitted",
        "logs_omitted",
    }


def test_unpriced_runs_and_failures_keep_only_what_was_recorded():
    run = make_run(session=None)
    run["token_usage"]["cost_status"] = None
    run["token_usage"]["cost_total"] = None
    run["haystack_trace"]["failure"] = {"type": "RuntimeError", "message": "model down"}
    spans = run["haystack_trace"]["traces"]
    llm = next(s for s in spans if s["span_id"] == "llm-1")
    del llm["tags"]["haystack.agent.step.llm.output"]
    llm["tags"].update({"error": True, "error.type": "ConnectError", "error.message": "down"})
    trace = normalized(run)
    assert trace.aggregate.cost_usd is None
    (root,) = trace.root_spans
    assert root.error == "RuntimeError: model down"
    (failed,) = [s for s in walk(root) if s.id == "llm-1"]
    assert failed.kind is SpanKind.LLM and failed.output is UNSET and failed.model is None
    assert failed.token_counts is None and failed.error == "ConnectError: down"
    assert any(t.llm_span_ids == ["llm-1"] and t.content is UNSET for t in root.turns)


def test_session_runs_merge_with_prefixed_spans_and_deduplicated_history():
    first = make_run("run-1", question="q1", t0=0)
    history = [msg("user", text("q1")), msg("assistant", text("answer to q1"))]
    second = make_run("run-2", question="q2", t0=20)
    # The second request re-sends the first conversation (without the harness context).
    agent_input = second["haystack_trace"]["traces"][4]["tags"]["haystack.agent.input"]
    agent_input["messages"][2:2] = history
    records = [_record(_HepRun.model_validate(run)) for run in (second, first)]
    (trace,) = assemble(records)
    assert trace.id == "session:session-1"
    assert (trace.session_id, trace.session_basis) == ("session-1", "hep.search_session_id")
    (root,) = trace.root_spans
    assert [c.id for c in root.children] == ["run-1/root", "run-2/root"]
    assert root.children[0].children[0].id == "run-1/builder"
    assert root.turns is not UNSET
    users = [t.content for t in root.turns if t.role is TurnRole.USER]
    assert users == ["q1", "q2"]
    answers = [t.content for t in root.turns if t.role is TurnRole.AGENT and t.content]
    assert answers.count("answer to q1") == 1 and answers[-1] == "answer to q2"
    assert set(trace.evaluator_results) == {"hep/user_feedback"}


@pytest.mark.parametrize(
    "corruption,match",
    [
        ("duplicate", "Duplicate"),
        ("missing-parent", "missing parent"),
        ("cycle", "parent cycle"),
        ("empty", "no spans"),
    ],
)
def test_invalid_graphs_fail_instead_of_returning_partial_traces(corruption, match):
    run = make_run()
    spans = run["haystack_trace"]["traces"]
    if corruption == "duplicate":
        spans.append(copy.deepcopy(spans[0]))
    elif corruption == "missing-parent":
        spans[1]["parent_span_id"] = "absent"
    elif corruption == "cycle":
        spans[1]["parent_span_id"] = "ctx-tool"
        spans[2]["parent_span_id"] = "builder"
    else:
        spans.clear()
    with pytest.raises(HepTraceLoadError, match=match):
        _normalize_run(_HepRun.model_validate(run))


def test_runs_without_spans_are_skipped(tmp_path):
    cancelled = make_run()
    cancelled["query_id"] = "cancelled"
    cancelled["search_session_id"] = None
    cancelled["haystack_trace"]["traces"] = []
    (tmp_path / "ok.json").write_text(json.dumps(make_run()))
    (tmp_path / "cancelled.json").write_text(json.dumps(cancelled))
    loader = HepFileTraceLoader(HepFileTraceConfig(tmp_path))
    snapshot = loader.load()
    assert len(snapshot) == 1
    assert loader.describe()["export_trace_count"] == 2


def config(**kwargs):
    kwargs.setdefault("api_url", BASE)
    return HepTraceConfig("ws-1", "svc-1", START, END, **kwargs)


def summary(run):
    return {key: run[key] for key in ("query_id", "created_at", "search_session_id")}


def test_load_lists_the_window_and_exports_only_selected_conversations(monkeypatch):
    monkeypatch.setenv("HEP_API_KEY", "test-secret")
    monkeypatch.setenv("HEP_API_URL", "https://overridden.example.com")
    runs = {
        "too-new": make_run("too-new", "s-new", t0=50),
        "a-new": make_run("a-new", "s-a", t0=40),
        "b": make_run("b", "s-b", t0=30),
        "a-old": make_run("a-old", "s-a", t0=20),
        "c": make_run("c", "s-c", t0=10),
        "too-old": make_run("too-old", "s-old", t0=5),
    }
    runs["too-new"]["created_at"] = "2026-11-02T00:00:00Z"  # the end of the window is exclusive
    runs["too-old"]["created_at"] = "2026-10-31T23:59:59Z"
    pages = {
        None: ([runs["too-new"], runs["a-new"], runs["b"]], "page-2"),
        "page-2": ([runs["a-old"], runs["c"], runs["too-old"]], None),
    }
    requests = []

    def respond(request):
        requests.append(request)
        assert request.url.host == "hep.example.com"
        assert request.headers["Authorization"] == "Bearer test-secret"
        prefix = "/api/v1/workspaces/ws-1/deployments/svc-1/traces"
        assert request.url.path.startswith(prefix)
        if request.url.path == prefix:
            params = request.url.params
            assert params["filter"] == (
                "created_at ge '2026-11-01T00:00:00Z' and created_at le '2026-11-02T00:00:01Z'"
            )
            assert (params["field"], params["order"]) == ("created_at", "DESC")
            data, cursor = pages[params.get("cursor")]
            return httpx.Response(
                200,
                json={"data": [summary(r) for r in data], "has_more": bool(cursor), "next": cursor},
            )
        _, query_id, tail = request.url.path.removeprefix(prefix).split("/")
        assert tail == "export"
        return httpx.Response(200, json=runs[query_id])

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        loader = HepTraceLoader(config(max_traces=2), client)
        snapshot = loader.load()
    exported = [r.url.path.split("/")[-2] for r in requests if r.url.path.endswith("/export")]
    assert exported == ["a-new", "a-old", "b"]  # newest two conversations, no lookahead
    assert [t.id for t in snapshot] == ["session:s-a", "session:s-b"]
    description = loader.describe()
    assert description["trace_count"] == 2 and description["call_count"] == 6
    assert description["distinct_sessions"] == 2 and description["source"] == "hep"
    assert description["service_id"] == "svc-1" and description["api_url"] == BASE


def test_runs_without_a_session_stay_separate_conversations(monkeypatch):
    monkeypatch.setenv("HEP_API_KEY", "test-secret")
    runs = {k: make_run(k, None, t0=t) for k, t in (("one", 10), ("two", 20))}
    for run in runs.values():
        run["search_session_id"] = None

    def respond(request):
        if request.url.path.endswith("/traces"):
            return httpx.Response(
                200, json={"data": [summary(runs["two"]), summary(runs["one"])], "has_more": False}
            )
        return httpx.Response(200, json=runs[request.url.path.split("/")[-2]])

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        snapshot = HepTraceLoader(config(), client).load()
    assert sorted(t.id for t in snapshot) == ["one", "two"]
    assert all(t.session_id is None for t in snapshot)


@pytest.mark.parametrize(
    "page,match",
    [
        ({"data": [], "has_more": True}, "cursor"),
        ({"data": "x", "has_more": False}, "data list"),
        ({"data": [], "has_more": "no"}, "has_more"),
        (
            {"data": [{"query_id": "r", "created_at": "2026-11-01T00:00:01"}], "has_more": False},
            "Invalid",
        ),
    ],
)
def test_malformed_run_lists_fail(monkeypatch, page, match):
    monkeypatch.setenv("HEP_API_KEY", "test-secret")
    with httpx.Client(
        transport=httpx.MockTransport(lambda r: httpx.Response(200, json=page))
    ) as client:
        with pytest.raises(HepTraceLoadError, match=match):
            HepTraceLoader(config(), client).load()


def test_export_for_a_different_run_fails(monkeypatch):
    monkeypatch.setenv("HEP_API_KEY", "test-secret")
    run = make_run("listed")

    def respond(request):
        if request.url.path.endswith("/traces"):
            return httpx.Response(200, json={"data": [summary(run)], "has_more": False})
        return httpx.Response(200, json=make_run("other"))

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        with pytest.raises(HepTraceLoadError, match="different run"):
            HepTraceLoader(config(), client).load()


@pytest.mark.parametrize(
    "status,retry_after,expected_retries",
    [(429, "2", 6), (503, None, 6), (401, None, 0), (None, None, 0)],
)
def test_transient_failures_retry_and_permanent_ones_do_not_leak_the_key(
    monkeypatch, status, retry_after, expected_retries
):
    monkeypatch.setenv("HEP_API_KEY", "test-secret")
    waits = []
    monkeypatch.setattr(time, "sleep", waits.append)
    requests = []

    def respond(request):
        requests.append(request)
        if status is None:
            raise httpx.ReadTimeout("test-secret")
        headers = {} if retry_after is None else {"Retry-After": retry_after}
        return httpx.Response(status, headers=headers, text="test-secret")

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        match = "connectivity" if status is None else f"HTTP {status}"
        with pytest.raises(HepTraceLoadError, match=match) as caught:
            HepTraceLoader(config(), client).load()
    assert "test-secret" not in str(caught.value)
    assert len(waits) == expected_retries and len(requests) == expected_retries + 1
    assert all(0 < wait <= 60 for wait in waits)


def test_a_transient_failure_is_retried_on_the_same_request(monkeypatch):
    monkeypatch.setenv("HEP_API_KEY", "test-secret")
    monkeypatch.setattr(time, "sleep", lambda _: None)
    seen = []

    def respond(request):
        seen.append(str(request.url))
        if len(seen) == 1:
            return httpx.Response(503)
        return httpx.Response(200, json={"data": [], "has_more": False})

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        assert HepTraceLoader(config(), client).load().trace_count == 0
    assert seen[0] == seen[1]


def test_missing_key_and_bad_urls_fail_before_any_request(monkeypatch):
    monkeypatch.delenv("HEP_API_KEY", raising=False)
    monkeypatch.delenv("HEP_API_URL", raising=False)
    with pytest.raises(HepTraceLoadError, match="HEP_API_KEY"):
        HepTraceLoader(config()).load()
    monkeypatch.setenv("HEP_API_KEY", "test-secret")
    with pytest.raises(HepTraceLoadError, match="HTTP"):
        HepTraceLoader(config(api_url="ftp://hep.example.com")).load()
    with pytest.raises(HepTraceLoadError, match="credentials"):
        HepTraceLoader(config(api_url="https://user:pass@hep.example.com")).load()


def test_selection_is_validated():
    for kwargs, match in (
        ({"workspace": " "}, "workspace"),
        ({"service_id": ""}, "service_id"),
        ({"from_timestamp": START.replace(tzinfo=None)}, "timezone"),
        ({"to_timestamp": START}, "after"),
        ({"max_traces": 0}, "max_traces"),
    ):
        values: dict[str, object] = {
            "workspace": "w",
            "service_id": "s",
            "from_timestamp": START,
            "to_timestamp": END,
        }
        values.update(kwargs)
        with pytest.raises(ValueError, match=match):
            HepTraceConfig(**values)  # ty: ignore[invalid-argument-type]


def test_cli_configuration_credentials_and_loader_selection(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("COMPASS_API_KEY", "model-key")
    monkeypatch.setenv("HEP_API_KEY", "test-secret")
    run = get_config(
        [
            "--trace.hep.workspace",
            "ws-1",
            "--trace.hep.service-id",
            "svc-1",
            "--trace.hep.from-timestamp",
            START.isoformat(),
            "--trace.hep.to-timestamp",
            END.isoformat(),
            "--trace.max-traces",
            "3",
        ]
    )
    assert _check_environment(run) == "model-key"
    loader = _configured_trace_loader(run.trace)
    assert isinstance(loader, HepTraceLoader)
    assert loader.config.max_traces == 3 and loader.config.service_id == "svc-1"
    monkeypatch.delenv("HEP_API_KEY")
    with pytest.raises(ValueError, match="HEP_API_KEY"):
        _check_environment(run)


# ---- run exports --------------------------------------------------------------------------------


def write_exports(directory, runs, jsonl=()):
    """Save each run as the platform exports it; the runs named in ``jsonl`` share one JSONL file."""
    directory.mkdir(exist_ok=True)
    for run in runs:
        if run["query_id"] not in jsonl:
            (directory / f"{run['query_id']}.json").write_text(json.dumps(run))
    lines = [json.dumps(run) for run in runs if run["query_id"] in jsonl]
    if lines:
        (directory / "runs.jsonl").write_text("\n".join(lines) + "\n")
    return directory


def without_links(value):
    if isinstance(value, dict):
        return {key: without_links(item) for key, item in value.items() if key != "source_url"}
    if isinstance(value, list):
        return [without_links(item) for item in value]
    return value


def live_load(monkeypatch, runs, **kwargs):
    monkeypatch.setenv("HEP_API_KEY", "test-secret")
    newest_first = sorted(runs.values(), key=lambda run: run["created_at"], reverse=True)

    def respond(request):
        if request.url.path.endswith("/traces"):
            return httpx.Response(
                200, json={"data": [summary(run) for run in newest_first], "has_more": False}
            )
        return httpx.Response(200, json=runs[request.url.path.split("/")[-2]])

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        loader = HepTraceLoader(config(**kwargs), client)
        return loader.load(), loader.describe()


def test_exports_load_the_conversations_a_live_load_selects(tmp_path, monkeypatch):
    runs = {
        qid: make_run(qid, session, t0=t0)
        for qid, session, t0 in (("a-new", "s-a", 40), ("b", "s-b", 30), ("a-old", "s-a", 20))
    }
    runs["c"] = make_run("c", None, t0=10)
    path = write_exports(tmp_path / "exports", runs.values(), jsonl={"b", "c"})
    monkeypatch.delenv("HEP_API_KEY", raising=False)  # exports need no platform credentials
    loader = HepFileTraceLoader(HepFileTraceConfig(path, max_traces=2))
    offline = list(loader.load())
    live, live_description = live_load(monkeypatch, runs, max_traces=2)

    assert [trace.id for trace in offline] == ["session:s-a", "session:s-b"]
    assert [without_links(t.model_dump()) for t in offline] == [
        without_links(t.model_dump()) for t in live
    ]
    description = loader.describe()
    assert description["source"] == f"hep-export:{path.resolve()}"
    assert description["export_path"] == str(path.resolve())
    assert (description["export_trace_count"], description["truncated"]) == (4, True)
    for key in ("trace_count", "span_count", "call_count", "distinct_sessions"):
        assert description[key] == live_description[key]


def test_each_run_links_to_its_export_file_and_line(tmp_path):
    runs = [make_run("one", None, t0=10), make_run("two", None, t0=20), make_run("three", None)]
    write_exports(tmp_path, runs, jsonl={"one", "two"})
    traces = list(HepFileTraceLoader(HepFileTraceConfig(tmp_path)).load())
    assert [trace.id for trace in traces] == ["two", "one", "three"]  # newest first
    links = {trace.id: trace.source_url for trace in traces}
    assert links == {
        "one": file_source_url(tmp_path / "runs.jsonl", 1),
        "two": file_source_url(tmp_path / "runs.jsonl", 2),
        "three": file_source_url(tmp_path / "three.json"),
    }
    single = HepFileTraceLoader(HepFileTraceConfig(tmp_path / "three.json"))
    assert [trace.id for trace in single.load()] == ["three"]
    assert single.describe()["truncated"] is False


def _export_without(key):
    run = make_run(session=None)
    del run[key]
    return json.dumps(run)


def _naive_export():
    run = make_run(session=None)
    run["created_at"] = "2026-11-01T00:00:00"
    return json.dumps(run)


def _broken_graph_export():
    run = make_run(session=None)
    run["haystack_trace"]["traces"][1]["parent_span_id"] = "absent"
    return json.dumps(run)


@pytest.mark.parametrize(
    "name,contents,match",
    [
        ("run.json", b"\xff", "UTF-8"),
        ("run.json", "{", "not a run export"),
        ("runs.jsonl", json.dumps(make_run(session=None)) + "\n{\n", "line 2"),
        ("run.json", _export_without("created_at"), "created_at"),
        ("run.json", _naive_export(), "created_at"),
        ("run.json", json.dumps({"data": [], "has_more": False}), "not a run export"),
        ("runs.jsonl", "\n".join([json.dumps(make_run(session=None))] * 2), "repeats run run-1"),
        ("runs.jsonl", "\n", "no runs"),
        ("run.json", _broken_graph_export(), "missing parent"),
    ],
)
def test_malformed_exports_fail_instead_of_loading_part_of_them(tmp_path, name, contents, match):
    path = tmp_path / name
    path.write_bytes(contents if isinstance(contents, bytes) else contents.encode())
    with pytest.raises(HepTraceLoadError, match=match):
        HepFileTraceLoader(HepFileTraceConfig(path)).load()


def test_an_export_directory_needs_export_files_and_max_traces_is_validated(tmp_path):
    (tmp_path / "notes.txt").write_text("not an export")
    with pytest.raises(HepTraceLoadError, match=r"no \.json or \.jsonl files"):
        HepFileTraceLoader(HepFileTraceConfig(tmp_path)).load()
    with pytest.raises(ValueError, match="max_traces"):
        HepFileTraceConfig(tmp_path, max_traces=0)


def test_cli_analyzes_exports_through_compass_signals_without_a_hep_key(
    tmp_path, monkeypatch, select_signals
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("HEP_API_KEY", raising=False)
    monkeypatch.setenv("COMPASS_API_KEY", "model-key")
    path = write_exports(tmp_path / "exports", [make_run(f"run-{i}", None, t0=i) for i in range(4)])
    args = ["--trace.hep-trace-export-file.path", str(path), "--trace.max-traces", "3"]
    run = get_config(args)
    assert _check_environment(run) == "model-key"
    loader = _configured_trace_loader(run.trace)
    assert isinstance(loader, HepFileTraceLoader) and loader.config.max_traces == 3

    compile_insights = AsyncMock(return_value=[])
    monkeypatch.setattr(cli, "_build_llm", lambda *args: FakeLLMClient())
    monkeypatch.setattr(
        cli,
        "InsightCompilation",
        lambda **kwargs: SimpleNamespace(compile_insights=compile_insights),
    )
    signals = json.dumps(select_signals(tool_issues={}))
    output = ["--output-path", str(tmp_path / "insights.yml"), "--compass-signals", signals]
    assert cli.main([*args, *output]) == cli.EXIT_OK
    (results, snapshot, *_), _ = compile_insights.call_args
    assert [result.signal_name for result in results] == ["tool-issues"]
    assert [trace.id for trace in snapshot] == ["run-3", "run-2", "run-1"]
