# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read Haystack Enterprise Platform (HEP) service runs through the platform's REST API."""

from __future__ import annotations

import ast
import heapq
import json
import logging
import os
import re
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from functools import cache
from typing import Any
from urllib.parse import quote, urlsplit

import httpx
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, JsonValue

from trace_ingest.loaders.helper.merge import Record, assemble
from trace_ingest.loaders.helper.token_counts import count, token_counts
from trace_ingest.loaders.helper.tool_definitions import tool_definitions
from trace_ingest.loaders.trace_loaders import TraceDescription
from trace_ingest.models import (
    UNSET,
    Initiator,
    Loss,
    Span,
    SpanKind,
    ToolCall,
    ToolDefinition,
    ToolResult,
    Trace,
    TraceAggregate,
    TraceSnapshot,
)
from trace_ingest.source_links import validate_source_url

HEP_DEFAULT_MAX_TRACES = 100
HEP_DEFAULT_API_URL = "https://api.cloud.deepset.ai"
_PAGE_SIZE = 100
_RETRY_STATUS = frozenset({429, 502, 503, 504})
_RETRY_DELAYS_SECONDS = (1, 2, 4, 8, 15, 15)
_LOGGER = logging.getLogger(__name__)

# Haystack operation names recorded by the platform's tracer.
_PIPELINE = "haystack.pipeline.run"
_COMPONENT = "haystack.component.run"
_AGENT = "haystack.agent.run"
_STEP = "haystack.agent.step"
_LLM = "haystack.agent.step.llm"
_TOOL = "haystack.agent.step.tool"


class HepTraceLoadError(RuntimeError):
    """The HEP selection could not be fetched or normalized completely."""


def validate_hep_selection(workspace: str, service_id: str, start: datetime, end: datetime) -> None:
    """Require a workspace, a service and an explicit timezone-aware selection window."""
    if not workspace.strip():
        raise ValueError("HEP workspace must not be blank")
    if not service_id.strip():
        raise ValueError("HEP service_id must not be blank")
    for value in (start, end):
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("HEP timestamps must include a timezone")
    if end <= start:
        raise ValueError("HEP to_timestamp must be after from_timestamp")


@dataclass(frozen=True)
class HepTraceConfig:
    """Select the newest conversations of one service in a bounded time window."""

    workspace: str
    service_id: str
    from_timestamp: datetime
    to_timestamp: datetime
    api_url: str | None = None
    max_traces: int = HEP_DEFAULT_MAX_TRACES

    def __post_init__(self) -> None:
        validate_hep_selection(
            self.workspace, self.service_id, self.from_timestamp, self.to_timestamp
        )
        if self.max_traces < 1:
            raise ValueError("max_traces must be at least 1")


class HepTraceDescription(TraceDescription):
    """Selection and corpus facts without credentials."""

    api_url: str
    workspace: str
    service_id: str
    from_timestamp: str
    to_timestamp: str
    max_traces: int
    span_count: int


class _RunSummary(BaseModel):
    """One entry of the run list; the list carries no spans."""

    model_config = ConfigDict(extra="ignore")
    query_id: str = Field(min_length=1)
    created_at: AwareDatetime
    search_session_id: str | None = None


class _HepSpan(BaseModel):
    """Documented trace span envelope; the Haystack tracer's tags stay free-form."""

    model_config = ConfigDict(extra="allow")
    span_id: str = Field(min_length=1)
    parent_span_id: str | None = None
    operation_name: str
    start_time: AwareDatetime
    end_time: AwareDatetime | None = None
    tags: dict[str, JsonValue] = Field(default_factory=dict)


class _HepTrace(BaseModel):
    model_config = ConfigDict(extra="allow")
    traces: list[_HepSpan]
    logs: list[JsonValue] | None = None
    failure: dict[str, JsonValue] | None = None


class _HepRun(BaseModel):
    """The run export: platform metadata around the recorded Haystack trace."""

    model_config = ConfigDict(extra="allow")
    query_id: str = Field(min_length=1)
    search_session_id: str | None = None
    duration_s: float | None = None
    feedback: dict[str, JsonValue] | None = None
    token_usage: dict[str, JsonValue] | None = None
    haystack_trace: _HepTrace


@dataclass
class HepTraceLoader:
    """List the runs of a window, keep the newest conversations, export each run in full.

    The list endpoint returns run summaries without spans, so the whole window can be
    listed cheaply and grouped by ``search_session_id`` before any span is downloaded.
    """

    config: HepTraceConfig
    client: httpx.Client | None = field(default=None, repr=False)
    _snapshot: TraceSnapshot | None = field(default=None, init=False, repr=False)
    _api_url: str = field(default="", init=False)

    def load(self) -> TraceSnapshot:
        self._snapshot = None
        key = os.environ.get("HEP_API_KEY", "").strip()
        if not key:
            raise HepTraceLoadError("HEP_API_KEY is required")
        base = (self.config.api_url or os.environ.get("HEP_API_URL") or HEP_DEFAULT_API_URL).rstrip(
            "/"
        )
        try:
            validate_source_url(base)
            parsed = urlsplit(base)
            if parsed.scheme not in {"http", "https"} or parsed.query or parsed.fragment:
                raise ValueError(
                    "HEP api_url must be an HTTP(S) base URL without query or fragment"
                )
            self._api_url = base
            if self.client is not None:
                snapshot = self._load(self.client, key)
            else:
                with httpx.Client(timeout=120) as client:
                    snapshot = self._load(client, key)
        except HepTraceLoadError:
            raise
        except httpx.HTTPStatusError as error:
            raise HepTraceLoadError(
                f"HEP request failed (HTTP {error.response.status_code})"
            ) from error
        except httpx.RequestError as error:
            raise HepTraceLoadError("HEP request failed; check API URL and connectivity") from error
        except (ValueError, TypeError, OverflowError) as error:
            raise HepTraceLoadError(f"Invalid HEP response or configuration: {error}") from error
        self._snapshot = snapshot
        return snapshot

    def _get(self, client: httpx.Client, key: str, path: str, **params: str | int) -> JsonValue:
        # A service is a deployment; its runs are addressed by workspace *name*, unlike pipelines.
        url = f"{self._api_url}/api/v1/workspaces/{quote(self.config.workspace, safe='')}"
        url += f"/deployments/{quote(self.config.service_id, safe='')}/traces{path}"
        for delay in (*_RETRY_DELAYS_SECONDS, None):
            response = client.get(url, params=params, headers={"Authorization": f"Bearer {key}"})
            if response.status_code not in _RETRY_STATUS or delay is None:
                break
            retry_after = response.headers.get("Retry-After", "")
            wait = int(retry_after) if retry_after.isascii() and retry_after.isdecimal() else delay
            response.close()
            _LOGGER.warning("HEP returned HTTP %s; retrying in %ss", response.status_code, wait)
            time.sleep(min(wait, 60))
        response.raise_for_status()
        return response.json()

    def _summaries(self, client: httpx.Client, key: str) -> Iterator[_RunSummary]:
        """Runs created in the window, newest first."""
        config = self.config
        # The platform filters on whole seconds and `le`; the exact window is applied below.
        fmt = "%Y-%m-%dT%H:%M:%SZ"
        since = config.from_timestamp.astimezone(timezone.utc).strftime(fmt)
        until = (config.to_timestamp + timedelta(seconds=1)).astimezone(timezone.utc).strftime(fmt)
        cursor = None
        seen: set[str] = set()
        while True:
            params: dict[str, str | int] = {
                "limit": _PAGE_SIZE,
                "filter": f"created_at ge '{since}' and created_at le '{until}'",
                "field": "created_at",
                "order": "DESC",
            }
            if cursor is not None:
                params["cursor"] = cursor
            page = self._get(client, key, "", **params)
            if not isinstance(page, dict) or not isinstance(page.get("data"), list):
                raise HepTraceLoadError("HEP run list response must contain a data list")
            if not isinstance(page.get("has_more"), bool):
                raise HepTraceLoadError("HEP run list response is missing has_more")
            for raw in page["data"]:
                summary = _RunSummary.model_validate(raw)
                if summary.created_at < config.from_timestamp:
                    return  # Newest first: everything after this is older than the window.
                if summary.created_at < config.to_timestamp:
                    yield summary
            if not page["has_more"]:
                return
            cursor = page.get("next") or page.get("cursor")
            if not isinstance(cursor, str) or not cursor or cursor in seen:
                raise HepTraceLoadError("HEP pagination cursor is missing or repeated")
            seen.add(cursor)

    def _load(self, client: httpx.Client, key: str) -> TraceSnapshot:
        # The window is listed completely, so the selected conversations are complete too.
        # ponytail: lists every run of the window; fine for days of traffic, add paging limits if not.
        selected: dict[str, list[_RunSummary]] = {}
        for summary in self._summaries(client, key):
            group = summary.search_session_id or f"run:{summary.query_id}"
            if group in selected or len(selected) < self.config.max_traces:
                selected.setdefault(group, []).append(summary)
        records = []
        for group in selected.values():
            for summary in group:
                # ponytail: sequential exports; use a small thread pool if loads are slow.
                run = _HepRun.model_validate(
                    self._get(client, key, f"/{quote(summary.query_id, safe='')}/export")
                )
                if run.query_id != summary.query_id:
                    raise HepTraceLoadError("HEP export belongs to a different run")
                records.append(_record(run))
        return TraceSnapshot(assemble(records))

    def describe(self) -> HepTraceDescription:
        traces = list(self._snapshot) if self._snapshot is not None else []
        spans = [span for trace in traces for span in _walk(trace.root_spans)]
        return HepTraceDescription(
            source="hep",
            trace_count=len(traces),
            span_count=sum("hep" in span.attributes for span in spans),
            call_count=sum(span.kind is SpanKind.TOOL for span in spans),
            distinct_cases=len({trace.case_id or trace.id for trace in traces}),
            distinct_sessions=len({trace.session_id for trace in traces if trace.session_id}),
            api_url=self._api_url,
            workspace=self.config.workspace,
            service_id=self.config.service_id,
            from_timestamp=self.config.from_timestamp.isoformat(),
            to_timestamp=self.config.to_timestamp.isoformat(),
            max_traces=self.config.max_traces,
        )


def _walk(roots: list[Span]) -> Iterator[Span]:
    pending = list(reversed(roots))
    while pending:
        span = pending.pop()
        yield span
        pending.extend(reversed(span.children))


def _canon(value: object) -> str:
    return json.dumps(value, sort_keys=True, default=str)


# ---- Haystack messages ------------------------------------------------------------------------
# A recorded ChatMessage is {"role", "content": [{"text"} | {"tool_call"} | {"tool_call_result"} |
# {"reasoning"}]}. Conversations are handed to the shared turn builder as OpenAI-style messages.


def _parts(message: object, key: str) -> list[Any]:
    content = message.get("content") if isinstance(message, dict) else None
    if not isinstance(content, list):
        return []
    return [part[key] for part in content if isinstance(part, dict) and part.get(key) is not None]


def _messages(value: JsonValue | None) -> list[Any]:
    messages = value.get("messages") if isinstance(value, dict) else None
    return messages if isinstance(messages, list) else []


def _tool_calls(message: object) -> list[dict[str, Any]]:
    return [call for call in _parts(message, "tool_call") if isinstance(call, dict)]


def _chat_message(message: dict[str, Any]) -> dict[str, Any]:
    """An assistant, user or system message as {"role", "content", "tool_calls"?, "reasoning"?}."""
    texts = [part for part in _parts(message, "text") if isinstance(part, str)]
    record: dict[str, Any] = {
        "role": message.get("role"),
        "content": "".join(texts) if texts else None,
    }
    calls = _tool_calls(message)
    if calls:
        record["tool_calls"] = [
            {
                "id": call.get("id"),
                "type": "function",
                "function": {"name": call.get("tool_name"), "arguments": call.get("arguments")},
            }
            for call in calls
        ]
    reasoning = [
        text
        for part in _parts(message, "reasoning")
        if isinstance(part, dict) and isinstance(text := part.get("reasoning_text"), str) and text
    ]
    if reasoning:
        record["reasoning"] = "\n".join(reasoning)
    return record


def _conversation(messages: list[Any]) -> list[dict[str, Any]]:
    """Recorded messages as chat records; each tool result becomes its own tool message."""
    records: list[dict[str, Any]] = []
    for message in messages:
        if not isinstance(message, dict):
            continue
        if message.get("role") == "tool":
            for result in _parts(message, "tool_call_result"):
                origin = result.get("origin") if isinstance(result, dict) else None
                records.append(
                    {
                        "role": "tool",
                        "tool_call_id": origin.get("id") if isinstance(origin, dict) else None,
                        "content": result.get("result") if isinstance(result, dict) else None,
                    }
                )
        else:
            records.append(_chat_message(message))
    return records


# ---- tools ------------------------------------------------------------------------------------
# The tools of an LLM call are recorded as Python reprs (``Tool(name=..., parameters={...})``) or as
# serialized components (``{"type": ..., "data": {name, description, parameters}}``).

_TOOL_REPR = re.compile(
    r"Tool\(name='([^']+)', description=(.*?), parameters=(\{.*\}), function=", re.S
)


def _definition(item: JsonValue) -> ToolDefinition:
    spec: JsonValue | dict[str, Any] | None = None
    if isinstance(item, str):
        named = re.match(r"Tool\(name='([^']+)'", item)
        spec = {"name": named[1]} if named else None
        if match := _TOOL_REPR.match(item):
            try:
                spec = {
                    "name": match[1],
                    "description": ast.literal_eval(match[2]),
                    "parameters": ast.literal_eval(match[3]),
                }
            except (ValueError, SyntaxError, RecursionError):
                pass  # keep the name; the repr stays in raw
    elif isinstance(item, dict):
        spec = item["data"] if isinstance(item.get("data"), dict) else item
    parsed = tool_definitions([spec]) if spec else None
    definition = parsed[0] if parsed else ToolDefinition(raw=item)
    definition.raw = item
    return definition


@cache
def _tool_list(encoded: str) -> tuple[ToolDefinition, ...]:
    return tuple(_definition(item) for item in json.loads(encoded))


# ---- spans ------------------------------------------------------------------------------------


def _ttl_seconds(value: object) -> int | None:
    match = re.fullmatch(r"(\d+)([smh])", value) if isinstance(value, str) else None
    return int(match[1]) * {"s": 1, "m": 60, "h": 3600}[match[2]] if match else None


def _cache_writes_by_ttl(details: object) -> dict[int, int] | None:
    by_ttl: dict[int, int] = {}
    for detail in details if isinstance(details, list) else []:
        ttl = _ttl_seconds(detail.get("ttl")) if isinstance(detail, dict) else None
        tokens = count(detail.get("inputTokens")) if ttl is not None else None
        if ttl is not None and tokens is not None:
            by_ttl[ttl] = by_ttl.get(ttl, 0) + tokens
    return by_ttl or None


def _cost(value: object) -> float | None:
    return (
        float(value)
        if isinstance(value, (int, float)) and not isinstance(value, bool) and value >= 0
        else None
    )


def _error(tags: dict[str, JsonValue]) -> str | None:
    if not tags.get("error"):
        return None
    kind, message = tags.get("error.type"), tags.get("error.message")
    return ": ".join(str(part) for part in (kind, message) if part) or "error"


class _Run:
    """One export's lookups: tool results by call id, span costs, and tool-call matching."""

    def __init__(self, run: _HepRun) -> None:
        self.spans = {span.span_id: span for span in run.haystack_trace.traces}
        self.children: dict[str | None, list[_HepSpan]] = {}
        for span in run.haystack_trace.traces:
            self.children.setdefault(span.parent_span_id, []).append(span)
        agent = next((s for s in self.spans.values() if s.operation_name == _AGENT), None)
        self.agent_tags = agent.tags if agent else {}
        self.results: dict[str, dict[str, Any]] = {}
        for key in ("haystack.agent.input", "haystack.agent.output"):
            for message in _messages(self.agent_tags.get(key)):
                for result in _parts(message, "tool_call_result"):
                    origin = result.get("origin") if isinstance(result, dict) else None
                    if isinstance(origin, dict) and isinstance(origin.get("id"), str):
                        self.results[origin["id"]] = result
        usage = run.token_usage or {}
        by_model = usage.get("by_model")
        priced = usage.get("cost_status") == "priced"
        self.span_cost = (
            {
                entry["span_id"]: _cost(entry.get("cost_total"))
                for entry in by_model
                if isinstance(entry, dict) and isinstance(entry.get("span_id"), str)
            }
            if priced and isinstance(by_model, list)
            else {}
        )
        self.claimed: set[str] = set()

    def call_id(self, tool: _HepSpan) -> str | None:
        """The id of the recorded call this tool span ran: same name and arguments, unclaimed.

        Candidates are the calls of the sibling LLM replies, or, for a tool a component ran
        itself, the calls in that component's output messages.
        """
        parent = self.spans.get(tool.parent_span_id or "")
        if parent is None:
            return None
        candidates: list[dict[str, Any]] = []
        for sibling in self.children.get(parent.span_id, []):
            if sibling.operation_name == _LLM:
                output = sibling.tags.get(f"{_LLM}.output")
                for reply in output.get("replies", []) if isinstance(output, dict) else []:
                    candidates += _tool_calls(reply)
        if parent.operation_name == _COMPONENT:
            for message in _messages(parent.tags.get("haystack.component.output")):
                candidates += _tool_calls(message)
        for call in candidates:
            if (
                isinstance(call.get("id"), str)
                and call["id"] not in self.claimed
                and call.get("tool_name") == tool.tags.get("haystack.tool.name")
                and _canon(call.get("arguments")) == _canon(tool.tags.get(f"{_TOOL}.input"))
            ):
                self.claimed.add(call["id"])
                return call["id"]
        return None

    def llm(self, provider: _HepSpan, common: dict[str, Any]) -> Span:
        tags = provider.tags
        call_input = tags.get(f"{_LLM}.input")
        tools = call_input.get("tools") if isinstance(call_input, dict) else None
        fields: dict[str, Any] = {
            "cost_usd": self.span_cost.get(provider.span_id),
            "attributes": {"hep": {"operation_name": _LLM}},
        }
        if isinstance(tools, list):
            fields["tool_definitions"] = [
                d.model_copy(deep=True) for d in _tool_list(_canon(tools))
            ]
        output = tags.get(f"{_LLM}.output")
        replies = output.get("replies") if isinstance(output, dict) else None
        if isinstance(replies, list) and replies and isinstance(replies[0], dict):
            reply = replies[0]
            meta: dict[str, Any] = reply["meta"] if isinstance(reply.get("meta"), dict) else {}
            usage: dict[str, Any] = meta["usage"] if isinstance(meta.get("usage"), dict) else {}
            details = usage.get("prompt_tokens_details")
            fields["model"] = meta.get("model") if isinstance(meta.get("model"), str) else None
            fields["output"] = _chat_message(reply)
            fields["token_counts"] = token_counts(
                input_total=usage.get("prompt_tokens"),
                cached_input_tokens=usage.get(
                    "cache_read_input_tokens",
                    details.get("cached_tokens") if isinstance(details, dict) else None,
                ),
                output_tokens=usage.get("completion_tokens"),
                cache_write_tokens=usage.get("cache_write_input_tokens"),
                cache_writes_by_ttl=_cache_writes_by_ttl(usage.get("cache_details")),
                source="hep.usage",
            )
            fields["attributes"] = {
                "hep": {
                    "operation_name": _LLM,
                    "finish_reason": meta.get("finish_reason"),
                    "completion_start_time": meta.get("completion_start_time"),
                }
            }
        # Otherwise the call failed before a reply was recorded.
        return Span(**common, kind=SpanKind.LLM, **fields)

    def tool(self, provider: _HepSpan, common: dict[str, Any]) -> Span:
        tags = provider.tags
        call_id = self.call_id(provider)
        recorded = self.results.get(call_id or "")
        output = tags.get(f"{_TOOL}.output", UNSET)
        failure = (
            output.get("error") if isinstance(output, dict) and set(output) == {"error"} else None
        )
        error = _error(tags) or (None if failure is None else str(failure))
        parent = self.spans.get(provider.parent_span_id or "")
        harness = parent is not None and parent.operation_name == _COMPONENT
        recorded_error = recorded.get("error") if recorded else None
        results = (
            []
            if output is UNSET
            else [
                ToolResult(
                    content=output,
                    is_error=True
                    if error
                    else recorded_error
                    if isinstance(recorded_error, bool)
                    else None,
                )
            ]
        )
        span = Span(
            **common,
            kind=SpanKind.TOOL,
            tool_name=provider.tags.get("haystack.tool.name")
            if isinstance(provider.tags.get("haystack.tool.name"), str)
            else None,
            input=tags.get(f"{_TOOL}.input", UNSET),
            output=output,
            tool_call=ToolCall(
                call_id=call_id,
                result_count=len(results),
                results=results,
                initiator=Initiator.HARNESS if harness else Initiator.MODEL,
            ),
        )
        span.error = error
        span.attributes["hep"] = {
            "operation_name": _TOOL,
            "tool_description": tags.get("haystack.tool.description"),
        }
        return span

    def span(self, provider: _HepSpan) -> Span:
        tags = provider.tags
        op = provider.operation_name
        common: dict[str, Any] = {
            "id": provider.span_id,
            "start_time": provider.start_time,
            "end_time": provider.end_time,
            "error": _error(tags),
        }
        if op == _LLM:
            span = self.llm(provider, common)
        elif op == _TOOL:
            span = self.tool(provider, common)
        else:
            kind = (
                SpanKind.CHAIN if op in {_PIPELINE, _COMPONENT, _AGENT, _STEP} else SpanKind.UNKNOWN
            )
            info: dict[str, JsonValue] = {"operation_name": op}
            for key, label in (
                ("haystack.component.name", "component"),
                ("haystack.component.type", "component_type"),
                ("haystack.agent.max_steps", "max_steps"),
                ("haystack.agent.steps_taken", "steps_taken"),
                ("haystack.agent.exit_conditions", "exit_conditions"),
                (_STEP, "step"),
            ):
                if key in tags:
                    info[label] = tags[key]
            fields: dict[str, Any] = {"attributes": {"hep": info}}
            if op == _PIPELINE and "haystack.pipeline.input_data" in tags:
                fields["input"] = tags["haystack.pipeline.input_data"]
            if op == _COMPONENT and not any(
                # A component that holds the agent or runs tools itself repeats their messages.
                child.operation_name in {_AGENT, _TOOL}
                for child in self.children.get(provider.span_id, [])
            ):
                fields["input"] = tags.get("haystack.component.input", UNSET)
                fields["output"] = tags.get("haystack.component.output", UNSET)
            span = Span(**common, kind=kind, **fields)
        return span


def _normalize_run(run: _HepRun) -> Trace:
    spans = run.haystack_trace.traces
    if not spans:
        raise HepTraceLoadError(f"HEP run {run.query_id} has no spans")
    by_id = {span.span_id: span for span in spans}
    if len(by_id) != len(spans):
        raise HepTraceLoadError(f"Duplicate HEP span ID in run {run.query_id}")
    children: dict[str, list[str]] = {key: [] for key in by_id}
    roots = []
    for key, provider in by_id.items():
        if provider.parent_span_id is None:
            roots.append(key)
        elif provider.parent_span_id not in by_id:
            raise HepTraceLoadError(f"HEP run {run.query_id} is incomplete: missing parent")
        else:
            children[provider.parent_span_id].append(key)

    def order(key: str) -> tuple[datetime, str]:
        return by_id[key].start_time, key

    context = _Run(run)
    ready = [(order(key), key) for key in roots]
    heapq.heapify(ready)
    normalized: dict[str, Span] = {}
    while ready:
        _, key = heapq.heappop(ready)
        span = context.span(by_id[key])
        normalized[key] = span
        if (parent := by_id[key].parent_span_id) is not None:
            normalized[parent].children.append(span)
        for child in children[key]:
            heapq.heappush(ready, (order(child), child))
    if len(normalized) != len(by_id):
        raise HepTraceLoadError(f"HEP run {run.query_id} contains a parent cycle")

    failure = run.haystack_trace.failure
    root_spans = [normalized[key] for key in sorted(roots, key=order)]
    if failure and root_spans and root_spans[0].error is None:
        root_spans[0].error = f"{failure.get('type')}: {failure.get('message')}"

    extra = run.model_extra or {}
    usage = run.token_usage or {}
    feedback = run.feedback
    llm_count = sum(span.operation_name == _LLM for span in spans)
    losses = []
    if llm_count:
        losses.append(
            Loss(
                code="llm_input_messages_omitted",
                detail={
                    "reason": "each LLM span repeats the whole message history; the conversation "
                    "is in the agent's turns. The tool list of each call is kept as tool_definitions",
                    "llm_span_count": llm_count,
                },
            )
        )
    if any(span.operation_name == _AGENT for span in spans):
        losses.append(
            Loss(
                code="agent_and_component_io_omitted",
                detail={"reason": "duplicates the conversation and tool spans"},
            )
        )
    if run.haystack_trace.logs:
        losses.append(Loss(code="logs_omitted", detail={"log_count": len(run.haystack_trace.logs)}))
    session = run.search_session_id or None
    return Trace(
        id=run.query_id,
        session_id=session,
        session_basis="hep.search_session_id" if session else None,
        root_spans=root_spans,
        aggregate=TraceAggregate(
            latency_ms=run.duration_s * 1000
            if run.duration_s is not None and run.duration_s >= 0
            else None,
            cost_usd=_cost(usage.get("cost_total"))
            if usage.get("cost_status") == "priced"
            else None,
            token_counts=token_counts(
                input_total=usage.get("prompt_tokens"),
                cached_input_tokens=usage.get("cache_read_tokens"),
                cache_write_tokens=usage.get("cache_write_tokens"),
                output_tokens=usage.get("completion_tokens"),
                source="hep.token_usage",
            ),
        ),
        evaluator_results={
            "hep/user_feedback": {
                key: feedback[key]
                for key in ("score", "comment", "bookmarked", "created_at")
                if key in feedback
            }
        }
        if feedback
        else {},
        attributes={
            "source_pointer": {"provider": "hep", "trace_id": run.query_id},
            "hep": {
                key: extra[key]
                for key in (
                    "status",
                    "error_category",
                    "partial",
                    "created_at",
                    "client_source_path",
                    "pipeline_id",
                    "pipeline_version_id",
                    "pipeline_version_name",
                    "user_id",
                    "models",
                    "timing",
                )
                if extra.get(key) is not None
            },
        },
        losses=losses,
    )


def _record(run: _HepRun) -> Record:
    """The normalized run plus its recorded conversation: the agent's input and final reply."""
    trace = _normalize_run(run)
    agent = next((s for s in run.haystack_trace.traces if s.operation_name == _AGENT), None)
    if agent is None:
        return Record(trace)  # No agent run: nothing recorded as a conversation.
    messages = _messages(agent.tags.get("haystack.agent.input"))
    reply = next(
        (
            _chat_message(m)
            for m in reversed(_messages(agent.tags.get("haystack.agent.output")))
            if isinstance(m, dict) and m.get("role") == "assistant" and _parts(m, "text")
        ),
        UNSET,
    )
    return Record(
        trace,
        conversation_input={"messages": _conversation(messages)} if messages else UNSET,
        conversation_output=reply,
    )


__all__ = [
    "HEP_DEFAULT_API_URL",
    "HEP_DEFAULT_MAX_TRACES",
    "HepTraceConfig",
    "HepTraceDescription",
    "HepTraceLoadError",
    "HepTraceLoader",
    "validate_hep_selection",
]
