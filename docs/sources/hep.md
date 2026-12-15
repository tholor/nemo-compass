<!-- SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Analyze Haystack Enterprise Platform traces

Connect Compass to a service on the Haystack Enterprise Platform (HEP). A service is a
deployed pipeline, whether you built it in the visual builder or pushed code to it with
the SDK. Compass reads the service's run history through the platform's REST API, so it
needs no extra install and no tracing setup: the platform records every run of a service.

## Connect and run

Install the CLI with [uv](../../README.md#start-here):

```bash
uv tool install nemo-compass
```

[Configure your inference model and key](../model-access.md#choose-a-model),
then add an API key of the HEP workspace to `.env`:

```dotenv
HEP_API_KEY=your-hep-api-key
```

Use the workspace **name** and the service's ID, both visible in the service's URL in the
platform. Save this as `config.yaml`, replacing them and the dates:

```yaml
max_tokens: 16384
trace:
  max_traces: 100
  hep:
    workspace: your-workspace-name
    service_id: your-service-id
    from_timestamp: 2026-11-01T00:00:00Z
    to_timestamp: 2026-11-08T00:00:00Z
```

```bash
compass --config config.yaml
```

Open `insights.yml` if the run produced insights. [Read your results](../results.md)
for help with findings or skipped Compass Signals.

## Select the right conversations

Compass analyzes one service at a time. The API key needs read access to the service and
its search history. Both timestamps are required, must include a
timezone, and define an inclusive start and exclusive end. Choose a window of completed
runs.

`trace.max_traces` defaults to 100 conversations, selected newest first. Runs that share a
`search_session_id` form one conversation, and a run without one stays separate. The limit
counts conversations, so a selected session can contain several runs. Compass lists every run
in the window before it downloads any trace, so a selected session is always complete within
the window. It does not include runs of the session outside it.

The shared conversation merger orders a session's runs by start time and ID, prefixes span
IDs with their run IDs, and puts the original span trees under a conversation agent span. It
joins the recorded conversations and removes the history each request repeats. Original run
metadata stays in `attributes.records`.

## Use an export

Compass can also read runs you exported from the platform, so it needs no HEP credentials.
Each run's export is the response of
`GET /api/v1/workspaces/{workspace}/deployments/{service_id}/traces/{query_id}/export`,
the same JSON a trace's **Export as JSON** action downloads. Save each run as its own
`.json` file, or one run per line in a `.jsonl` file. Then replace the `trace` section with:

```yaml
trace:
  max_traces: 100
  hep_trace_export_file:
    path: exports/hep
```

`path` is one `.json` or `.jsonl` file, or a directory of immediate `.json` and `.jsonl`
files. The loader validates the whole export before it selects anything, then keeps the
`max_traces` newest conversations, ranked by their newest run's `created_at`, as a live load
does. Export every run of a session you want analyzed: a session is only as complete as the
runs in the export. A run repeated in the export, a run without a timezone-aware
`created_at`, or a file that is not a run export stops ingestion. Evidence links point at the
export file and, for `.jsonl`, the line.

## Trace data

The platform exports each run as a Haystack trace. Compass reads agent-based services in full:

- The conversation comes from the agent's input and final reply. Reasoning text is kept
  on the LLM span's output; reasoning signatures are dropped.
- LLM spans carry the model, token counts including cache reads and writes (with TTLs),
  the finish reason and the tool list of the call. Their input messages are omitted
  because each call repeats the whole history; the conversation is in the turns.
- Tool spans carry arguments, raw output and the matched tool-call ID. A tool the service
  runs itself, outside the model's choice, is marked as a harness call. A tool result is an
  error when the span or the recorded result says so, or when the tool returned an
  `{"error": ...}` object. Nothing is inferred from text.
- Costs are recorded when the platform priced the run.
- User feedback on a run is stored in `evaluator_results` as `hep/user_feedback`.
- Failed runs keep their failure on the root span.

Other components load as chain spans with their recorded inputs and outputs.
Components that hold the agent or run tools repeat their children's messages, so their
payloads are omitted and recorded as a loss. Run logs are omitted too.

Compass stops ingestion on missing parents, duplicate span IDs, parent cycles, malformed
responses, an export that belongs to another run, or a repeated pagination cursor.

Trace content is sent to your configured inference provider during analysis.
See [data access](../model-access.md#where-data-goes).

## Connect to another region or deployment

The API origin defaults to `https://api.cloud.deepset.ai` (EU). Set `HEP_API_URL` in
`.env`, or `api_url` under `trace.hep`, for another region or a private deployment. Supply
the origin only. Credentials stay in the environment, never YAML.

```yaml
trace:
  hep:
    api_url: https://api.us.deepset.ai
    workspace: your-workspace-name
    service_id: your-service-id
    from_timestamp: 2026-11-01T00:00:00Z
    to_timestamp: 2026-11-08T00:00:00Z
```
