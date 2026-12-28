# Checking BBEH Mini run identity

Collect one public profile per repetition from the **effective** launcher configuration and request logs. Keep it outside the directory of 46 raw answer records. Keep credentials and private completions out of these profiles. If a value cannot be established, resolve it before scoring. Do not infer a missing value from the opposite side.

The standalone driver reads the pinned Mini rows and calls OpenHands directly. Harbor starts OpenHands on generated tasks and scores the answer file in a separate verifier. Record the standalone runner commit on the original side and the Harbor version or commit on the Harbor side in `driver_revision`. This is the only intentional version difference. Each side must keep its driver fixed for three runs. Both sides must use the same OpenHands version, provider-qualified model, resolved checkpoint and settings.

## Profile format

Record the provider-qualified request name in `model` and the dated checkpoint returned by the gateway in `served_model`. Confirm the latter against the actual responses for each run. If the endpoint only reports an alias, resolve the checkpoint with the provider before using that endpoint for parity. A timeout before the first response can leave that individual receipt without a model response.

This example uses synthetic fixture values. Use a public endpoint label that uniquely identifies the deployment, the exact resolved sampling and budget values, and SHA-256 digests of the system prompt and tool definitions. Hash the UTF-8 prompt as sent and serialize the ordered tool definitions with `json.dumps(tools, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")`. Use null for reasoning effort only when the parameter is unused.

```json
{
  "side": "original",
  "driver_revision": "b9b9bffb09b2ddf018ace62620106161ae214459",
  "agent": "openhands",
  "agent_version": "0.56.0",
  "model": "openai/example-deployment",
  "served_model": "example-checkpoint-2026-12-01",
  "settings": {
    "endpoint": "example-deployment",
    "temperature": 0.0,
    "top_p": 1.0,
    "max_output_tokens": 4096,
    "max_iterations": 100,
    "timeout_sec": 900,
    "native_tool_calling": true,
    "system_prompt_sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
    "tools_sha256": "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
    "working_dir": "/workspace",
    "reasoning_effort": null
  }
}
```

## Independent repetitions

Run the five-task smoke check first. Check the first full pair before launching pairs two and three. Use a fresh output directory for each execution and the same 46 task IDs for each full run. Keep the smoke results separate.

The scorer gets `run_id` from raw receipts. Do not put it in the profile.

- The standalone launcher creates a single UUID4 for the repetition. Every task record must carry that same UUID.
- Harbor 0.29 supplies the UUID in the job's `result.json` under `id`. Each trial's `config.job_id` must match. Trial UUIDs must be distinct. Regrading existing agent output cannot supply an independent run.

Copying or renaming a run preserves its ID. The comparison rejects a repeated ID on either side before computing statistics. Independent runs can produce identical grades. These checks detect accidental reuse. Keep raw records and logs for a separate audit of provenance.

## Attempts and retries

Grade the answer available when the agent stops. A missing answer earns zero. Keep valid agent timeouts, context limits, refusals and other graded agent failures in the denominator. The standalone records use `completed: true` for a recorded attempt with outcome `completed`, `timeout`, `context_limit` or `agent_error`. Harbor must have a valid binary reward from a separate verifier. Infrastructure failures and missing or invalid verifier results block scoring. Retry only infrastructure failures and retain the retry history.

The comparison reports each run's UUID and counts under `executions`. The `scored` count includes all 46 grades. The `reruns` count sums the standalone receipts' `reruns` fields or uses Harbor's `stats.n_retries`. The `attempted` count adds scored trials and recorded reruns. Report any attempts outside those launcher records separately.

## Scoring

From `src/bbeh`, use a fresh output directory for each side. Auditing the [six raw runs](https://github.com/shibo769/adapters/blob/b9b9bffb09b2ddf018ace62620106161ae214459/upstream-parity/audit_pairs.py) checks prompt delivery, agent outcomes and reuse of receipts. Retain those logs. Profiles supply settings absent from individual receipts, including the launcher revision and prompt and tool fingerprints. Scoring cross-checks the recorded model, agent and version for every task, the original prompt digest and execution limits, and Harbor's configured model, agent overrides and timeout. It checks the served checkpoint against original receipts and the `response.model` fields in Harbor's local OpenHands completion logs when present. A profile alone cannot attest to the contents of private logs.

```bash
set -eu
mkdir original harbor
uv run --locked bbeh --split parity --list-ids > ids.json
for i in 1 2 3; do
  uv run --locked python scripts/score_run.py original "raw/$i" --source-dir "$BBEH_SOURCE_DIR" --profile "profiles/original-$i.json" > "original/$i.json"
  uv run --locked python scripts/score_run.py harbor "jobs/$i" --profile "profiles/harbor-$i.json" > "harbor/$i.json"
done
uv run --locked python scripts/compare.py original harbor --manifest ids.json
```

Every score file contains `manifest` and `scores`. The manifest includes the profile, run UUID, rerun count, pinned upstream revision and sorted task IDs. The separate `--manifest` argument is the expected ID list. The comparison requires the pinned 46 IDs, three matching filenames per side, binary grades and compatible metadata across all six files before computing any statistic. Regenerate score files from complete raw receipts. Legacy receipts without execution IDs cannot establish independent repetitions.
