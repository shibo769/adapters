# BBEH Mini standalone OpenHands runner

This driver reads [the pinned DeepMind files](https://github.com/google-deepmind/bbeh/tree/80d12ca916b7158f22293fcf3144f4d3d854d4be) directly and runs OpenHands 0.56.0 without Harbor. The data release supplies an evaluator but no OpenHands harness. For the Harbor side, see [adapter PR 99](https://github.com/harbor-index/adapters/pull/99) and its reproduction instructions. Keep this directory separate from the adapter checkout.

From the root of this fork, use Python 3.11+, Git and Docker. Prepare a clean worktree for both sides because the adapter also verifies the original README checksum. The following steps need no model account.

```bash
git -c core.autocrlf=false worktree add --detach ../bbeh-pinned 80d12ca916b7158f22293fcf3144f4d3d854d4be
export BBEH_SOURCE_DIR="$(cd ../bbeh-pinned && pwd)"
python3 -m unittest discover -s upstream-parity -v
python3 upstream-parity/run_mini.py --source-dir "$BBEH_SOURCE_DIR" --smoke
docker build -t bbeh-openhands:0.56.0 - < upstream-parity/Dockerfile
python3 upstream-parity/inference_test.py
```

The dry run prints five task IDs and prompt hashes. Omit `--smoke` to check the 46 IDs. The transport test uses a synthetic response. Neither step measures model performance.

## Paired evaluation

The following commands **use billable inference**. Use them only on an approved endpoint, with `LLM_MODEL` (`openai/<gateway-id>` for this transport, including any namespace inside the gateway ID), `LLM_BASE_URL` (OpenAI-compatible HTTPS base URL) and `LLM_API_KEY` supplied privately to the host. The Docker container runs with networking disabled. A local relay forwards non-streaming chat completions for the configured model only. Retain logs privately. Never publish credentials or raw completions.

```bash
python3 upstream-parity/run_mini.py --source-dir "$BBEH_SOURCE_DIR" --smoke --run --output-dir raw/smoke
# Run Harbor on the same five IDs into jobs/smoke before this audit.
python3 upstream-parity/audit_pairs.py --source-dir "$BBEH_SOURCE_DIR" --model "$LLM_MODEL" --smoke --pair raw/smoke jobs/smoke
```

Check the served checkpoint, sampling, tools, user and system prompts, limits, outcomes and costs. Then run one full pair (`--run --output-dir raw/1` without `--smoke`, and Harbor job `1`). Inspect that pair with `python3 upstream-parity/audit_pairs.py --first-pair --source-dir "$BBEH_SOURCE_DIR" --model "$LLM_MODEL" --pair raw/1 jobs/1` before launching pairs 2 and 3. Start each run in a fresh directory. Keep partial receipts. Agent failures with valid grades stay in the sample.

If an infrastructure error interrupts a standalone run, fix the service issue first. Only then repeat the original standalone command with `--resume` and the same `--output-dir`, settings and smoke flag. It preserves the run UUID, skips completed tasks, archives flagged attempts under `incomplete/<task>/<attempt>/` and checks the rerun count against that history. Unclassified interruptions with partial logs require inspection. Do not discard or retry graded agent failures. Account separately for infrastructure attempts outside the two launchers.

```bash
python3 upstream-parity/audit_pairs.py --source-dir "$BBEH_SOURCE_DIR" --model "$LLM_MODEL" \
  --pair raw/1 jobs/1 --pair raw/2 jobs/2 --pair raw/3 jobs/3
```

Follow the [adapter instructions](https://github.com/shibo769/adapters/blob/bbeh-adapter/src/bbeh/README.md#comparison-with-original-benchmark-parity) for the matching Harbor commands, run profiles, scoring and comparison. Use paths to the same raw runs throughout.
