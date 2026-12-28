# BIG-Bench Extra Hard Mini on Harbor

## Overview

Generate one Harbor task per [official BBEH Mini example](https://github.com/google-deepmind/bbeh/tree/80d12ca916b7158f22293fcf3144f4d3d854d4be/bbeh/mini). The adapter covers 460 examples in 23 families. The score is [Mini micro-accuracy](https://github.com/google-deepmind/bbeh/blob/80d12ca916b7158f22293fcf3144f4d3d854d4be/leaderboard.md), the fraction of examples accepted by the upstream evaluator. Each example has weight 1/460.

## What is BBEH?

[BIG-Bench Extra Hard](https://arxiv.org/abs/2502.19187) tests multi-step reasoning in areas such as logic, time arithmetic and language understanding. Mini contains 20 examples per family. The 4,520-example full benchmark is outside this adapter.

## Adapter Features

- Verify the Mini data, evaluator, license and upstream README against SHA-256 digests at revision `80d12ca916b7158f22293fcf3144f4d3d854d4be`. Read a local checkout or download the pinned files.
- Keep the one-based upstream row IDs. Generate all rows, specific IDs or a deterministic sample stratified by family.
- Collect `/workspace/answer.txt` and evaluate it in a separate, offline verifier using the unmodified upstream `evaluate_correctness`. A missing, unreadable or non-UTF-8 answer earns zero. A verifier crash leaves the trial unscored.
- Use Harbor's built-in agents. The [standalone driver](https://github.com/shibo769/bbeh/tree/201a4fbc7de14c5cc11b79df028d1acae6bae614/upstream-parity) runs OpenHands on raw Mini rows outside Harbor for comparison.

## Generated Task Structure

For example, `datasets/bbeh/bbeh-mini-0143/` contains the following files.

| Path | Role |
| --- | --- |
| `instruction.md` | Question, published format instructions and answer location |
| `task.toml` | Task identity, authors, resource limits, network policy and artifact path |
| `environment/Dockerfile` | Python 3.12 environment with working directory `/workspace` |
| `solution/solve.sh`, `solution/target.txt` | Oracle only. Copy the published answer into the expected file |
| `tests/test.sh`, `tests/grade.py`, `tests/evaluate.py`, `tests/target.txt` | Verify the answer outside the agent container and write a binary reward |
| `tests/LICENSE`, `tests/UPSTREAM.md` | Upstream terms, attribution and references |

## Run Evaluation / Harness

Use a Linux Docker host. Run the generation commands below first. From `src/bbeh`, check that the oracle earns 1 on each of the 460 examples and that an agent writing nothing earns 0 on each of the 46 control examples.

```bash
harbor run --yes --env docker --agent oracle --path datasets/bbeh --n-concurrent 6 --max-retries 0
harbor run --yes --env docker --agent nop --path datasets/bbeh-parity --n-concurrent 6 --max-retries 0
```

Inspect the task IDs, exceptions, verifier rewards and captured answers. The oracle exercises delivery and grading by copying references. These controls give no estimate of model accuracy.

## Usage: Create Task Directories

Run these commands from `src/bbeh`. Use fresh output directories for different selections.

```bash
uv run --locked bbeh --output-dir datasets/bbeh
uv run --locked bbeh --split parity --output-dir datasets/bbeh-parity
uv run --locked bbeh --split parity --list-ids
uv run --locked bbeh --task-ids bbeh-mini-0143 --output-dir datasets/example
```

To generate offline, add `--source-dir "$BBEH_SOURCE_DIR"` pointing to a clean checkout at the pinned upstream revision. `--list-ids` works without a checkout or network.

## Comparison with Original Benchmark (Parity)

**Status.** Live model results are pending. The protocol compares OpenHands 0.56.0 on raw upstream examples with the same agent on Harbor 0.29.0. It measures whether the adapter preserves performance under a shared agent setup. The original project provides data and grading code without an OpenHands launcher.

| Agent | Model | Metric | Runs | Dataset Size | Original (mean ± SEM) | Harbor (mean ± SEM) |
| --- | --- | --- | --- | --- | --- | --- |
| OpenHands 0.56.0 | DeepSeek V4.1 Flash | Micro-accuracy | 0 of 3 per side | 46 of 460 | Pending | Pending |

Rank each family's one-based row numbers by the SHA-256 digest of `bbeh-mini-v1:{row}` and take the two lowest. Sort the resulting 46 task IDs. Use the first five for a separate smoke check, then evaluate the 46 IDs three times on each side. Keep smoke trials out of the estimates.

Prepare the [standalone runner](https://github.com/shibo769/bbeh/blob/201a4fbc7de14c5cc11b79df028d1acae6bae614/upstream-parity/README.md) from `src/bbeh` in a fresh shell with Docker, Git, Python 3.11+ and uv. Put the runner and pinned data outside the adapter checkout.

```bash
set -eu
work=$(mktemp -d)
git clone https://github.com/shibo769/bbeh.git "$work/driver"
git -C "$work/driver" checkout --detach 201a4fbc7de14c5cc11b79df028d1acae6bae614
git -C "$work/driver" -c core.autocrlf=false worktree add --detach "$work/source" 80d12ca916b7158f22293fcf3144f4d3d854d4be
export BBEH_SOURCE_DIR="$work/source"
driver="$work/driver/upstream-parity"
docker build -t bbeh-openhands:0.56.0 - < "$driver/Dockerfile"
python3 "$driver/run_mini.py" --source-dir "$BBEH_SOURCE_DIR" --smoke
uv run --locked bbeh --source-dir "$BBEH_SOURCE_DIR" --split parity --limit 5 --output-dir "$work/smoke"
uv run --locked bbeh --source-dir "$BBEH_SOURCE_DIR" --split parity --output-dir "$work/parity"
```

The commands below use **billable inference**. Use an approved DeepSeek V4.1 Flash deployment. Set `LLM_MODEL` to its provider-qualified ID, `LLM_BASE_URL` to its OpenAI-compatible HTTPS base URL, and `LLM_API_KEY` privately on the host. Use fresh `raw/` and `jobs/` directories. Keep secrets, responses and trajectories out of version control.

```bash
run_pair() {
  label=$1
  dataset=$2
  shift 2
  python3 "$driver/run_mini.py" --source-dir "$BBEH_SOURCE_DIR" --run --output-dir "raw/$label" "$@"
  harbor run --yes --env docker --agent openhands --agent-kwarg version=0.56.0 \
    --model "$LLM_MODEL" --api-key-name LLM_API_KEY --base-url "$LLM_BASE_URL" \
    --path "$dataset" --n-concurrent 1 --max-retries 0 --jobs-dir "$PWD/jobs" --job-name "$label"
}
audit_pairs() {
  python3 "$driver/audit_pairs.py" --source-dir "$BBEH_SOURCE_DIR" --model "$LLM_MODEL" "$@"
}
run_pair smoke "$work/smoke" --smoke
audit_pairs --smoke --pair raw/smoke jobs/smoke
```

Before scaling up, inspect the requests and confirm identical prompts, native tools, resolved checkpoint, sampling parameters, token and turn budgets, and a 900-second agent deadline. Stop if they differ. Check the first full pair before running the other two.

```bash
run_pair 1 "$work/parity"
audit_pairs --first-pair --pair raw/1 jobs/1
```

After inspecting the first full pair, complete the remaining runs and check all six sets of receipts together.

```bash
run_pair 2 "$work/parity"
run_pair 3 "$work/parity"
audit_pairs --pair raw/1 jobs/1 --pair raw/2 jobs/2 --pair raw/3 jobs/3
```

Follow [the run profile and scoring instructions](scripts/parity.md) to score each directory and compare results. Report per-run micro-accuracies, means, sample standard errors, observed range overlap, paired mean squared differences and disagreements by task. Retain independent run IDs. Include agent failures with valid grades and report attempted, scored and rerun counts. Only rerun infrastructure failures. Preserve logs for every attempt.

## Notes & Caveats

- The adapter appends the answer-format instruction from [Appendix C](https://arxiv.org/html/2502.19187v2#A3) to each original question. Both launchers then request a UTF-8 file so the verifier can read the final answer. On row 143 the grader accepts `The answer is: (A)` but rejects `(A) 1 and 8`.
- Harbor removes initial blank lines when reading instructions. This affects 13 inputs, including parity row 164. The standalone driver mirrors that normalization. The generated files retain the original input.
- [Linguini](https://github.com/google-deepmind/bbeh/blob/80d12ca916b7158f22293fcf3144f4d3d854d4be/bbeh/benchmark_tasks/bbeh_linguini/README.md) rows 15 and 259 in Mini have identical questions and different targets. Both retain their original references and weights. Neither is in the 46-example sample.
- OpenHands has shell tools. Published BBEH model scores use a different setting. Harbor restricts agent networking and permits the installed agent's inference host. The standalone container has only loopback and a relay to the configured non-streaming chat endpoint. The verifier has no network.
- A three-run comparison on a balanced subset has limited precision. Report disagreements even when score ranges overlap.

## Installation / Prerequisites

Use Python 3.11+, uv, Docker with Compose and Harbor 0.29.0. Generation uses the Python standard library. Install the runner outside the adapter environment. From `src/bbeh`, use the following commands, with `BBEH_SOURCE_DIR` set for the upstream integration tests.

```bash
uv tool install harbor==0.29.0
uv sync --locked
uv run --locked python -m unittest discover -s tests -v
```

## Troubleshooting

- On a checksum mismatch, check the revision and line endings. Point the adapter to the clean pinned worktree.
- If the destination already exists, choose a fresh path. Use `--overwrite` only to regenerate recognized tasks.
- If receipts are missing or the verifier failed, inspect the job and trial logs before scoring. Keep partial attempts separate. Never substitute a zero for a missing verifier result.

## Citation

Mehran Kazemi et al. (2025). [BIG-Bench Extra Hard](https://arxiv.org/abs/2502.19187). See the [original citations and license](https://github.com/google-deepmind/bbeh/blob/80d12ca916b7158f22293fcf3144f4d3d854d4be/README.md#citing-this-work) for the individual task families.

```bibtex
@article{bbeh,
  title={BIG-Bench Extra Hard},
  author={Mehran Kazemi and Bahare Fatemi and Hritik Bansal and John Palowitch and Chrysovalantis Anastasiou and Sanket Vaibhav Mehta and Lalit K. Jain and Virginia Aglietti and Disha Jindal and Peter Chen and Nishanth Dikkala and Gladys Tyen and Xin Liu and Uri Shalit and Silvia Chiappa and Kate Olszewska and Yi Tay and Vinh Q. Tran and Quoc V. Le and Orhan Firat},
  journal={arXiv preprint arXiv:2502.19187},
  year={2025},
}
```

## Authors & Contributions

The BBEH authors created the questions, reference answers and evaluation code. Shi Bo ([@shibo769](https://github.com/shibo769)) contributed the Harbor conversion, standalone launcher, tests and parity checks.
