FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.11.18 /uv /usr/local/bin/uv
RUN apt-get update && apt-get install -y --no-install-recommends curl git build-essential tmux ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && uv python install 3.13 \
    && uv venv /opt/openhands-venv --python 3.13 \
    && SKIP_VSCODE_BUILD=true uv pip install --python /opt/openhands-venv/bin/python openhands-ai==0.56.0 \
    && mkdir -p /logs/agent/completions /workspace \
    && /opt/openhands-venv/bin/python -m openhands.core.main --version
WORKDIR /workspace
ENV AGENT_ENABLE_PROMPT_EXTENSIONS=false AGENT_ENABLE_BROWSING=false ENABLE_BROWSER=false \
    SANDBOX_ENABLE_AUTO_LINT=true SKIP_DEPENDENCY_CHECK=1 RUN_AS_OPENHANDS=false \
    RUNTIME=local SU_TO_USER=false FILE_STORE=local FILE_STORE_PATH=/logs/agent/ USER=root \
    SAVE_TRAJECTORY_PATH=/logs/agent/openhands.trajectory.json LLM_LOG_COMPLETIONS=true \
    LLM_LOG_COMPLETIONS_FOLDER=/logs/agent/completions/ SANDBOX_VOLUMES=/workspace:/workspace:rw \
    LLM_NATIVE_TOOL_CALLING=true
