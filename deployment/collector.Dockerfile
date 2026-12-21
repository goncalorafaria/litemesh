FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends git build-essential ca-certificates && rm -rf /var/lib/apt/lists/*
WORKDIR /opt/tmax
COPY pyproject.toml PYPI.md README.md ./
COPY litemesh litemesh
COPY examples/agent_search examples/agent_search
COPY examples/vmax examples/vmax
COPY examples/agent_terminal examples/agent_terminal
COPY true-multiagent/src true-multiagent/src
COPY tmax-subagent-async-spawn tmax-subagent-async-spawn
COPY synthetic-data synthetic-data
RUN python -m pip install --no-cache-dir '.[beaker]' \
    && python synthetic-data/collect.py -- --help >/dev/null && mkdir -p /tmp/beaker-result
ENV PYTHONUNBUFFERED=1
ENTRYPOINT ["python", "/opt/tmax/synthetic-data/collect.py"]
