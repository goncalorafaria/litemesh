ARG ENGINE_BASE=vllm/vllm-openai:v0.29.0
FROM ${ENGINE_BASE}
USER root
# Run registration in isolation so its dependencies cannot change the CUDA engine.
RUN python3 -m venv /opt/registry && /opt/registry/bin/pip install --no-cache-dir \
    'literegistry>=1.0.66,<2'
COPY serve.py engine_args.py /opt/tmax/
RUN /opt/registry/bin/python /opt/tmax/serve.py -- --help >/dev/null && command -v vllm
ENTRYPOINT ["/opt/registry/bin/python", "/opt/tmax/serve.py", "start"]
