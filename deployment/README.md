# Deploy the async spawn harness on Beaker

The deployment has three parts: a LiteRegistry head and native Podman fleet, one or more model replicas, and a CPU collector. Each replica advertises its own address to the shared head. The collector selects one replica per team. The run TOML controls the backend end to end.

| Run TOML setting | Serving image | Engine scheduling |
| --- | --- | --- |
| `inference_backend = "openai"` | Standard vLLM, default base `vllm/vllm-openai:v0.29.0` | vLLM default |
| `inference_backend = "gvllm"` | gvLLM built at `13b5c0edcce60e66693d8fd6e085eeeec459638c` | `--scheduling-policy group` |

**1. Build the images.** From the repo root, run Docker directly:

```bash
docker build -f deployment/collector.Dockerfile -t tmax-collector .
docker build -f deployment/engine.Dockerfile -t tmax-engine deployment
```

For gvLLM, build the pinned base from the private fork, then use it for the engine image:

```bash
git clone https://github.com/goncalorafaria/gvllm.git /tmp/tmax-gvllm
git -C /tmp/tmax-gvllm checkout --detach 13b5c0edcce60e66693d8fd6e085eeeec459638c
docker build --target vllm-openai -f /tmp/tmax-gvllm/docker/Dockerfile -t tmax-gvllm-base /tmp/tmax-gvllm
docker build --build-arg ENGINE_BASE=tmax-gvllm-base -f deployment/engine.Dockerfile -t tmax-engine deployment
```

**2. Submit the experiments.** The [main README](../README.md#run-on-beaker) shows the direct `beaker experiment create` commands for the [fleet](specs/fleet.json), [optional model engine](specs/engine.json), and [collector](specs/collector.json). The fleet and collector use the same Weka-backed head registry.

For gvLLM, use the gvLLM image in `engine.json`, change its backend argument to `--backend=gvllm`, and use [example-gvllm.toml](../examples/collection/example-gvllm.toml) for collection. Match the engine’s alias and registry to the run TOML. Set the checkpoint, context length, and tool parser for the model you serve.
