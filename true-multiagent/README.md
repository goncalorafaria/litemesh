# true-multiagent

A fixed team of four agents shares one Podman task container. The [Verifiers environment](src/environment.py) runs the team, and [messaging.py](src/messaging.py) handles messages and waits.

Use the [inference config](../examples/inference.toml) with `tmax-infer`. See the [root README](../README.md) for installation and run commands.
