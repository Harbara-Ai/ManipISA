# ManipISA

Version: 0.2.0. Core runtime requires Python 3.11+; the pinned offline
dependencies require Python 3.12+ and were tested with Python 3.12.14.

Ordered action geometry, execution feedback, a persistent Python agent host,
RGB/SAM perception, and benchmark adapters.

## Install and check

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-tested.txt .
.venv/bin/python -B scripts/run_checks.py
```

On Windows, create the environment with `py -3.12 -m venv .venv` and use
`.venv\Scripts\python.exe` for the remaining commands.

For a Python 3.11 environment, use `requirements-offline.txt` instead of
`requirements-tested.txt` to resolve compatible dependency versions. Keep the
simulator interpreters at the versions specified in the benchmark setup guides.

The offline checks use synthetic fixtures and require no API keys, model weights,
GPU, or simulator installation. They include local loopback communication.
`requirements-tested.txt` pins dependencies; `requirements-offline.txt` lists
supported ranges. `CHECKSUMS.json` records source file hashes.

## Demo

```sh
.venv/bin/python -B scripts/offline_demo.py --out /tmp/manipisa-demo
```

Choose a new output directory. The demo uses a synthetic robot, scene,
segmentation response, and planner.

## Benchmark setup

- [RoboDojo](docs/RUN_ROBODOJO.md)
- [RoboCasa](docs/RUN_ROBOCASA.md)
- [RoboTwin](docs/RUN_ROBOTWIN.md)

Launchers default to inspection; `--run` starts execution. External simulators,
model checkpoints, and API credentials must be configured separately.

## Source layout

- `src/`: runtime, control, geometry, and execution modules.
- `variants/`: B–G execution configurations; A uses `src/`.
- `integrations/`: benchmark bindings.
- `providers/`, `transport/`: model API transports.
- `scripts/`, `tests/`: launchers, checks, and test fixtures.
