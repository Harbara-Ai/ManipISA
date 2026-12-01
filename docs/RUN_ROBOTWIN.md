# RoboTwin installation and entrypoints

External execution was not run in this delivery. The CPU offline check validates
synthetic interface contracts only; install the official environments for live runs.

Use the official installation and asset instructions:
https://robotwin-platform.github.io/doc/usage/robotwin-install.html

The included integration uses SAPIEN 3.0.3, MPLib 0.2.1, cuRobo 0.7.8 and the
following sources. Install their required CUDA/PyTorch environment separately.

* RoboTwin: `ea8b21121ebb3cd201ff5b3fe361944ac94eda3f`.
* XPolicyLab: `fa431ecd893ee706883e64fe5fe1464ec8cd928d`.
* cuRobo: `d64c4b005459db10c5dd867d8b30a87d5bda9bdb`.
* Official asset revision: `3dc3b798668feb99ac61cc9086d84cbcc3d79186`.

Use the supplied worker in Linux or WSL Ubuntu 22.04. Its local rendering
compatibility path selects SAPIEN's `default` camera shader in place of `rt`;
this is disclosed rather than described as the official ray-traced renderer.
Vulkan and a functioning rendering implementation are required. Rendering and
physics dependencies are not replaced by stub implementations in this package.

After installing the official assets, configure only the installation paths in
the two cuRobo YAML files. Run this in the Linux worker environment:

```sh
python -B integrations/robotwin/portable_assets.py /opt/benchmarks/RoboTwin --install-paths
```

This backs up the previous two files and writes the packaged configuration with
your URDF/collision-sphere paths. All non-path settings are verified against the
packaged canonical hashes; evaluator and other asset files retain byte checks.
This is a dependency installation step, not a robot episode.

For DeepSeek, set `DEEPSEEK_API_KEY` through the environment:

```sh
python -B scripts/robotwin.py --run --task adjust_bottle --seed 100000 \
  --model deepseek-flash --official-root /opt/benchmarks/RoboTwin \
  --worker-python /opt/robotwin/bin/python --output /opt/runs/twin-one
```

The host may also run on Windows. In that case use the Windows-visible
`--official-root` and output path and the WSL-visible worker interpreter. The
launcher translates the benchmark path through `WSLENV`; it does not pass the
DeepSeek credential to the simulator worker.

For Astra, use `--model gpt-6-astra --codex-bin /opt/bin/codex` and an independently
authenticated native agent installation in the policy environment. The adapter
checks `codex-cli 0.165.0` and uses native tools with high reasoning. Authentication
files are neither distributed nor copied by this package. Do not substitute an
unrecorded CLI protocol version without validating the adapter.

This backend retains its own supplied budgets: 128 primitive decisions, 256
model calls, 64 depth queries and 10800 seconds. Native environment steps still
obey the official task cap. These are not the RoboDojo Python-cell budgets.
Defaults and optional explicit overrides are visible in `policy_protocol.py`
and `run-policy.py`. Public RGB-D measurements, two-arm command delivery, task
language, bowl tools and terminal score handling are included in source.

Model decisions are not official task scores. The worker checks the simulator's
success predicate. Budget, raw usage and transport-error records are preserved;
missing usage is not filled with zero in the accounting helpers.
