# RoboDojo installation and entrypoints

External execution is not covered by the offline validation. Start with `scripts/run_checks.py` for the CPU-only verified path.

Use a separate official RoboDojo checkout and its assets. The supplied local
integration is Windows Python 3.11 / Isaac Sim 5.1 with a Linux or WSL policy
process. It does not assert identical platform behavior for Linux-only benchmark
deployments. Public dependency sources:

* RoboDojo: https://github.com/RoboDojo-Benchmark/RoboDojo
* XPolicyLab: https://github.com/XPolicyLab/XPolicyLab
* SAM3: https://github.com/facebookresearch/sam3

Pin RoboDojo to `266130a3ec41ba9b20b0e5648d2f3542f219c06c` and its XPolicyLab
checkout to `bb9a0b5f5136a74503b679af830bfd0a3a837d5c`. Follow their installation
and asset instructions, including IsaacLab, cuRobo and generated embodiment
paths. Keep tracked evaluator code clean. This archive does not vendor NVIDIA
binaries, official task assets, PyTorch, CUDA or the SAM3 checkpoint.

In the policy environment install `requirements-policy.txt`, a CUDA-compatible
PyTorch, the official SAM3 package, and its checkpoint. The checkpoint path is
mandatory except in condition B. DeepSeek/Astra use a separately installed
Codex executable with the native agent command interface; RoboTwin's Astra
adapter specifically pins version 0.165.0. Hosted API availability is required
and is not checked by offline commands.

## Start the policy, then the simulator

In Linux/WSL, replace the neutral example paths with your installation paths.
Set the selected API key in the environment using your normal secret mechanism.
Do not put its value into these arguments.

```sh
python -B scripts/robodojo_policy.py --run --group A --planner deepseek \
  --task align_blocks --layout 3 --official-root /opt/benchmarks/RoboDojo \
  --codex-bin /opt/bin/codex --sam3-checkpoint /opt/models/sam3.pt \
  --out /opt/runs/policy-one --host 127.0.0.2 --port 43635
```

In Windows PowerShell, using the prepared Isaac Sim interpreter:

```powershell
python -B scripts/robodojo_sim.py --run --task align_blocks --layout 3 `
  --official-root 'C:/benchmarks/RoboDojo' --output 'C:/runs/simulator-one' `
  --host 127.0.0.2 --port 43635 --accept-eula
```

The policy and simulator output directories are different, new directories.
Use matching task/layout/port. `--check-only` instead of `--run` on the simulator
performs preflight only and consumes its new output directory. Choose a different
directory for execution. The registration creates `XPolicyLab/policy/ManipISA`; an existing
different adapter is refused.

WSL and Windows must be able to reach the supplied host/port. Configure your
installation's supported networking mode before running; the package does not
change the firewall. If needed, supply an externally configured reachable host
instead of the example loopback address. A failed connection must not be treated
as a successful episode or trigger an automatic rerun.

For articulated tasks, also pass `--windows-physx-monitor` and
`--windows-physx-capture` naming a regular file to which the parent redirects
merged simulator stdout/stderr. The frozen file-monitor adapter consumes that
same stream. `--isaaclab-source`, `--curobo-source`, `--overlay`, and
`--protocol-deps` support explicitly installed dependencies. The preflight lists
missing modules and assets rather than silently installing into the simulator.

`--planner astra`, `qwen`, or `claude` selects the included model transport.
Environment key names are respectively `OPENAI_API_KEY`, `DASHSCOPE_API_KEY`,
and `ANTHROPIC_API_KEY`; DeepSeek uses `DEEPSEEK_API_KEY`. All groups retain the
5400-second policy wall limit, unlimited Python call count and official native
action cap from `integrations/robodojo/tasks.json`. Group D selects on-demand
images; other conditions use automatic post-motion images.

The official client saves its verdict; model `finish` is not a replacement for
that score. The policy saves the requested model, prompt hash, action ledger and result. To close an idle
policy service after the simulator completes, create its `stop-policy` marker,
for example `touch /opt/runs/policy-one/stop-policy` in Linux. Keep runtime
diagnostics private unless independently anonymized.

The policy options `--gpu-id N --sam-precision auto` select the visible CUDA
device and supported inference precision. No GPU model is hardcoded. Both sides
must use the new ManipISA deploy adapter: its status/wait key is `manipisa`.
