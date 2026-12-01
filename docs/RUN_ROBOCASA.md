# RoboCasa365 installation and entrypoints

External execution was not run in this delivery. The CPU offline check validates
synthetic interface contracts only; install the official environments for live runs.

Install the official RoboCasa and robosuite checkouts as siblings in a separate
directory. Follow https://robocasa.ai/docs/build/html/introduction/installation.html
for the Python 3.11 environment, editable packages, macros and kitchen assets.
Use these integration pins rather than an unrecorded latest version:

* RoboCasa: `3443cdf3dd20f9ae8ed41adba442059b506891d0` (1.0.1).
* robosuite: `5ce6643f3092639d08f7b0f90ed1c6a84f50552c`.

The simulator Python also needs OpenCV video support. The policy environment
needs `requirements-policy.txt`, CUDA PyTorch, SAM3 with a downloaded checkpoint,
and the native agent executable used by the DeepSeek transport. Install the
benchmark modules into the simulator interpreter; the binding checks their
actual import paths, commits, controller convention and tracked-source drift.

Set `DEEPSEEK_API_KEY` in the launching environment. A Linux installation can run
both processes with explicit interpreters:

```sh
python -B scripts/robocasa_sim.py --run --task PickPlaceCounterToCabinet \
  --seed 0 --split pretrain --benchmark-parent /opt/benchmarks/casa \
  --policy-python /opt/policy/bin/python --codex-bin /opt/bin/codex \
  --sam3-checkpoint /opt/models/sam3.pt --output /opt/runs/casa-one
```

For a Windows simulator and WSL policy, add `--wsl`, use a Windows
`--benchmark-parent` and `--output`, and Linux paths for `--policy-python`,
`--codex-bin` and `--sam3-checkpoint`. The key is forwarded in the environment,
not in the command line. File IPC is local; no public policy server is opened.

The supplied adapter uses the official PandaOmron OSC controller. Public policy
inputs are three RGB views, robot proprioception and camera calibration. The
Gym evaluator retains its own success predicate; the robot API does not expose
it as scene state. The official registry provides 317 task horizons in this
version; the remaining 48 use the official Kitchen constructor's 1000-step
default. That default is not a published task-specific evaluation horizon.

The policy wall budget is 5400 seconds; Python calls are not capped. Results
and videos are written to the new output directory. This entrypoint executes
one explicitly chosen task/seed, not the official multi-episode leaderboard
protocol. Cohort selection is separate from the source distribution.
