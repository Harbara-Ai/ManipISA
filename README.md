<p align="center">
  <img src="assets/hero.svg" width="100%" alt="ManipISA — Lower Cost, Better Actions" />
</p>

<h3 align="center">Lower Cost, Better Actions: ManipISA for Open-Weight Robot Agents</h3>

<p align="center">
  <a href="docs/ManipISA.pdf">Paper (PDF)</a> ·
  <a href="#overview">Overview</a> ·
  <a href="#results">Results</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#citation">Citation</a>
</p>

<p align="center">
  Lei Ye<sup>*</sup> · Xin Li<sup>*</sup> · Annan Wang · Zunhan Wang · Lei Yang · Ziying Song<br>
  Jingyang Hu · Xiaotian Chen · Kehua Yang · Chau Yuen · Jie Xiong · Hongbo Jiang<sup>†</sup>
</p>
<p align="center">
  Hunan University · Nanyang Technological University · University of Science and Technology of China<br>
<sup>*</sup> Equal contribution. <sup>†</sup> Corresponding author.
</p>

## Overview

**ManipISA connects high-level planning to measured robot execution through an explicit action instruction interface.** The planner chooses action targets; the runtime solves motions, monitors execution and checks target attainment. Visual and numerical feedback supports the next decision.

| Explicit action targets | Structured execution | Feedback for replanning |
| :--- | :--- | :--- |
| Express intended position and signed orientation. | Preserve the requested target while solving and executing motion. | Return measured errors and arrival indicators with observations. |

<p align="center">
  <img src="assets/system.png" width="100%" alt="ManipISA system architecture and instruction interface" />
</p>

## Results

**Task performance and cost per success are evaluated together.** CPS is total token API cost across successful and failed episodes, divided by the number of successful episodes.

Reported results with **DeepSeek Flash/high**:

| Simulation benchmark | Success rate | Token API CPS |
| :--- | ---: | ---: |
| RoboDojo | 32.65% | $0.4592 |
| RoboTwin 2.0 | 50.00% | $0.3431 |
| RoboCasa365 | 9.68% | $0.6042 |

These are the paper's reported evaluation cohorts, not a fresh benchmark run of this release. Evaluation coverage and protocols differ across benchmarks; see the paper for their scope and [release notes](docs/RELEASE_SCOPE.md) for the distributed artifacts.

<details>
<summary><strong>View the paper's overview figure</strong></summary>

![Cross-benchmark, cross-model and cost results](assets/results.png)

External reference points use the sources and evaluation scopes identified in the paper; they are not all matched comparisons.

</details>

## Quick start

Use **Python 3.12** for the pinned offline environment. The core runtime supports Python 3.11+, with compatible dependency ranges provided separately.

From the repository root:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-tested.txt .
python -B scripts/run_checks.py
```

On Windows, create the environment with `py -3.12 -m venv .venv` and use `.venv\Scripts\python.exe` for the Python commands.

### Try the offline demo

```bash
python -B scripts/offline_demo.py --out /tmp/manipisa-demo
```

Choose a new output directory. The demo uses a synthetic robot, scene, segmentation response and planner. It does not require a model API, GPU or simulator.

## Benchmarks

| Environment | Setup and execution |
| :--- | :--- |
| RoboDojo | [RoboDojo guide](docs/RUN_ROBODOJO.md) |
| RoboCasa365 | [RoboCasa guide](docs/RUN_ROBOCASA.md) |
| RoboTwin 2.0 | [RoboTwin guide](docs/RUN_ROBOTWIN.md) |

Launchers default to configuration inspection. `--run` starts execution and requires the relevant simulator, model checkpoints and credentials. Python execution of model-generated code should run in an isolated environment; the AST filter is not an operating-system security boundary.

### Ablation configurations

| Group | Configuration |
| :--- | :--- |
| A | Full ManipISA |
| B | Without SAM |
| C | Without tracking stops and settling |
| D | On-demand images |
| E | Without tracking stops; settling retained |
| F | Without settling; tracking stops retained |
| G | Without explicit execution feedback |

The paper reports A–E. F and G are additional implementation configurations, not additional published results. The Full row uses the 10-seed main evaluation; reported ablated variants use 3 seeds.

## Repository layout

```text
src/             Runtime, geometry, control and execution
integrations/    Benchmark-specific bindings
variants/        Ablation configurations
providers/       Model API providers
transport/       Model transport adapters
scripts/         Launchers, offline checks and demo
tests/           Synthetic and interface tests
docs/            Setup guides and release scope
assets/          Project presentation figures
```

## Citation

Read the [paper (PDF)](docs/ManipISA.pdf). The preprint has been submitted to arXiv; its identifier and permanent arXiv link will be added after announcement.

```bibtex
@misc{ye2026manipisa,
  title = {Lower Cost, Better Actions: ManipISA for Open-Weight Robot Agents},
  author = {Ye, Lei and Li, Xin and Wang, Annan and Wang, Zunhan and Yang, Lei and Song, Ziying and Hu, Jingyang and Chen, Xiaotian and Yang, Kehua and Yuen, Chau and Xiong, Jie and Jiang, Hongbo},
  year = {2026},
  url = {https://github.com/Harbara-Ai/ManipISA/blob/main/docs/ManipISA.pdf}
}
```

## License

Project-owned software is released under the [MIT License](LICENSE). External simulators, model weights and third-party materials remain subject to their respective licenses; see [third-party notices](THIRD_PARTY_NOTICES.md).
