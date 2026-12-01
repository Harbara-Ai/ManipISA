# Third-party materials and dependencies

The root MIT License covers project-owned software. It does not replace the
licenses of included third-party material or externally installed dependencies.

## Included material

- **OpenAI Codex**: `transport/deepseek_codex_catalog.json` contains a Codex CLI
  instruction template within a locally configured model catalog. The catalog
  configuration is local; the embedded upstream instructions remain Apache-2.0
  material. See [license](licenses/Codex-LICENSE.txt) and
  [upstream notice](licenses/Codex-NOTICE.txt).
  Upstream: https://github.com/openai/codex
  License/notice snapshot: `9a8b299471fb645d2c2b6d6191d465bdfe4642e3` (not a claim about the runtime version).
- **RoboTwin**: `integrations/robotwin/asset-configs/curobo_left.yml` and
  `curobo_right.yml` are relocatable configurations for the ALOHA/AgileX asset
  setup. Local paths use `${ROBOTWIN_ROOT}`. See the
  [RoboTwin license](licenses/RoboTwin-LICENSE.txt) and the fixed revisions and
  configuration hashes in `integrations/robotwin/source-manifest.json`.
  Upstream: https://github.com/RoboTwin-Platform/RoboTwin

## External framework integrations

The RoboDojo and XPolicyLab integrations use their evaluation and policy-launch
interfaces; their complete environments, task implementations and model assets
are not redistributed here. Reference revisions are recorded in
`integrations/robodojo/manipisa_robodojo/provenance.py` and
`integrations/robotwin/source-manifest.json`.

- RoboDojo: https://github.com/RoboDojo-Benchmark/RoboDojo —
  [MIT license](licenses/LICENSE-RoboDojo.txt).
- XPolicyLab: https://github.com/XPolicyLab/XPolicyLab —
  [Apache-2.0 license](licenses/LICENSE-XPolicyLab.txt).

SAM 3, RoboCasa, SAPIEN, cuRobo, Isaac Lab and model/API services are separately
installed or accessed dependencies. Consult their upstream licenses and terms.
These credits do not imply upstream endorsement.
