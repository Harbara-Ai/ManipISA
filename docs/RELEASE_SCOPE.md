# Release scope

The code in this release is based on the supplementary material downloaded from the
paper's submission record on December 1, 2026. All 156 downloaded file contents
matched the local DLS archive. The source implementation is preserved; the release
preparation adds presentation assets and documentation and refreshes checksums.

The paper reports historical evaluation cohorts. Packaging checks and synthetic
tests do not establish that this distribution regenerates every reported result.
The complete task–seed lists, episode-level scoring and usage records, interrupted
attempt/rerun mapping, and table reconstruction pipeline are not included here.

The three benchmark integrations differ. RoboDojo uses an X5 joint-control
interface and damped least-squares IK. RoboCasa uses its Panda OSC backend.
RoboTwin uses its own Runtime and external SAPIEN/cuRobo. Consult each setup guide
for the corresponding environment and dependencies.

A separate two-page implementation PDF found in an earlier local draft was not
part of the submitted supplement and describes a different numerical solver. It
is not included in this release.

The public repository is https://github.com/Harbara-Ai/ManipISA. Project-owned
software uses the MIT License; included third-party material and external
frameworks are identified in `THIRD_PARTY_NOTICES.md`. No arXiv identifier
has been assigned yet.
