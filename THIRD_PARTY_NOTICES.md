# Third-Party Notices

RoboHarness includes vendored simulation assets and relies on third-party open-source packages. Each third-party component remains subject to its original license.

## Vendored Robot and Object Models

The models under `sim/scenes/models/` retain their upstream licenses in their respective directories (see also [sim/scenes/models/README.md](sim/scenes/models/README.md)):

| Asset | Upstream Source | License | Local License File |
|---|---|---|---|
| AgileX PiPER (`sim/scenes/models/agilex_piper/`) | [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) (rev `fb36886`) | MIT License (Copyright (c) 2024 RosenYin) | [LICENSE](sim/scenes/models/agilex_piper/LICENSE) |
| ARX X5 (`sim/scenes/models/arx_x5/`) | Adapted from [RoboDojo](https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo) `ARX.usd` (rev `7289160`) | BSD 3-Clause License (Copyright (c) 2023-2025 ARXrobotics) | [LICENSE](sim/scenes/models/arx_x5/LICENSE) |
| LIBERO Objects (`sim/scenes/models/libero/`) | [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) (rev `8f1084e`) | MIT License (Copyright (c) 2023 Lifelong Robot Learning) | [LICENSE](sim/scenes/models/libero/LICENSE) |

## Python Dependencies

Declared in [requirements.txt](requirements.txt) (installed separately, not vendored in this repository):

| Package | Upstream Source | License |
|---|---|---|
| `mujoco` | [google-deepmind/mujoco](https://github.com/google-deepmind/mujoco) | Apache-2.0 |
| `numpy` | [numpy/numpy](https://github.com/numpy/numpy) | BSD-3-Clause |
| `Pillow` | [python-pillow/Pillow](https://github.com/python-pillow/Pillow) | MIT-CMU |
| `httpx` | [encode/httpx](https://github.com/encode/httpx) | BSD-3-Clause |
| `jsonschema` | [python-jsonschema/jsonschema](https://github.com/python-jsonschema/jsonschema) | MIT |
| `prompt_toolkit` | [prompt-toolkit/python-prompt-toolkit](https://github.com/prompt-toolkit/python-prompt-toolkit) | BSD-3-Clause |
