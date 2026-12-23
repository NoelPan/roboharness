# MuJoCo models

Vendored from [google-deepmind/mujoco_menagerie](https://github.com/google-deepmind/mujoco_menagerie), revision `79a68d43c43bf2a2b281495be4c0fe7759506db2`.

- `agilex_piper/` contains the PiPER arm and its parallel gripper. The vendored MJCF adds a wrist camera and a grasp TCP under `link6` and names the finger collision pads for contact feedback. [Menagerie revision `fb36886`](https://github.com/google-deepmind/mujoco_menagerie/tree/fb36886b3023db08c198264e1e9956ab202c3e3b/agilex_piper) · [MIT license](agilex_piper/LICENSE).

- `arx_x5/x5.xml` is the MuJoCo adaptation of [RoboDojo's ARX.usd at asset revision `7289160`](https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo/blob/7289160/Assets/Robots/x5/ARX.usd). It uses the USD link meshes, joint frames, limits, and moving-link inertias. The MJCF adds MuJoCo position actuators, a grasp TCP, box approximations of the finger contact surfaces, and a wrist camera aimed toward the TCP. The camera housing is approximated by a box.

See the repository `LICENSE` and per-model README files for upstream attribution and model details.

The local simulation sets a **2 kg object payload per arm**. X5/Piper grippers use a 50 N actuator limit, closure preload, and stiff synchronized finger/contact constraints. Arm and held-object gravity are compensated through the torque-limited joint actuators; objects retain free joints and gravity. This is a simulation configuration, not a new hardware rating. Tests and hardware/source distinctions are documented in [robot_payload.md](../../../docs/robot_payload.md).

## LIBERO objects

`libero/` contains 26 user-selected upstream XML models and their required meshes and textures, pinned to LIBERO revision `8f1084e3132a39270c3a13ebe37270a43ece2a01`. `libero/mjcf/` provides 26 native MuJoCo attachment models: 19 movable objects and 7 fixed fixtures/components. The [remaining model inventory](libero/README.md#剩余模型明细) lists each original display number, name, mobility, collision bounds, model mass, internal joints, and original/native XML paths. The shared tabletop scene uses LIBERO's original wood texture with a darker local tint and reduced specular highlights. The [selection record](libero/selection.json) documents 55 user-requested removals. See the [usage and verification](libero/README.md), [import manifest](libero/manifest.json), and [upstream MIT license](libero/LICENSE).

The local [mass profile](libero/mass_profile.json) assigns estimated masses to 19 movable models and three handles and scales their inertias without changing geometry or centers of mass. Upstream source files are preserved; original mass estimates are retained as `upstream_mass_kg` in attachment metadata.
