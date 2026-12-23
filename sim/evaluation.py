"""Evaluate expected instance pairs against the final simulated state."""

from itertools import product

import numpy as np

from .geometry import euler_matrix
from .localization import instance_geometry


RED_BOX_TASK = "把红色方块放进青绿色盒子"
EXPECTED_BODIES = {
    RED_BOX_TASK: ("cube_red", "bin_square_teal"),
}


def expected_placements(sim, task):
    names = EXPECTED_BODIES.get(task)
    if names is None:
        return ()
    ids = {sim.model.body(item.body).name: key for key, item in sim.instances.items()}
    return (tuple(ids[name] for name in names),) if all(name in ids for name in names) else ()


def capture_state(sim):
    return {key: sim.data.xpos[item.body].copy() for key, item in sim.instances.items()}


def evaluate(sim, expected=(), initial_positions=None):
    checks, selected = [], set()
    for target_id, destination_id in expected:
        selected.add(target_id)
        target, destination = sim.instances[target_id], sim.instances[destination_id]
        obj = instance_geometry(sim.model, sim.data, target)
        dest = instance_geometry(sim.model, sim.data, destination)
        if not obj or not dest or "size_local_m" not in obj or target.free_address is None:
            checks.append({"target_id": target_id, "destination_id": destination_id, "truth_success": False})
            continue
        half = np.asarray(obj["size_local_m"]) / 2
        local = np.array(list(product(*[[-v, v] for v in half])))
        corners = local @ euler_matrix(obj["euler_deg"]).T + obj["position_m"]
        relative = (corners - dest["position_m"]) @ euler_matrix(dest["euler_deg"])
        if "inner_diameter_m" in dest:
            inside = np.all(np.linalg.norm(relative[:, :2], axis=1) < dest["inner_diameter_m"] / 2)
        else:
            inside = np.all(np.abs(relative[:, :2]) < np.asarray(dest["inner_size_local_m"]) / 2)
        on_floor = abs(relative[:, 2].min()) < 0.003
        below_rim = float(corners[:, 2].max()) < dest["rim_z_m"]
        dof = sim.model.jnt_dofadr[sim.model.body_jntadr[target.body]]
        linear = float(np.linalg.norm(sim.data.qvel[dof:dof + 3]))
        angular = float(np.linalg.norm(sim.data.qvel[dof + 3:dof + 6]))
        checks.append({"target_id": target_id, "destination_id": destination_id,
                       "inside": bool(inside and below_rim), "on_floor": bool(on_floor),
                       "linear_speed_m_s": linear, "angular_speed_rad_s": angular,
                       "truth_success": bool(inside and on_floor and below_rim and linear < 0.01 and angular < 0.1)})
    disturbances = []
    for key, old in (initial_positions or {}).items():
        item = sim.instances[key]
        displacement = float(np.linalg.norm(sim.data.xpos[item.body] - old))
        if key not in selected and displacement > 0.005:
            disturbances.append({"id": key, "displacement_m": displacement})
    success = (all(item["truth_success"] for item in checks) and not disturbances
               and not sim.forbidden_contacts and not np.any(sim.data.warning.number))
    return {"truth_success": bool(success) if checks else None, "placements": checks,
            "untargeted_object_disturbances": disturbances, "forbidden_robot_contacts": list(sim.forbidden_contacts),
            "physics_warning_counts": sim.data.warning.number.tolist()}
