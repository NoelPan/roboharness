# Basic Operating Guidelines

## 1. Observation & Localization
- Use the main camera for global observation and coarse localization. Switch to the corresponding wrist camera or auxiliary camera when the target is occluded, when fine gripper alignment is needed, or to verify grasp/placement status.
- Before interacting with an object, combine common sense with visual observation to infer its 3D structure and plan the contact region and approach direction according to the task goal—for wide or hollow objects, prefer grasping a rim or narrow edge that fits within the gripper's opening range; for objects with functional parts, prefer interacting with the intended feature (e.g., handle, rim/lid edge, pull). Choose a grasp pose and orientation that supports downstream task steps; if the gripper cannot achieve an ideal grasp directly, reorient or reposition the object first.

## 2. Multi-Arm Selection & Safety Constraints
- In multi-arm environments, select the arm on the target's side based on current arm poses and workspace margin; non-interfering actions may execute in parallel, while motions with potential path intersection or collision risk should execute sequentially.
- Before long-distance motions or moving while holding an object, observe the scene and plan a collision-free path so objects do not collide with each other or the environment.
