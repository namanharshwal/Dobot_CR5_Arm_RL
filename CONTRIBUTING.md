# Contributing & Attribution Guidelines

**Copyright (c) 2026 Ethical Robotics — NAMAN HARSHWAL. All Rights Reserved.**

Thank you for reviewing the **Dobot CR5 Assembly Station Digital Twin & RL** repository by **Ethical Robotics — NAMAN HARSHWAL**.

## Ground Rules

1. **Preserve copyright and third-party notices.**
   - Original files carry `Copyright (c) 2026 Ethical Robotics — NAMAN HARSHWAL. All Rights Reserved.`
   - Upstream vendor files in `DOBOT_6Axis_ROS2_V4/` must retain their original Shenzhen Yuejiang / Dobot headers untouched. Mark modifications with `Modifications Copyright (c) 2026 Ethical Robotics — NAMAN HARSHWAL. Upstream notices preserved.`
2. **Never commit build artifacts or secrets.**
   - Exclude `build/`, `install/`, `log/`, `__pycache__/`, `*.pyc`, `*.bak`, `tb/` event binaries, and any tokens/keys.
3. **Maintain simulation-to-hardware isolation.**
   - Keep `cr5_lab_description/` and `cr5_mujoco_rl/` completely free of real controller IP addresses (`192.168.*`) or TCP socket drivers.
4. **Verify before proposing changes.**
   - Layout edits belong **only** in `cr5_lab_description/config/lab_layout.yaml`, followed by regenerating URDF/SDF/MJCF assets and checking:
     - `gz sdf --check` -> `Valid.`
     - `check_urdf` on `cr5_lab_rviz.urdf`
     - `generate_mjcf.py` FK self-check (`max_err < 0.5 mm` vs `point.json`)
     - `python3 -m py_compile` on modified Python scripts
   - Any RL policy change must report exact evaluation episode counts, success rate, final positional error in mm, tool alignment, and `collision_steps`.
5. **Media hygiene.**
   - Strip EXIF metadata from any added lab photographs and keep individual files well under GitHub's 100 MB limit (use H.264 `yuv420p` + `faststart` for MP4s).

## Code Review & Inquiries

Please open an Issue or Pull Request on [namanharshwal/Dobot_CR5_Arm_RL](https://github.com/namanharshwal/Dobot_CR5_Arm_RL) describing the problem, test evidence, and safety impact.
