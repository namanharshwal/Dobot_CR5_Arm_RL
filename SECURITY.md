# Security & Physical Robotics Safety Policy

**Copyright (c) 2026 Ethical Robotics — NAMAN HARSHWAL. All Rights Reserved.**

---

## 1. Physical Dobot CR5 Hardware Safety

This repository controls **real industrial collaborative robot hardware** (Dobot CR5, 5 kg payload, 900 mm reach, 180°/s max joint speed) in addition to MuJoCo, Gazebo Fortress, and RViz2 simulations. Software bugs, miscalibrated tool offsets, or stale robot modes can cause unintended arm motion.

### Mandatory Pre-Flight Checklist (Real Hardware)
1. **Keep the physical Emergency Stop (E-Stop) within arm's reach** at all times and test it before running autonomous scripts.
2. **Isolate the robot network.** Connect the CR5 controller only on a dedicated local Ethernet/VLAN segment (Dobot defaults: `192.168.5.1` wired / `192.168.1.6` wireless; override via `IP_address` env var). **Never** expose dashboard port `29999`, motion/command port `30003`, or real-time feedback port `30004` to the public internet.
3. **Verify TCP/IP mode** on DobotStudio Pro before launching `dobot_bringup_ros2.launch.py`.
4. **Start at conservative speed (`<= 50%`, recommended `10–25%` on first run).** Never deploy raw MuJoCo RL policies directly onto the physical arm without:
   - Offline simulation collision verification (`collision_steps == 0`),
   - Joint-limit, velocity, and workspace-bounds safety wrapping,
   - Supervised slow-speed dry run above table clearance height.
5. **Confirm dual end-effector clearance.** The CR5 carries both a vertical pneumatic gripper (`+165.5 mm` in `Link6 +Z`) and a side-mounted electric screwdriver (`[+98.5, +170.1, +41.2] mm`). Always plan against collision objects published by `cr5_lab_description/scripts/publish_lab_scene.py`.
6. **Simulation-to-hardware isolation.** Neither `cr5_lab_description` nor `cr5_mujoco_rl` contains any `192.168.*` controller addresses or opens sockets to physical hardware.

---

## 2. Credentials, Secrets & Repository Hygiene

- **Never commit** GitHub Personal Access Tokens (`ghp_*`, `github_pat_*`), SSH keys, `.env` files, or network credentials.
- Pass Git credentials transiently using an ephemeral credential helper or OS keyring — never embed tokens in `.git/config` remote URLs.
- All real lab photographs published in `docs/media/real_lab_*.jpg` are EXIF-stripped and cropped to remove extraneous background details.

---

## 3. Supported Versions

| Component | Version / Baseline | Security & Maintenance Status |
| :--- | :--- | :--- |
| `cr5_lab_description` | ROS 2 Humble / Gazebo Fortress 6.18 | Maintained |
| `cr5_mujoco_rl` | MuJoCo 3.17.0 / SB3 2.9.2 / Gymnasium 1.4.0 | Maintained |
| `cr5_py_tasks` / `cr5_cpp_tasks` | ROS 2 Humble / MoveIt 2 | Maintained |
| `DOBOT_6Axis_ROS2_V4` | Forked upstream (English-localized) + 16 functional patches | Tracked against upstream |

---

## 4. Reporting a Vulnerability or Safety Issue

If you discover a security vulnerability, credential leak, or physical safety hazard in this codebase:
1. **Do not** open a public issue containing exploit details or live network traces.
2. Contact **NAMAN HARSHWAL (Ethical Robotics)** privately via GitHub profile (`https://github.com/namanharshwal`) or open a private security advisory in this repository if enabled.
3. Include the affected package/file, reproduction steps in simulation (never against unisolated hardware), and suggested mitigation.
