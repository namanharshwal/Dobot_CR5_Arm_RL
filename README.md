<div align="center">

<img src="docs/media/logo_banner.png" alt="Ethical Robotics — Dobot CR5 Assembly Station RL Digital Twin Banner" width="100%" />

# Dobot CR5 Assembly Station — Digital Twin, ROS 2 & MuJoCo RL

### *Calibrated NIMS University Assembly Cell • Authentic Color Restoration • Autonomous MoveIt 2 Execution • 12/12 Full-Cycle PPO Reinforcement Learning*

**Engineered & Architected by NAMAN HARSHWAL — Ethical Robotics**

[![Author](https://img.shields.io/badge/Author-NAMAN%20HARSHWAL-0B2545?style=for-the-badge)](https://github.com/namanharshwal)
[![Org](https://img.shields.io/badge/Organization-Ethical%20Robotics-184E9E?style=for-the-badge)](https://github.com/namanharshwal/Dobot_CR5_Arm_RL)
[![ROS 2](https://img.shields.io/badge/ROS%202-Humble-22314E?style=for-the-badge&logo=ros)](https://docs.ros.org/en/humble/)
[![MuJoCo](https://img.shields.io/badge/MuJoCo-3.17.0-0066CC?style=for-the-badge)](https://mujoco.org/)
[![Gazebo](https://img.shields.io/badge/Gazebo-Fortress%206.18-F5821F?style=for-the-badge)](https://gazebosim.org/)
[![PPO](https://img.shields.io/badge/RL-PPO%20(SB3%202.9.2)-16A34A?style=for-the-badge)](https://stable-baselines3.readthedocs.io/)
[![FK Accuracy](https://img.shields.io/badge/FK%20Verified-0.06%20mm-10B981?style=for-the-badge)](#3-dual-end-effector-calibration--fk-verification)
[![License](https://img.shields.io/badge/Copyright-2026%20All%20Rights%20Reserved-334155?style=for-the-badge)](LICENSE)

> **Real-world industrial cobot cell → sub-millimeter calibrated 3D digital twin (RViz2, Gazebo Fortress, MuJoCo) → reward-shaped PPO policies completing 18/18 station reaches (`10.69 mm` mean error, `0` collisions) and 12/12 end-to-end Assembly cycles.**

</div>

---

## Table of Contents

1. [Executive Summary & Highlights](#1-executive-summary--highlights)
2. [System Architecture](#2-system-architecture)
3. [Dual End-Effector Calibration & FK Verification](#3-dual-end-effector-calibration--fk-verification)
4. [Complete Hardware & Simulation Specifications](#4-complete-hardware--simulation-specifications)
5. [Real Hardware vs. Calibrated Digital Twin](#5-real-hardware-vs-calibrated-digital-twin)
6. [Animated Demonstrations & Full Video Showcase](#6-animated-demonstrations--full-video-showcase)
7. [MuJoCo Reinforcement Learning Pipeline & Exact Results](#7-mujoco-reinforcement-learning-pipeline--exact-results)
8. [Authentic Factory Color Restoration Engineering](#8-authentic-factory-color-restoration-engineering)
9. [Real Hardware Bringup, Fixes & Program Execution Summary](#9-real-hardware-bringup-fixes--program-execution-summary)
10. [Comprehensive Step-by-Step Setup & Operations Guide](#10-comprehensive-step-by-step-setup--operations-guide)
11. [Troubleshooting Reference](#11-troubleshooting-reference)
12. [Repository Structure](#12-repository-structure)
13. [Safety, Security & Legal Attribution](#13-safety-security--legal-attribution)

---

## 1. Executive Summary & Highlights

This repository contains the complete, end-to-end robotics engineering stack built by **Ethical Robotics — NAMAN HARSHWAL** for the **NIMS University Dobot CR5 Smart-Factory Assembly Station**:

- **Real Hardware Commissioning & ROS 2 V4 Fixes** (`DOBOT_6Axis_ROS2_V4`, 16 targeted Ethical Robotics patches preserving all upstream notices): fixed TCP/IP framing, `DOExecute`, `ResetRobot`, auto-IP discovery (auto-IP via `IP_address` env / `192.168.5.1` default), MoveIt 2 joint limits, and trajectory execution against the physical CR5 controller.
- **Autonomous C++ & Python Task Execution** (`cr5_cpp_tasks`, `cr5_py_tasks`): parses native DobotStudio Pro projects (`dobot_projects/Assembly/point.json` + `src0.lua`) and drives MoveIt 2 at safe `≤ 50%` speed scaling with explicit safety checks.
- **Single-Source-of-Truth Calibrated 3D Digital Twin** (`cr5_lab_description`): reconstructed from real lab photos, videos, and `point.json` FK across **RViz2**, **Gazebo Fortress (`gz sim` 6.18)**, and **MuJoCo 3.17.0** — including the 80/20 aluminum cabinet, internal white controller box, pneumatic FRL regulator, NIMS banner, 3-tier tower light, yellow/red E-stop, optical sensor counter box, automatic screw feeder, dual machined aluminum jigs (`TAPPE_JIG`, `SCREW_JIG`), conveyor pallet stand, AMR dock, and lab posters.
- **Sub-Millimeter Dual End-Effector Calibration**: exact FK alignment of both the vertical pneumatic gripper (`T1 = [0.0, 0.0, +165.5] mm`) and the side-mounted electric screwdriver (`[+98.5, +170.1, +41.2] mm`) against 9 taught real-world `point.json` poses (`max_err = 0.06 mm`).
- **Authentic Factory Color Restoration**: pure-NumPy exact planar triangle clipping splits the monochrome Dobot STL meshes into factory blue, anodized grey, white shell, black Velcro straps, green LED ring, silver flange, and dark bezels — with `0.80×` RGB compensation in Gazebo URDF to neutralize `libsdformat`'s `1.25×` brightness scaling.
- **MuJoCo PPO Reinforcement Learning** (`cr5_mujoco_rl`): trains **three PPO policies** (`assembly_reach`, `pick_place`, `unload_pallet`) with cliff-free reward engineering, achieving:
  - **`18/18` (`100.0%`)** on `assembly_reach` (`10.69 mm` mean error, `10.79 mm` median error, `tool_align = 0.929–0.994`, `0` collisions)
  - **`12/12` (`100.0%`)** on the complete end-to-end `Assembly` cycle (`PART_1 → TAPPE_JIG`, `PART_2 → SCREW_JIG`, `STACK`, `4× SCREW PICK/FASTEN`, `UNLOAD → CONVEYOR`, return to `P1 HOME`)
  - **Live ROS 2 / Gazebo Replay Bridge**: streams trained MuJoCo PPO trajectories cleanly into RViz2 and `ign_ros2_control` Gazebo Fortress.
- **Strict Hardware Safety Isolation**: zero `192.168.*` controller references or network sockets inside `cr5_lab_description` or `cr5_mujoco_rl`.

---

## 2. System Architecture

```mermaid
flowchart LR
    subgraph REAL["Physical NIMS Lab Cell"]
        CR5["Dobot CR5 Arm\n5 kg | 900 mm | ±0.02 mm"]
        DSP["DobotStudio Pro\npoint.json + src0.lua"]
        MEDIA["Lab Photos & Videos\nCalibration Reference"]
    end

    subgraph ROS2["ROS 2 Humble Control Stack"]
        BRINGUP["DOBOT_6Axis_ROS2_V4\n(16 Ethical Robotics Patches)"]
        TASKS["cr5_py_tasks / cr5_cpp_tasks\nMoveIt 2 (≤50% Speed)"]
        SCENE["publish_lab_scene.py\nCollision Obstacles"]
    end

    subgraph SSOT["Single Source of Truth"]
        YAML["cr5_lab_description/\nconfig/lab_layout.yaml"]
        PAINT["paint_cr5_meshes.py\nExact Planar STL Clipper"]
        TEX["generate_textures.py\n6 Procedural PBR PNGs"]
    end

    subgraph SIM["Calibrated 3D Digital Twins"]
        RVIZ["RViz2 Viewer\ncr5_lab_rviz.urdf"]
        GZ["Gazebo Fortress 6.18\ncr5_lab_gz.urdf + 0.80× RGB"]
        MJ["MuJoCo 3.17.0\ncr5_assembly_lab.xml\nFK max_err = 0.06 mm"]
    end

    subgraph RL["PPO Reinforcement Learning (SB3 2.9.2)"]
        REACH["assembly_reach PPO\n480k steps | 18/18 (100%)"]
        PP["pick_place PPO\n800k + 360k fine-tune"]
        UNLOAD["unload_pallet PPO\n320k cliff-free carry"]
        ORCH["run_assembly_rl_mujoco.py\n12/12 Full Cycle"]
        REPLAY["replay_in_ros2.py\nLive RViz2 / Gazebo Replay"]
    end

    DSP -->|"TCP/IP 192.168.5.1"| BRINGUP
    BRINGUP --> CR5
    TASKS --> BRINGUP
    DSP -->|"Measured FK Targets"| YAML
    MEDIA -->|"Visual Dimensions"| YAML
    YAML --> RVIZ
    YAML --> GZ
    YAML --> MJ
    YAML --> SCENE
    PAINT --> RVIZ
    PAINT --> GZ
    PAINT --> MJ
    TEX --> GZ
    TEX --> MJ
    SCENE --> TASKS
    MJ --> REACH
    MJ --> PP
    MJ --> UNLOAD
    REACH --> ORCH
    PP --> ORCH
    UNLOAD --> ORCH
    ORCH --> REPLAY
    REPLAY --> RVIZ
    REPLAY --> GZ
```

---

## 3. Dual End-Effector Calibration & FK Verification

The real CR5 carries **two simultaneously mounted tools** on `Link6`. Both TCP offsets were solved from the FK of real taught poses in [`dobot_projects/Assembly/point.json`](dobot_projects/Assembly/point.json) and verified in [`cr5_mujoco_rl/generate_mjcf.py`](cr5_mujoco_rl/generate_mjcf.py) against all 9 assembly stations with **`max_err = 0.06 mm`**:

| Parameter | Calibrated Value | Source Tag |
| :--- | :--- | :--- |
| **Vertical Pneumatic Gripper TCP (`T1`)** in `Link6` | `[0.0000, 0.0000, +0.1655] m` | `[measured:point.json]` |
| **Electric Screwdriver Bit Tip TCP** in `Link6` | `[+0.0985, +0.1701, +0.0412] m` | `[measured:point.json]` |
| **Screwdriver Axis Unit Vector** in `Link6` | `[+0.459, +0.889, 0.000]` (~`27.3°`, matching `ry = 27.83°`) | `[measured:point.json]` |
| **World Origin** | Lab floor directly beneath `base_link` (`base_link Z = +0.880 m`) | `[estimated:photos]` |
| **MUJOCO vs. `point.json` FK Self-Check (9 stations)** | **`max_err = 0.06 mm`** | **Verified** |

### Calibrated Assembly Station Coordinates (relative to `base_link` XY, tabletop `Z_rel = 0.000 m`)

| Station / Fixture | X (m) | Y (m) | Z_rel (m) | Source |
| :--- | :---: | :---: | :---: | :--- |
| **`TAPPE_JIG`** (left machined aluminum jig) | `-0.4363` | `-0.2287` | `0.062` (body) / `0.078` (part top) | `[measured:point.json]` |
| **`SCREW_JIG`** (right machined aluminum jig) | `-0.2800` | `-0.2217` | `0.062` (body) / `0.078` (part top) | `[measured:point.json]` |
| **`SCREW_1`** (`P60`) | `-0.4716` | `-0.2285` | `0.078` | `[measured:point.json]` |
| **`SCREW_2`** (`P62`) | `-0.4007` | `-0.2291` | `0.078` | `[measured:point.json]` |
| **`SCREW_3`** (`P64`) | `-0.4364` | `-0.1943` | `0.078` | `[measured:point.json]` |
| **`SCREW_4`** (`P66`) | `-0.4366` | `-0.2631` | `0.078` | `[measured:point.json]` |
| **`SCREW_PICK`** (feeder chute, `P57`) | `-0.6555` | `+0.0924` | `0.0815` | `[measured:point.json]` |
| **`PART_1`** (conveyor pallet 1, `P4`) | `+0.6038` | `-0.4152` | `0.098` (disk top) / `0.108` (pick tip) | `[measured:point.json]` |
| **`PART_2`** (conveyor pallet 2, `P29`) | `+0.6041` | `-0.2860` | `0.098` (disk top) | `[measured:point.json]` |

Home Pose `P1` (`deg`): `[-6.2369, -23.6422, 108.6477, 5.2594, -92.7449, 197.5933]`  
Safety Pose (`deg`): `[70.5858, -43.3794, 117.1269, 13.1541, -90.5853, 275.7273]`

---

## 4. Complete Hardware & Simulation Specifications

### 4.1 Dobot CR5 Real Hardware Specifications

| Specification | Value | Notes |
| :--- | :--- | :--- |
| **Model** | Dobot CR5 (6-Axis Collaborative Robot) | Factory color-matched |
| **Rated Payload** | `5 kg` | Datasheet |
| **Maximum Reach** | `900 mm` (`0.900 m`) | Datasheet |
| **Pose Repeatability** | `±0.02 mm` (`0.00002 m`) | Datasheet |
| **Max Joint Speed** | `180°/s` (`3.1415 rad/s`) on all 6 axes | Datasheet + `cr5_lab_rviz.urdf` |
| **Robot Weight** | `25 kg` | Datasheet |
| **IP Rating / Power** | `IP54` • `48 V DC / 150 W` | Datasheet |
| **Communication** | TCP/IP (Dashboard `29999`, Motion `30003`, RT Feedback `30004`), Modbus, DI/DO | Default: `192.168.5.1` wired / `192.168.1.6` wireless (`IP_address` env override) |
| **Operating System / SDK** | Ubuntu 22.04 • ROS 2 Humble • `DOBOT_6Axis_ROS2_V4` | Patched (16 files) |

### 4.2 Per-Joint Kinematic & Dynamic Limits (`cr5_lab_rviz.urdf` / `lab_layout.yaml`)

| Joint | Lower Limit (rad / deg) | Upper Limit (rad / deg) | Max Velocity | Effort Limit (Nm) |
| :--- | :---: | :---: | :---: | :---: |
| `joint1` | `-6.28` / `−360°` | `+6.28` / `+360°` | `3.1415 rad/s` (`180°/s`) | `150.0 Nm` *(est.)* |
| `joint2` | `-2.0943` / `−120°` | `+1.5707` / `+90°` | `3.1415 rad/s` (`180°/s`) | `150.0 Nm` *(est.)* |
| `joint3` | `-2.792` / `−160°` | `+2.792` / `+160°` | `3.1415 rad/s` (`180°/s`) | `120.0 Nm` *(est.)* |
| `joint4` | `-6.28` / `−360°` | `+6.28` / `+360°` | `3.1415 rad/s` (`180°/s`) | `40.0 Nm` *(est.)* |
| `joint5` | `-6.28` / `−360°` | `+6.28` / `+360°` | `3.1415 rad/s` (`180°/s`) | `40.0 Nm` *(est.)* |
| `joint6` | `-6.28` / `−360°` | `+6.28` / `+360°` | `3.1415 rad/s` (`180°/s`) | `40.0 Nm` *(est.)* |

> **Honest Spec Caveat:** Dobot's public CR5 datasheet omits per-axis rated torque in `Nm`. Values `[150, 150, 120, 40, 40, 40] Nm` are `[estimated]` class-typical 5 kg / 900 mm cobot actuator limits used exclusively for physics simulation stability.

### 4.3 Lab Bench & Workcell Dimensions (`cr5_lab_description/config/lab_layout.yaml`)

| Cell Component | Dimensions / Position (world frame) | Source Tag |
| :--- | :--- | :--- |
| **Main Assembly Cabinet** | `1.100 × 0.720 × 0.880 m` (`X: -0.820..0.280`, `Y: -0.420..0.300`, `40×40 mm` extrusion, `0.04 m` feet) | `[estimated:photos]` |
| **Internal CR5 Controller Box** | `[0.24, 0.44, 0.42] m` centered at `[0.01, -0.05, 0.29]` | `[estimated:photos]` |
| **Pneumatic FRL Regulator** | `[0.075, 0.18, 0.19] m` at `[0.325, -0.10, 0.23]` | `[estimated:photos]` |
| **Conveyor Pallet Stand** | `0.328 × 0.720 m` (`X: 0.440..0.768`, `Y: -0.560..0.160`, pallet top `Z = 0.962 m`, disk top `Z = 0.978 m`) | `[estimated:photos]` |
| **Workpiece `tappe_part`** | Ø`92 mm` (`r = 0.046 m`), `h = 0.020 m`, `0.25 kg` on `PART_1` (`[0.6038, -0.4152, 0.988]`) | `[estimated:photos]` + `[measured]` |
| **Workpiece `screw_part`** | Ø`88 mm` (`r = 0.044 m`), `h = 0.018 m`, `0.22 kg` on `PART_2` (`[0.6041, -0.2860, 0.987]`) | `[estimated:photos]` + `[measured]` |
| **Stack Light / E-Stop / Sensor Box** | Tower `[-0.735, -0.345]`, E-stop `[0.185, -0.355]`, Sensor `[-0.365, 0.105]` | `[estimated:photos]` |
| **Screw Feeder Unit** | Base `[-0.665, 0.175]`, chute tip `[-0.6555, +0.0924, +0.0815]` (rel.) | `[measured]` + `[estimated]` |
| **AMR Docking Bracket** | `[0.42, 0.28, 0.34] m` at `[0.76, -0.78]` | `[estimated:photos]` |
| **Procedural PBR Textures (6)** | `assembly_station_banner.png`, `cr5_poster_wall.png`, `lab_floor_tile.png`, `sensor_display.png`, `hazard_tape.png`, `table_black.png` | Generated |

### 4.4 Simulation & ML Software Stack

| Layer | Package / Version | Details |
| :--- | :--- | :--- |
| **Physics (RL)** | `mujoco 3.17.0` | `cr5_assembly_lab.xml` (`nq = 22`, `nv = 20`, `nu = 8`, `inertia="shell"` on visual sub-meshes, 2 switchable `<weld>` grasp constraints, 4 mocap `fastened_screw_1..4`) |
| **Physics (ROS 2)** | Gazebo Fortress (`gz sim` 6.18) + `ign_ros2_control` | `assembly_lab.sdf` (`108` static lab primitives + `tappe_part`, `screw_part`), `cr5_group_controller` active |
| **Visualization** | RViz2 + MoveIt 2 | `cr5_lab_rviz.urdf`, `cr5_lab.rviz`, `cr5_lab_gz.rviz` |
| **RL Framework** | `gymnasium 1.4.0` • `stable-baselines3 2.9.2` • `torch 2.12.1+cu130` • `tensorboard 2.22.0` | CUDA-enabled PPO training |

---

## 5. Real Hardware vs. Calibrated Digital Twin

### Side-by-Side: Complete Assembly Station
![Real NIMS Assembly Station vs Calibrated Digital Twin](docs/media/sim_vs_real_comparison.png)

### Live MuJoCo Real-Time Robot Vitals & Telemetry Console

Every live simulation (`--live`) renders native 4-corner OpenGL telemetry panels (`set_texts`), and every recorded evaluation (`--record`) composites a `1620×720` widescreen **Ethical Robotics — DOBOT CR5 VITALS** console displaying: active cycle/stage & PPO policy, active dual tool (`GRIPPER T1` / `SCREWDRIVER`), grasp lock & collision counters, live position error (`mm`) + scrolling error trace sparkline, tool alignment (`cos θ`), TCP speed (`mm/s`), live & target Cartesian XYZ (`m`), fastened-screw LED strip (`S1–S4`), per-joint `J1–J6` angle/velocity/torque (est.) with utilization bars, contact count (`ncon`), peak/sum `|τ|`, sim time, and `FK 0.06 mm` verification badge.

![MuJoCo Real-Time Robot Vitals & Telemetry Console](docs/media/mujoco_vitals_dashboard.png)

### Live All-Three-Simulator Parity (Official NIMS University Logo + Authentic Factory Colors)

| Gazebo Fortress (`gz sim` 6.18) | RViz2 (Per-Zone Color Links + Textured Quads) | Live MuJoCo 3.17.0 GUI (PPO Cycle) |
| :---: | :---: | :---: |
| ![Gazebo Fortress Digital Twin](docs/media/gazebo_lab_view.png) | ![RViz2 Digital Twin](docs/media/rviz2_lab_view.png) | ![Live MuJoCo Interactive Viewer](docs/media/mujoco_live_gui.png) |

### Side-by-Side: Dual End-Effector Close-Up (`FK max_err = 0.06 mm`)
![Real Dual End-Effector vs Digital Twin Close-Up](docs/media/dual_eef_calibration.png)

### Real Lab Reference Photos *(EXIF-stripped & cleanly cropped)*

| Front View | Side View | Overhead Bench View |
| :---: | :---: | :---: |
| ![Real Lab Front](docs/media/real_lab_front.jpg) | ![Real Lab Side](docs/media/real_lab_side.jpg) | ![Real Lab Top](docs/media/real_lab_top.jpg) |

### Multi-Angle MuJoCo 3D Digital Twin Renders

| Overview | Front | Top-Down |
| :---: | :---: | :---: |
| ![MuJoCo Overview](docs/media/mujoco_overview.png) | ![MuJoCo Front](docs/media/mujoco_front.png) | ![MuJoCo Top Down](docs/media/mujoco_top_down.png) |

| Side Conveyor View | Dual EEF Close-Up |
| :---: | :---: |
| ![MuJoCo Side Conveyor](docs/media/mujoco_side_conveyor.png) | ![MuJoCo EEF Closeup](docs/media/mujoco_eef_closeup.png) |

---

## 6. Animated Demonstrations & Full Video Showcase

### 6.1 Animated GIF Previews (Auto-Playing on GitHub)

#### Complete 12/12 Autonomous Assembly RL Cycle (MuJoCo PPO)
![Full 12/12 Assembly RL Cycle GIF](docs/media/full_assembly_rl.gif)

#### 9-Station Precision Reach RL Evaluation (18/18, `10.69 mm`, `0` Collisions)
![Assembly Reach RL GIF](docs/media/assembly_reach_rl.gif)

#### Full Real Physical Dobot CR5 Assembly Cycle (143 s Real Hardware — Timelapse GIF)
![Full Real Robot Assembly Cycle GIF](docs/media/real_assembly_full_cycle.gif)

#### Real Physical Dobot CR5 Dual End-Effector Close-Up (NIMS Lab)
![Real CR5 Arm Demo GIF](docs/media/real_arm_demo.gif)

### 6.2 Web-Playable H.264 MP4 Video Demonstrations

GitHub renders these optimized H.264 (`yuv420p`, `+faststart`, all `< 5 MB`, no Git LFS required) videos directly in the browser:

| Demonstration Video | Size | Description |
| :--- | :---: | :--- |
| [**`full_assembly_rl_demo.mp4`**](docs/media/full_assembly_rl_demo.mp4) | `0.94 MB` | Complete 12/12 MuJoCo PPO Assembly cycle + `1440×640` live vitals & telemetry console |
| [**`assembly_reach_rl_demo.mp4`**](docs/media/assembly_reach_rl_demo.mp4) | `0.18 MB` | 18-episode PPO evaluation across all 9 real `point.json` stations |
| [**`real_lab_eef_demo.mp4`**](docs/media/real_lab_eef_demo.mp4) | `1.41 MB` | Real CR5 dual end-effector operation on physical bench |
| [**`real_lab_walkthrough.mp4`**](docs/media/real_lab_walkthrough.mp4) | `3.2 MB` | Physical NIMS Assembly Station walkthrough (19.0 s, privacy-trimmed) |
| [**`real_assembly_cycle_full.mp4`**](docs/media/real_assembly_cycle_full.mp4) | `3.19 MB` | Complete 143 s real hardware assembly cycle (compressed from 152 MB HEVC) |

### 6.3 Evaluation Contact Sheets

| 12/12 Full Assembly RL Contact Sheet | 18/18 Reach RL Contact Sheet |
| :---: | :---: |
| ![Full Assembly RL Grid](docs/media/eval_full_assembly_rl_grid.png) | ![Assembly Reach Grid](docs/media/eval_assembly_reach_grid.png) |

---

## 7. MuJoCo Reinforcement Learning Pipeline & Exact Results

### 7.1 Measured PPO Training Evaluation Curves
![MuJoCo PPO Training Evaluation Curves](docs/media/training_curves.png)

> *Note on `Unload Pallet`:* The `EvalCallback` curve reports `best succ: 0%` under the strict single-policy drop-tolerance criterion because `unload_pallet` specializes in grasping `tappe_part` in ~18 steps and carrying it **`808 mm`** toward the conveyor (`obj_goal: 1057.3 → 248.8 mm`, `collision_steps = 0`). Stage 5 completes cleanly (`23.53 mm`, `0` collisions) via the **`unload_pallet_ppo → assembly_reach_ppo`** handoff inside `run_assembly_rl_mujoco.py`.

### 7.2 Reward Engineering Breakthroughs

1. **Fixing Reward Hacking in `assembly_reach` PPO (`5.56% → 100.0%`):**
   - *Initial run (`320k` steps):* positive step rewards allowed hovering at `15 mm` (`+317` cumulative) to beat early termination (`+46`), yielding only `5.56%` success despite `15.94 mm` median error.
   - *Fix (`480k` steps, `245.6 s`, `1954.4 fps`):* strictly **non-positive per-step cost** (`-2.0 * dist - 0.85 * (1 - tool_align) - 0.015 * ||a||² - 1.5 * collided`) + **`+40` terminal success bonus** → **`best_mean_reward = 29.365`**, **`18/18 (100.0%)`**, **`10.69 mm` mean error**, **`0` collisions**.
2. **Eliminating the Grasp Reward Cliff in `unload_pallet` PPO:**
   - *Problem:* hovering `62 mm` from `tappe_part` cost `-0.14/step`, whereas grasping suddenly revealed `dist_obj_goal = 1.05 m`, jumping step cost to `-2.31/step` (a textbook local optimum discouraging grasping).
   - *Fix (`320k` steps, `293.86 s`, `1089.0 fps`):* added a `-2.6/step` pre-grasp penalty offset + **`+40` grasp bonus** + **`+100` place bonus** → reliable grasping and `808 mm` collision-free carry (`best_mean_reward = -197.729`).

### 7.3 `assembly_reach` PPO Evaluation Summary ([`eval_summary.json`](cr5_mujoco_rl/runs/assembly_reach/eval_summary.json))

- **Success Rate:** **`18 / 18` (`100.0%`)**
- **Mean / Median Final Error:** **`10.69 mm` / `10.79 mm`**
- **Tool Alignment Range:** **`0.929 – 0.994`**
- **Episodes With Collision:** **`0 / 18`**

| Ep | Station | Final Error (mm) | Tool Align | Steps | Collisions | Reward |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| 0 | `PART_1_PICK` | `11.08` | `0.985` | `34` | `0` | `+6.28` |
| 1 | `PART_2_PICK` | `4.08` | `0.994` | `35` | `0` | `+7.01` |
| 2 | `TAPPE_JIG` | `11.33` | `0.989` | `11` | `0` | `+38.97` |
| 3 | `SCREW_JIG` | `18.00` | `0.949` | `8` | `0` | `+39.77` |
| 4 | `SCREW_PICK` | `16.63` | `0.963` | `18` | `0` | `+30.80` |
| 5 | `SCREW_1` | `5.80` | `0.974` | `13` | `0` | `+35.02` |
| 6 | `SCREW_2` | `8.04` | `0.975` | `12` | `0` | `+35.70` |
| 7 | `SCREW_3` | `8.10` | `0.971` | `12` | `0` | `+35.63` |
| 8 | `SCREW_4` | `8.72` | `0.965` | `12` | `0` | `+35.22` |
| 9 | `PART_1_PICK` | `6.96` | `0.929` | `46` | `0` | `−11.43` |
| 10 | `PART_2_PICK` | `11.62` | `0.967` | `42` | `0` | `−11.20` |
| 11 | `TAPPE_JIG` | `10.49` | `0.991` | `7` | `0` | `+40.51` |
| 12 | `SCREW_JIG` | `13.28` | `0.967` | `27` | `0` | `+18.69` |
| 13 | `SCREW_PICK` | `18.37` | `0.957` | `38` | `0` | `−14.99` |
| 14 | `SCREW_1` | `5.16` | `0.976` | `13` | `0` | `+35.31` |
| 15 | `SCREW_2` | `11.22` | `0.977` | `9` | `0` | `+39.66` |
| 16 | `SCREW_3` | `14.35` | `0.982` | `33` | `0` | `+2.51` |
| 17 | `SCREW_4` | `9.19` | `0.966` | `12` | `0` | `+35.19` |

### 7.4 Full End-to-End 12/12 `Assembly` RL Cycle ([`assembly_cycle_summary.json`](cr5_mujoco_rl/runs/pick_place/assembly_cycle_summary.json))

- **`pick_place` PPO training:** `800k` steps (`best_mean_reward = 28.74`, `75.0%`), resumed `+360k` steps (`246.52 s`, `1460.3 fps` → `best_mean_reward = 44.046`).
- **Full-Cycle Result:** **`12 / 12` (`100.0%`)** followed by smooth return to `P1 HOME`:

| Stage | Policy | Status | Grasped / Align | Final Err (mm) | Steps | Collisions |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `1_PICK_PLACE_PART1` | `pick_place_ppo` | ✅ | `grasped=true` | `37.36` | `57` | `0` |
| `2_PICK_PLACE_PART2` | `pick_place_ppo` | ✅ | `grasped=true` | `20.86` | `62` | `0` |
| `3_STACK_SCREW_PART` | `pick_place_ppo` | ✅ | `grasped=true` | `12.43` | `30` | `0` |
| `4.1a_PICK_SCREW_1` | `assembly_reach_ppo` | ✅ | `align=0.946` | `16.02` | `18` | `0` |
| `4.1b_FASTEN_SCREW_1` | `assembly_reach_ppo` | ✅ | `align=0.964` | `14.91` | `12` | `0` |
| `4.2a_PICK_SCREW_2` | `assembly_reach_ppo` | ✅ | `align=0.982` | `14.55` | `11` | `0` |
| `4.2b_FASTEN_SCREW_2` | `assembly_reach_ppo` | ✅ | `align=0.935` | `14.00` | `13` | `0` |
| `4.3a_PICK_SCREW_3` | `assembly_reach_ppo` | ✅ | `align=0.990` | `15.53` | `12` | `1` *(transient)* |
| `4.3b_FASTEN_SCREW_3` | `assembly_reach_ppo` | ✅ | `align=0.930` | `12.22` | `15` | `0` |
| `4.4a_PICK_SCREW_4` | `assembly_reach_ppo` | ✅ | `align=0.989` | `14.59` | `12` | `0` |
| `4.4b_FASTEN_SCREW_4` | `assembly_reach_ppo` | ✅ | `align=0.929` | `14.58` | `13` | `0` |
| `5_UNLOAD_FINISHED_PART` | `unload_pallet_ppo+assembly_reach_ppo` | ✅ | `grasped=true` | `23.53` | `117` | `0` |

### 7.5 Verified Gazebo Fortress Replay (`replay_in_ros2.py --send-gazebo`)
- **3 / 3 episodes** sent cleanly to `ign_ros2_control` (skipping direct `/joint_states` publication when `--send-gazebo` is set so it never fights `joint_state_broadcaster`):
  - `PART_1_PICK`: `10.7 mm` • `PART_2_PICK`: `9.9 mm` • `TAPPE_JIG`: `8.6 mm`

---

## 8. Authentic Factory Color Restoration Engineering

Upstream Dobot CR5 STL meshes are single-color geometry, causing the arm to render flat grey/white in RViz2 and Gazebo. [`cr5_lab_description/scripts/paint_cr5_meshes.py`](cr5_lab_description/scripts/paint_cr5_meshes.py) solves this with two engineering fixes:

1. **Exact Pure-NumPy Planar Triangle Clipping (`_clip_triangles()`):**
   - Naive centroid binning produced jagged sawtooth rings on joint straps.
   - `trimesh.intersections.slice_mesh_plane` required `shapely`.
   - Implementing an exact half-space triangle clipper in pure NumPy yields razor-smooth factory seams across 7 material zones:
     - `grey` `[0.56, 0.59, 0.63]` • `blue` `[0.11, 0.24, 0.52]` • `white` `[0.89, 0.90, 0.92]` • `strap` `[0.09, 0.09, 0.10]` • `green_led` `[0.16, 0.88, 0.42]` • `silver` `[0.68, 0.71, 0.75]` • `dark` `[0.22, 0.24, 0.27]`
2. **Gazebo Fortress `libsdformat` Brightness Compensation:**
   - `gz sdf -p` emitted `<sdf version="1.11">` (incompatible with Gazebo Fortress 6.18, preventing `controller_manager` startup) and scaled ambient/diffuse RGB by `1.25×`.
   - Solution: spawn via `-topic /robot_description` using `cr5_lab_gz.urdf` with **`0.80×` RGB pre-compensation**, producing exact PBR-matched colors in Gazebo Fortress while keeping `cr5_group_controller` active.
3. **RViz2 Multi-Color Link & Official Bench Logo Rendering:**
   - RViz2 Humble's `RobotModel` applies only the *first* `<visual>` material per `<link>`, causing multi-visual links to turn solid blue/dark. Placing each color zone on its own lightweight fixed child link (`{link}_{zone}_vis`) restores 1-to-1 factory colors with Gazebo and MuJoCo.
   - Because plain URDF boxes ignore PNG textures, three single-sided COLLADA quads (`meshes/rviz_quads/{cab_banner,lab_back_wall,sensor_box_face}.dae`) render the **official NIMS University Rajasthan, Jaipur logo** (composited from `nims_university_logo.png`), DOBOT CR5 specs chart, and sensor counter readout directly inside RViz2.

---

## 9. Real Hardware Bringup, Fixes & Program Execution Summary

Before simulation and RL training, the physical CR5 arm was commissioned end-to-end on ROS 2 Humble via 16 surgical patches inside `DOBOT_6Axis_ROS2_V4` (see [`NOTICE`](NOTICE) for the exact file list):

- **Auto-IP Discovery (`dobot_bringup_ros2.launch.py`)**: checks env override, `param.json` (`192.168.5.1`), DHCP leases, Linux ARP cache, and common subnets (`192.168.5.1`, `192.168.5.1`, `192.168.1.6`) against dashboard port `29999` & RT feedback port `30004`.
- **TCP/IP & Dashboard Reliability (`tcp_socket.*`, `command.*`, `cr_robot_ros2.cpp`, `parseTool.cpp`)**: robust `tcpRecvExact` framing, `DOExecute`, and `ResetRobot` support.
- **Native DobotStudio Pro Executor (`cr5_py_tasks/run_assembly_task.py`)**: parses `point.json` + `src0.lua` (`MovJ`, `MovL`, `Speed`, `Accel`, `DO`), enforces `≤ 50%` speed scaling, and handles trajectory keyframe sampling (`_sample_keyframes`).
- **Controller Fault Diagnosis (`L145` abort)**: traced to real CR5 controller `[rt] robot_mode transition: 7 -> 9` (`RobotMode(); -> 0,{9}` — hardware error mode), resolved via `ResetRobot()` / `ClearError()`.
- **Speed Scaling Control**: adjust dynamically with MoveIt 2 velocity/acceleration scaling factors (`0.1–0.5` recommended) and `SpeedFactor` service calls.

---

## 10. Comprehensive Step-by-Step Setup & Operations Guide

### 10.1 Prerequisites

- **OS:** Ubuntu 22.04 LTS (x86_64)
- **ROS 2:** Humble Hawksbill (`ros-humble-desktop`, `moveit`, `gz` Fortress 6.18, `ign_ros2_control`, `ros2_control`, `colcon`)
- **Python 3.10+** with CUDA GPU recommended for PPO training:
  ```bash
  pip3 install mujoco==3.17.0 gymnasium==1.4.0 stable-baselines3==2.9.2 tensorboard==2.22.0 trimesh pillow numpy
  # Ensure PyTorch with CUDA matches your GPU driver (tested on torch 2.12.1+cu130)
  ```

### 10.2 Clone & Build Workspace

> **Workspace Path Note:** Pre-generated `assembly_lab.sdf` and `cr5_lab_gz.sdf` embed `file://$HOME/dobot_cr5_ws/src/cr5_lab_description/...` paths. If your paths differ from `~/dobot_cr5_ws/src/`, regenerate them in step 10.3 after updating `generate_lab_assets.py` or placing a symlink — otherwise use `~/dobot_cr5_ws/src/`.

```bash
mkdir -p ~/dobot_cr5_ws/src
cd ~/dobot_cr5_ws/src
git clone https://github.com/namanharshwal/Dobot_CR5_Arm_RL.git

# Expose packages directly inside src/ for colcon discovery
ln -s Dobot_CR5_Arm_RL/DOBOT_6Axis_ROS2_V4 .
ln -s Dobot_CR5_Arm_RL/cr5_lab_description .
ln -s Dobot_CR5_Arm_RL/cr5_py_tasks .
ln -s Dobot_CR5_Arm_RL/cr5_cpp_tasks .
ln -s Dobot_CR5_Arm_RL/cr5_mujoco_rl .

cd ~/dobot_cr5_ws
source /opt/ros/humble/setup.bash
colcon build --symlink-install
source install/setup.bash
export ROS_DOMAIN_ID=42
```

### 10.3 Regenerate Textured Meshes, URDF/SDF & MuJoCo MJCF *(Optional / After Layout Edits)*

Edit **only** [`cr5_lab_description/config/lab_layout.yaml`](cr5_lab_description/config/lab_layout.yaml), then run:

```bash
python3 ~/dobot_cr5_ws/src/cr5_lab_description/scripts/generate_textures.py
python3 ~/dobot_cr5_ws/src/cr5_lab_description/scripts/paint_cr5_meshes.py
python3 ~/dobot_cr5_ws/src/cr5_lab_description/scripts/generate_lab_assets.py
python3 ~/dobot_cr5_ws/src/cr5_mujoco_rl/generate_mjcf.py   # Prints FK max_err vs point.json
```

Validate generated assets:

```bash
gz sdf --check ~/dobot_cr5_ws/src/cr5_lab_description/worlds/assembly_lab.sdf   # Expect: Valid.
check_urdf ~/dobot_cr5_ws/src/cr5_lab_description/urdf/cr5_lab_rviz.urdf
```

### 10.4 Launch Digital Twins (Zero Real Hardware Required)

**A. RViz2 with Joint Sliders:**
```bash
source /opt/ros/humble/setup.bash && source ~/dobot_cr5_ws/install/setup.bash
export ROS_DOMAIN_ID=42
ros2 launch cr5_lab_description view_rviz_lab.launch.py
```

**B. Gazebo Fortress (`gz sim` 6.18) + `ign_ros2_control` + Synced RViz2:**
```bash
source /opt/ros/humble/setup.bash && source ~/dobot_cr5_ws/install/setup.bash
export ROS_DOMAIN_ID=42
ros2 launch cr5_lab_description gazebo_lab.launch.py rviz:=true
```

**C. Publish Lab Obstacles into MoveIt 2 Planning Scene:**
```bash
python3 ~/dobot_cr5_ws/src/cr5_lab_description/scripts/publish_lab_scene.py
```

### 10.5 Run, Train, Evaluate & Replay MuJoCo PPO Policies

**Live Interactive 3D Viewer (runs included 12/12 Assembly cycle immediately):**
```bash
python3 ~/dobot_cr5_ws/src/cr5_mujoco_rl/run_assembly_rl_mujoco.py --live
```

**Train from scratch:**
```bash
# 1) 9-station precision reach policy
python3 ~/dobot_cr5_ws/src/cr5_mujoco_rl/train.py \
  --task assembly_reach --timesteps 600000 --n-envs 8 --success-tol 0.030

# 2) Pick-and-place policy
python3 ~/dobot_cr5_ws/src/cr5_mujoco_rl/train_pick_place.py \
  --task pick_place --timesteps 800000 --n-envs 8

# 3) Cliff-free pallet unload policy
python3 ~/dobot_cr5_ws/src/cr5_mujoco_rl/train_pick_place.py \
  --task unload_pallet --timesteps 320000 --n-envs 8
```

**Evaluate & render headless (EGL):**
```bash
MUJOCO_GL=egl python3 ~/dobot_cr5_ws/src/cr5_mujoco_rl/evaluate_and_render.py \
  --task assembly_reach --episodes 18
tensorboard --logdir ~/dobot_cr5_ws/src/cr5_mujoco_rl/runs/assembly_reach/tb
```

**Replay trained PPO policy live inside RViz2 or Gazebo Fortress:**
```bash
# RViz2 only:
ros2 launch cr5_lab_description view_rviz_lab.launch.py gui:=false
python3 ~/dobot_cr5_ws/src/cr5_mujoco_rl/replay_in_ros2.py --task assembly_reach --episodes 9

# Live Gazebo Fortress actuation (while gazebo_lab.launch.py is running):
python3 ~/dobot_cr5_ws/src/cr5_mujoco_rl/replay_in_ros2.py --task assembly_reach --episodes 9 --send-gazebo
```

### 10.6 Operating the Real Physical Dobot CR5 Arm *(Read [SECURITY.md](SECURITY.md) First!)*

> **Safety Gate:** Confirm physical E-stop is in reach, workspace is clear, controller is in **TCP/IP Mode**, and Ethernet is isolated. Start at `≤ 25%` speed before raising to `50%`.

```bash
# Terminal 1: Bring up CR5 driver (auto-detects IP; override with IP_ADDRESS if needed)
source /opt/ros/humble/setup.bash && source ~/dobot_cr5_ws/install/setup.bash
ros2 launch dobot_bringup_v4 dobot_bringup_ros2.launch.py

# Terminal 2: Launch MoveIt 2
ros2 launch cr5_moveit dobot_moveit.launch.py

# Terminal 3: Publish lab collision scene
python3 ~/dobot_cr5_ws/src/cr5_lab_description/scripts/publish_lab_scene.py

# Terminal 4a: Autonomous C++ MoveIt 2 multi-task demo
ros2 launch cr5_cpp_tasks safe_multi_task_cpp.launch.py

# Terminal 4b: Autonomous Python multi-task demo
ros2 run cr5_py_tasks safe_multi_task_py

# Terminal 4c: Execute native DobotStudio Pro Assembly project (≤50% speed)
ros2 run cr5_py_tasks run_assembly_task
```

---

## 11. Troubleshooting Reference

| Symptom | Root Cause | Verified Resolution |
| :--- | :--- | :--- |
| **`RobotMode(); -> 0,{9}` / abort at `L145`** | Controller entered error mode (`robot_mode: 7 → 9`) | Call `ClearError` / `ResetRobot` service, inspect collision/limit fault, re-enable robot |
| **Gazebo `controller_manager` never starts** | `gz sdf -p` emits `<sdf version="1.11">` unsupported by Fortress 6.18 | Spawn via `-topic /robot_description` using `cr5_lab_gz.urdf` (already fixed in `gazebo_lab.launch.py`) |
| **Arm looks washed-out / pale in Gazebo** | `libsdformat` boosts ambient/diffuse RGB by `~1.25×` | Apply `0.80×` RGB compensation in `cr5_lab_gz.urdf` (already implemented in `generate_lab_assets.py`) |
| **Arm jitters during Gazebo PPO replay** | Replay node fighting `joint_state_broadcaster` on `/joint_states` | Pass `--send-gazebo` to `replay_in_ros2.py` (disables direct `/joint_states` publishing) |
| **MuJoCo `Error: mesh volume is too small`** | Open-shell decorative colored sub-meshes | Add `inertia="shell"` on visual sub-mesh `<mesh>` tags (already in `generate_mjcf.py`) |
| **MuJoCo `GLFWError: Failed to open display :1`** | Missing X11 display or headless server | Set `DISPLAY=:1` + `XAUTHORITY` for GUI, or use `MUJOCO_GL=egl` for headless rendering |
| **`assembly_reach` hovers near `15 mm`** | Positive step reward lets hovering beat termination | Use strictly non-positive per-step cost + `+40` terminal success bonus (already fixed in `env.py`) |
| **Missing textures in Gazebo** | Username path mismatch (`file://$HOME/...`) | Update path / run `generate_lab_assets.py` inside your workspace |

---

## 12. Repository Structure

```text
Dobot_CR5_Arm_RL/
├── README.md                        # This comprehensive portfolio & operations guide
├── LICENSE                          # Proprietary Source-Available License (Ethical Robotics)
├── NOTICE                           # Upstream Dobot + OSS attribution & patch/localization manifest
├── SECURITY.md                      # Physical CR5 safety checklist & secret hygiene policy
├── CONTRIBUTING.md                  # Contribution, calibration & verification rules
├── CITATION.cff                     # Formal citation metadata (Ethical Robotics / NAMAN HARSHWAL)
├── .gitignore                       # Ignores build/, install/, log/, __pycache__/, *.bak, tb/, secrets
├── docs/
│   └── media/                       # Hero banner, comparisons, Gazebo/RViz2/MuJoCo shots, 4 GIFs, 5 H.264 MP4s, curves, lab photos
├── cr5_lab_description/             # Single-source-of-truth digital twin (RViz2 + Gazebo Fortress)
│   ├── config/
│   │   ├── lab_layout.yaml          # Master calibrated dimensions, FK targets, specs
│   │   └── ros2_controllers_gz.yaml # ign_ros2_control controller configuration
│   ├── launch/                      # view_rviz_lab.launch.py, gazebo_lab.launch.py
│   ├── meshes/                      # Raw STLs, cr5_colored/ split STLs, rviz_quads/ DAEs, 7 PNG textures (incl. official NIMS logo)
│   ├── rviz/                        # cr5_lab.rviz, cr5_lab_gz.rviz
│   ├── scripts/                     # generate_textures.py, paint_cr5_meshes.py, generate_lab_assets.py, publish_lab_scene.py
│   ├── urdf/                        # cr5_lab_rviz.urdf, cr5_lab_gz.urdf (0.80× RGB), cr5_lab_gz.sdf
│   └── worlds/assembly_lab.sdf      # 108 static lab primitives + dynamic workpieces
├── cr5_mujoco_rl/                   # MuJoCo 3.17.0 digital twin & SB3 PPO reinforcement learning
│   ├── assets/cr5_assembly_lab.xml  # Generated MJCF (FK max_err = 0.06 mm)
│   ├── generate_mjcf.py             # MJCF builder + automated FK self-check
│   ├── env.py                       # CR5AssemblyEnv (9-station reach, non-positive cost)
│   ├── env_pick_place.py            # CR5PickPlaceEnv (28-dim obs, 7-dim act, cliff-free unload)
│   ├── train.py / train_pick_place.py
│   ├── evaluate_and_render.py       # Headless EGL evaluator + MP4/grid renderer
│   ├── run_assembly_rl_mujoco.py    # 12/12 full-cycle orchestrator (--live GUI supported)
│   ├── replay_in_ros2.py            # Live MuJoCo PPO → RViz2 / Gazebo Fortress replay bridge
│   ├── renders/                     # High-res MuJoCo renders & contact sheets
│   └── runs/                        # Saved best_model.zip checkpoints, eval_summary.json, evaluations.npz
├── cr5_py_tasks/                    # Autonomous Python MoveIt 2 & DobotStudio Pro executor
├── cr5_cpp_tasks/                   # Autonomous C++ MoveIt 2 multi-task package
├── dobot_projects/Assembly/         # Native DobotStudio Pro project (point.json, src0.lua, prj.json)
├── scripts/                         # add_collision_objects.py, custom_trajectory_script.py
└── DOBOT_6Axis_ROS2_V4/             # Upstream Dobot SDK (100% English) + 16 Ethical Robotics patches
```

---

## 13. Safety, Security & Legal Attribution

- **Original Work Copyright:** `Copyright (c) 2026 Ethical Robotics — NAMAN HARSHWAL. All Rights Reserved.` (See [`LICENSE`](LICENSE).)
- **Upstream Vendor Attribution:** Unmodified code and CAD meshes inside [`DOBOT_6Axis_ROS2_V4/`](DOBOT_6Axis_ROS2_V4/) remain the property of Shenzhen Yuejiang Technology Co., Ltd. (Dobot Robotics) with all original notices preserved. Exactly **51 modified files** (16 functional/bringup patches + 35 Chinese-to-English localizations) carry `Modifications Copyright (c) 2026 Ethical Robotics — NAMAN HARSHWAL. Upstream notices preserved.` (full list in [`NOTICE`](NOTICE)).
- **Physical Safety & Cybersecurity:** Review [`SECURITY.md`](SECURITY.md) before connecting to real hardware. Never operate the physical CR5 arm without an E-stop in reach, verified workspace clearance, and isolated local Ethernet.
- **Citation:** Use [`CITATION.cff`](CITATION.cff) when citing this digital twin, dual end-effector calibration, or RL pipeline.

---

<div align="center">

### **Ethical Robotics — NAMAN HARSHWAL**
*Advancing Safe, Calibrated, Autonomous Industrial Robotics*

`Copyright (c) 2026 Ethical Robotics — NAMAN HARSHWAL. All Rights Reserved.`

</div>
