# NIMS Dobot CR5 Assembly Station — MuJoCo RL + Gazebo Fortress + RViz2

Calibrated 3D digital twin derived from:
- Lab photos & videos (`IMG_20261204_*.jpg`, `video_20261204_*.mp4`)
- Real hardware kinematics & URDF (`dobot_rviz/urdf/cr5_robot.urdf`)
- Real taught station coordinates (`projects/dobot/Assembly/point.json`, FK verified to `max_err = 0.06 mm`)

Single source of truth: `cr5_lab_description/config/lab_layout.yaml`.

## 1. View in RViz2 (with Joint Sliders)
```bash
source /opt/ros/humble/setup.bash
source ~/dobot_cr5_ws/install/setup.bash
export ROS_DOMAIN_ID=42
ros2 launch cr5_lab_description view_rviz_lab.launch.py
```

## 2. Launch Gazebo Fortress (`gz sim` 6.18) + `ign_ros2_control` + Synced RViz2
```bash
source /opt/ros/humble/setup.bash
source ~/dobot_cr5_ws/install/setup.bash
export ROS_DOMAIN_ID=42
ros2 launch cr5_lab_description gazebo_lab.launch.py rviz:=true
```

## 3. Publish Lab Obstacles into MoveIt2 Planning Scene
```bash
python3 ~/dobot_cr5_ws/src/cr5_lab_description/scripts/publish_lab_scene.py
```

## 4. Regenerate Assets & MuJoCo MJCF After Layout Edits
```bash
python3 ~/dobot_cr5_ws/src/cr5_lab_description/scripts/generate_textures.py
python3 ~/dobot_cr5_ws/src/cr5_lab_description/scripts/generate_lab_assets.py
python3 generate_mjcf.py
```

## 5. Train & Evaluate PPO in MuJoCo
```bash
python3 train.py --task assembly_reach --timesteps 600000 --n-envs 8 --success-tol 0.030
MUJOCO_GL=egl python3 evaluate_and_render.py --task assembly_reach --episodes 18
tensorboard --logdir runs/assembly_reach/tb
```

## 6. Replay Trained MuJoCo PPO Policy Live in RViz2 (or Gazebo)
```bash
# Terminal 1:
ros2 launch cr5_lab_description view_rviz_lab.launch.py gui:=false
# Terminal 2:
python3 replay_in_ros2.py --task assembly_reach --episodes 9
# Optional Gazebo control (when gazebo_lab.launch.py is running):
python3 replay_in_ros2.py --task assembly_reach --episodes 9 --send-gazebo
```

---
*Copyright (c) 2026 Ethical Robotics — NAMAN HARSHWAL. All Rights Reserved.*
