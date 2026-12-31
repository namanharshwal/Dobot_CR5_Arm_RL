// Copyright (c) 2026 Ethical Robotics — NAMAN HARSHWAL. All Rights Reserved.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <future>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <dobot_msgs_v4/msg/robot_status.hpp>
#include <dobot_msgs_v4/srv/acc_j.hpp>
#include <dobot_msgs_v4/srv/clear_error.hpp>
#include <dobot_msgs_v4/srv/enable_robot.hpp>
#include <dobot_msgs_v4/srv/speed_factor.hpp>
#include <dobot_msgs_v4/srv/vel_j.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <moveit/move_group_interface/move_group_interface.h>
#include <moveit/planning_scene_interface/planning_scene_interface.h>
#include <moveit_msgs/msg/collision_object.hpp>
#include <rclcpp/rclcpp.hpp>
#include <shape_msgs/msg/solid_primitive.hpp>

namespace {

constexpr double kPi = 3.14159265358979323846;

double degToRad(double deg) {
  return deg * kPi / 180.0;
}

double radToDeg(double rad) {
  return rad * 180.0 / kPi;
}

}  // namespace

class CR5CppTaskRunner {
public:
  CR5CppTaskRunner(const rclcpp::Node::SharedPtr& node, bool sim_mode)
  : node_(node),
    sim_mode_(sim_mode),
    move_group_(node, "cr5_group") {
    move_group_.setPlanningTime(5.0);
    move_group_.setNumPlanningAttempts(3);
    move_group_.setGoalJointTolerance(0.005);
    move_group_.setGoalPositionTolerance(0.005);
    move_group_.setGoalOrientationTolerance(0.02);

    status_sub_ = node_->create_subscription<dobot_msgs_v4::msg::RobotStatus>(
      "/dobot_msgs_v4/msg/RobotStatus", 10,
      [this](const dobot_msgs_v4::msg::RobotStatus::SharedPtr msg) {
        std::lock_guard<std::mutex> lock(status_mutex_);
        last_status_ = msg;
      });

    clear_cli_ = node_->create_client<dobot_msgs_v4::srv::ClearError>("/dobot_bringup_ros2/srv/ClearError");
    enable_cli_ = node_->create_client<dobot_msgs_v4::srv::EnableRobot>("/dobot_bringup_ros2/srv/EnableRobot");
    speed_cli_ = node_->create_client<dobot_msgs_v4::srv::SpeedFactor>("/dobot_bringup_ros2/srv/SpeedFactor");
    velj_cli_ = node_->create_client<dobot_msgs_v4::srv::VelJ>("/dobot_bringup_ros2/srv/VelJ");
    accj_cli_ = node_->create_client<dobot_msgs_v4::srv::AccJ>("/dobot_bringup_ros2/srv/AccJ");
  }

  void ensureReady() {
    RCLCPP_INFO(node_->get_logger(), "CR5 C++ runner ready (%s mode)",
                sim_mode_ ? "SIMULATION" : "LIVE HARDWARE");

    auto state = move_group_.getCurrentState(5.0);
    if (!state) {
      throw std::runtime_error("Timed out waiting for MoveIt current robot state");
    }

    if (sim_mode_) {
      return;
    }

    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    dobot_msgs_v4::msg::RobotStatus::SharedPtr st;
    while (rclcpp::ok() && std::chrono::steady_clock::now() < deadline) {
      {
        std::lock_guard<std::mutex> lock(status_mutex_);
        st = last_status_;
      }
      if (st) {
        break;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }

    if (!st) {
      throw std::runtime_error("Timed out waiting for /dobot_msgs_v4/msg/RobotStatus");
    }
    if (!st->is_connected) {
      throw std::runtime_error("CR5 hardware is not connected");
    }
    if (!st->is_enable) {
      callService(clear_cli_, std::make_shared<dobot_msgs_v4::srv::ClearError::Request>(), "ClearError");
      callService(enable_cli_, std::make_shared<dobot_msgs_v4::srv::EnableRobot::Request>(), "EnableRobot");
      std::this_thread::sleep_for(std::chrono::milliseconds(500));
    }
  }

  void ensureGroundPlane() {
    moveit_msgs::msg::CollisionObject table;
    table.header.frame_id = move_group_.getPlanningFrame();
    table.id = "ground_plane";

    shape_msgs::msg::SolidPrimitive box;
    box.type = shape_msgs::msg::SolidPrimitive::BOX;
    box.dimensions = {2.0, 2.0, 0.05};

    geometry_msgs::msg::Pose pose;
    pose.position.z = -0.025;
    pose.orientation.w = 1.0;

    table.primitives.push_back(box);
    table.primitive_poses.push_back(pose);
    table.operation = table.ADD;
    planning_scene_.applyCollisionObjects({table});
  }

  void setSpeed(int speed_factor, int vel_j, int acc_j, double moveit_scale) {
    double clamped = std::max(0.05, std::min(1.0, moveit_scale));
    move_group_.setMaxVelocityScalingFactor(clamped);
    move_group_.setMaxAccelerationScalingFactor(clamped);

    if (sim_mode_) {
      RCLCPP_INFO(node_->get_logger(), "[SIM] MoveIt scaling set to %.2f", clamped);
      return;
    }

    auto sf_req = std::make_shared<dobot_msgs_v4::srv::SpeedFactor::Request>();
    sf_req->ratio = speed_factor;
    auto sf_res = callService(speed_cli_, sf_req, "SpeedFactor");

    auto vj_req = std::make_shared<dobot_msgs_v4::srv::VelJ::Request>();
    vj_req->r = vel_j;
    auto vj_res = callService(velj_cli_, vj_req, "VelJ");

    auto aj_req = std::make_shared<dobot_msgs_v4::srv::AccJ::Request>();
    aj_req->r = acc_j;
    auto aj_res = callService(accj_cli_, aj_req, "AccJ");

    RCLCPP_INFO(
      node_->get_logger(),
      "Speed set -> SpeedFactor(%d)=%d, SpeedJ(%d)=%d, AccJ(%d)=%d, MoveIt=%.2f",
      speed_factor, sf_res->res, vel_j, vj_res->res, acc_j, aj_res->res, clamped);
  }

  std::vector<double> currentJoints() {
    auto state = move_group_.getCurrentState(2.0);
    if (!state) {
      throw std::runtime_error("Failed to fetch current robot state");
    }
    return move_group_.getCurrentJointValues();
  }

  double moveJoints(const std::vector<double>& target_rad, const std::string& label) {
    move_group_.setStartStateToCurrentState();
    move_group_.setJointValueTarget(target_rad);
    return planAndExecute(label);
  }

  double movePose(const geometry_msgs::msg::Pose& target_pose, const std::string& label) {
    move_group_.setStartStateToCurrentState();
    move_group_.setPoseTarget(target_pose, "Link6");
    return planAndExecute(label);
  }

  double moveCartesianPose(const geometry_msgs::msg::Pose& target_pose, const std::string& label) {
    move_group_.setStartStateToCurrentState();
    std::vector<geometry_msgs::msg::Pose> waypoints = {target_pose};
    moveit_msgs::msg::RobotTrajectory trajectory;
    double fraction = move_group_.computeCartesianPath(waypoints, 0.01, 2.0, trajectory, true);
    RCLCPP_INFO(node_->get_logger(), "[%s] computeCartesianPath fraction=%.2f, pts=%zu",
                label.c_str(), fraction, trajectory.joint_trajectory.points.size());
    if (fraction < 0.99) {
      throw std::runtime_error("Incomplete Cartesian path for " + label);
    }
    validateTrajectoryDelta(trajectory, 60.0, label);
    auto t0 = std::chrono::steady_clock::now();
    auto err = move_group_.execute(trajectory);
    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (err != moveit::core::MoveItErrorCode::SUCCESS) {
      throw std::runtime_error("Cartesian execute failed for " + label);
    }
    RCLCPP_INFO(node_->get_logger(), "[%s] Cartesian execution DONE in %.2fs", label.c_str(), dt);
    return dt;
  }

  geometry_msgs::msg::Pose currentLink6Pose() {
    return move_group_.getCurrentPose("Link6").pose;
  }

private:
  void validateTrajectoryDelta(
    const moveit_msgs::msg::RobotTrajectory& traj,
    double max_joint_delta_deg,
    const std::string& label) {
    const auto& pts = traj.joint_trajectory.points;
    if (pts.size() < 2) {
      return;
    }
    const auto& first = pts.front().positions;
    const auto& last = pts.back().positions;
    for (size_t i = 0; i < std::min(first.size(), last.size()); ++i) {
      double delta = std::abs(radToDeg(last[i] - first[i]));
      if (delta > max_joint_delta_deg) {
        throw std::runtime_error(
          label + " rejected unsafe joint excursion (" + std::to_string(delta) +
          " deg on joint" + std::to_string(i + 1) + ")");
      }
    }
  }

  template <typename ClientT, typename ReqT>
  auto callService(
    const ClientT& cli,
    const ReqT& req,
    const std::string& name) -> decltype(cli->async_send_request(req).get()) {
    if (!cli->wait_for_service(std::chrono::seconds(3))) {
      throw std::runtime_error("Service unavailable: " + name);
    }
    auto fut = cli->async_send_request(req);
    if (fut.wait_for(std::chrono::seconds(5)) != std::future_status::ready) {
      throw std::runtime_error("Service timed out: " + name);
    }
    return fut.get();
  }

  double planAndExecute(const std::string& label, double max_joint_delta_deg = 90.0) {
    auto t0 = std::chrono::steady_clock::now();
    moveit::planning_interface::MoveGroupInterface::Plan plan;
    if (move_group_.plan(plan) != moveit::core::MoveItErrorCode::SUCCESS) {
      throw std::runtime_error("Planning failed for " + label);
    }
    validateTrajectoryDelta(plan.trajectory_, max_joint_delta_deg, label);
    if (move_group_.execute(plan) != moveit::core::MoveItErrorCode::SUCCESS) {
      throw std::runtime_error("Execution failed for " + label);
    }
    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    RCLCPP_INFO(node_->get_logger(), "[%s] DONE in %.2fs", label.c_str(), dt);
    return dt;
  }

  rclcpp::Node::SharedPtr node_;
  bool sim_mode_;
  moveit::planning_interface::MoveGroupInterface move_group_;
  moveit::planning_interface::PlanningSceneInterface planning_scene_;

  std::mutex status_mutex_;
  dobot_msgs_v4::msg::RobotStatus::SharedPtr last_status_;
  rclcpp::Subscription<dobot_msgs_v4::msg::RobotStatus>::SharedPtr status_sub_;

  rclcpp::Client<dobot_msgs_v4::srv::ClearError>::SharedPtr clear_cli_;
  rclcpp::Client<dobot_msgs_v4::srv::EnableRobot>::SharedPtr enable_cli_;
  rclcpp::Client<dobot_msgs_v4::srv::SpeedFactor>::SharedPtr speed_cli_;
  rclcpp::Client<dobot_msgs_v4::srv::VelJ>::SharedPtr velj_cli_;
  rclcpp::Client<dobot_msgs_v4::srv::AccJ>::SharedPtr accj_cli_;
};

int main(int argc, char** argv) {
  rclcpp::init(argc, argv);
  rclcpp::NodeOptions opts;
  opts.automatically_declare_parameters_from_overrides(true);
  auto node = rclcpp::Node::make_shared("safe_multi_task_cpp", opts);

  rclcpp::executors::MultiThreadedExecutor executor;
  executor.add_node(node);
  std::thread spin_thread([&executor]() { executor.spin(); });

  bool sim_mode = false;
  node->get_parameter_or("sim_mode", sim_mode, false);

  int exit_code = 0;
  try {
    CR5CppTaskRunner runner(node, sim_mode);
    runner.ensureReady();
    runner.ensureGroundPlane();

    auto start_joints = runner.currentJoints();
    RCLCPP_INFO(
      node->get_logger(),
      "Start joints (deg): [%.2f, %.2f, %.2f, %.2f, %.2f, %.2f]",
      radToDeg(start_joints[0]), radToDeg(start_joints[1]), radToDeg(start_joints[2]),
      radToDeg(start_joints[3]), radToDeg(start_joints[4]), radToDeg(start_joints[5]));

    // Task 1: Slow move (-8 deg J1, +10 deg J6) at 15% speed
    auto offset_joints = start_joints;
    offset_joints[0] -= degToRad(8.0);
    offset_joints[5] += degToRad(10.0);
    runner.setSpeed(15, 25, 25, 0.15);
    double dt_slow = runner.moveJoints(offset_joints, "CPP_TASK1_SLOW_15PCT");
    std::this_thread::sleep_for(std::chrono::milliseconds(400));

    // Task 2: Faster return to start over identical distance at 45% speed
    runner.setSpeed(45, 70, 70, 0.45);
    double dt_fast = runner.moveJoints(start_joints, "CPP_TASK2_FAST_45PCT");
    std::this_thread::sleep_for(std::chrono::milliseconds(400));

    // Task 3: Cartesian linear lift (+3.5 cm Z) and lower back at 25% speed
    runner.setSpeed(25, 40, 40, 0.25);
    auto base_pose = runner.currentLink6Pose();
    auto lift_pose = base_pose;
    lift_pose.position.z += 0.035;
    double dt_lift = runner.moveCartesianPose(lift_pose, "CPP_TASK3A_CARTESIAN_LIFT_25PCT");
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    double dt_cart = runner.moveCartesianPose(base_pose, "CPP_TASK3B_CARTESIAN_LOWER_25PCT");

    // Final precision align back to start at safe 20% speed
    runner.setSpeed(20, 30, 30, 0.20);
    auto end_joints = runner.currentJoints();
    double max_err_deg = 0.0;
    for (size_t i = 0; i < 6; ++i) {
      max_err_deg = std::max(max_err_deg, std::abs(radToDeg(end_joints[i] - start_joints[i])));
    }
    if (max_err_deg > 0.6) {
      runner.moveJoints(start_joints, "CPP_FINAL_ALIGN_HOME");
      end_joints = runner.currentJoints();
      max_err_deg = 0.0;
      for (size_t i = 0; i < 6; ++i) {
        max_err_deg = std::max(max_err_deg, std::abs(radToDeg(end_joints[i] - start_joints[i])));
      }
    }

    RCLCPP_INFO(
      node->get_logger(),
      "CPP MULTI-TASK SUMMARY: Task1(15%%)=%.2fs | Task2(45%%)=%.2fs | "
      "Task3A(CartLift)=%.2fs | Task3B(CartLower)=%.2fs | final_err=%.2f deg",
      dt_slow, dt_fast, dt_lift, dt_cart, max_err_deg);
  } catch (const std::exception& exc) {
    RCLCPP_ERROR(node->get_logger(), "C++ multi-task failed: %s", exc.what());
    exit_code = 1;
  }

  rclcpp::shutdown();
  spin_thread.join();
  return exit_code;
}
