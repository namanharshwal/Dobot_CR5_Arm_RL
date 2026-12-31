# Modifications Copyright (c) 2026 Ethical Robotics — NAMAN HARSHWAL. Upstream notices preserved.
from launch import LaunchDescription
import launch_ros.actions
import glob
import json
import os
import socket

cur_path = os.path.split(os.path.realpath(__file__))[0] + '/'
cur_config_path = cur_path + '../config'
cur_json_path = os.path.join(cur_config_path, 'param.json')

with open(cur_json_path, 'r') as file:
    json_data = json.load(file)

robot_number = json_data["robot_number"]
current_robot = json_data['current_robot']
node_info = json_data["node_info"]

default_ip = node_info[current_robot - 1]["ip_address"]
default_type = node_info[current_robot - 1]["robot_type"]
trajectory_duration = node_info[current_robot - 1]["trajectory_duration"]
robot_node_name = node_info[current_robot - 1]["robot_node_name"]


def _can_connect_dobot(ip: str, timeout: float = 0.25) -> bool:
    """Return True if a Dobot controller responds on dashboard port 29999 and RT port 30004."""
    if not ip:
        return False
    for port in (29999, 30004):
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(timeout)
        try:
            sock.connect((ip, port))
        except OSError:
            return False
        finally:
            sock.close()
    return True


def _detect_robot_ip(env_ip: str, fallback_ip: str) -> str:
    """Find the active Dobot CR5 IP from env, param.json, DHCP leases, ARP cache, or common subnets."""
    candidates = []
    for ip in (env_ip, fallback_ip):
        if ip and ip not in candidates:
            candidates.append(ip)

    # Check NetworkManager dnsmasq leases (e.g., Pi-Link shared Ethernet)
    for lease_file in glob.glob('/var/lib/NetworkManager/dnsmasq-*.leases'):
        try:
            with open(lease_file, 'r') as lf:
                for line in lf:
                    parts = line.split()
                    if len(parts) >= 3 and parts[2] not in candidates:
                        candidates.append(parts[2])
        except OSError:
            pass

    # Check Linux ARP neighbor table
    try:
        with open('/proc/net/arp', 'r') as arp_file:
            for line in arp_file.readlines()[1:]:
                parts = line.split()
                if len(parts) >= 4 and parts[2] != '0x0' and parts[0] not in candidates:
                    candidates.append(parts[0])
    except OSError:
        pass

    for common_ip in ('192.168.5.1', '192.168.1.6'):
        if common_ip not in candidates:
            candidates.append(common_ip)

    for candidate in candidates:
        if _can_connect_dobot(candidate):
            print(f'[dobot_bringup_ros2] Detected live Dobot CR5 at {candidate}')
            return candidate

    chosen = env_ip or fallback_ip or '192.168.5.1'
    print(f'[dobot_bringup_ros2] Warning: no live Dobot responded; using {chosen}')
    return chosen


ip_address = _detect_robot_ip(os.getenv("IP_address", ""), default_ip)
robot_type = os.getenv("DOBOT_TYPE") or default_type or "cr5"

dobot_ros2_params = [
    {"robot_ip_address": ip_address},
    {"robot_type": robot_type},
    {"trajectory_duration": trajectory_duration},
    {"robot_node_name": robot_node_name},
    {"robot_number": robot_number},
    {"JointStatePublishRate": 20.0},
]


def generate_launch_description():
    return LaunchDescription([
        launch_ros.actions.Node(
            package='cr_robot_ros2',
            executable='cr_robot_ros2_node',
            name=robot_node_name,
            output='screen',
            parameters=dobot_ros2_params
        ),
    ])
