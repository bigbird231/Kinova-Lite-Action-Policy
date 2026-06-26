# windows_lite_replay_record.py

import csv
import time
from pathlib import Path

import numpy as np
from scipy.signal import savgol_filter

from kortex_api.TCPTransport import TCPTransport
from kortex_api.RouterClient import RouterClient
from kortex_api.SessionManager import SessionManager

from kortex_api.autogen.client_stubs.BaseClientRpc import BaseClient
from kortex_api.autogen.client_stubs.BaseCyclicClientRpc import BaseCyclicClient

from kortex_api.autogen.messages import Session_pb2, Base_pb2


ROBOT_IP = "192.168.1.10"
USERNAME = "admin"
PASSWORD = "admin"

INPUT_CSV = "teacher_actions.csv"
OUTPUT_CSV = "recorded_interpolate_real_trajectory.csv"

HZ = 1
WAIT_AFTER_COMMAND = 1.0 / HZ


def connect_robot():
    transport = TCPTransport()
    transport.connect(ROBOT_IP, 10000)

    router = RouterClient(transport, RouterClient.basicErrorCallback)

    session_info = Session_pb2.CreateSessionInfo()
    session_info.username = USERNAME
    session_info.password = PASSWORD
    session_info.session_inactivity_timeout = 60000
    session_info.connection_inactivity_timeout = 2000

    session_manager = SessionManager(router)
    session_manager.CreateSession(session_info)

    base = BaseClient(router)
    base_cyclic = BaseCyclicClient(router)

    mode = Base_pb2.ServoingModeInformation()
    mode.servoing_mode = Base_pb2.SINGLE_LEVEL_SERVOING
    base.SetServoingMode(mode)

    return transport, session_manager, base, base_cyclic


def load_teacher_actions(path):
    actions = []

    with open(path, "r", newline="") as f:
        reader = csv.DictReader(f)

        for row in reader:
            actions.append({
                "x": float(row["x"]),
                "y": float(row["y"]),
                "z": float(row["z"]),
                "rx": float(row["rx"]),
                "ry": float(row["ry"]),
                "rz": float(row["rz"]),
                "gripper": float(row["gripper"]),
                "duration": float(row.get("duration", 2.0)),
            })

    if len(actions) < 2:
        raise ValueError("Need at least 2 teacher waypoints.")

    return actions


def interpolate_teacher_actions(actions, hz):
    trajectory = []

    for i in range(len(actions) - 1):
        a = actions[i]
        b = actions[i + 1]

        steps = max(2, int(a["duration"] * hz))

        for j in range(steps):
            alpha = j / steps
            p = {}

            for key in ["x", "y", "z", "rx", "ry", "rz", "gripper"]:
                p[key] = (1.0 - alpha) * a[key] + alpha * b[key]

            trajectory.append(p)

    trajectory.append({
        key: actions[-1][key]
        for key in ["x", "y", "z", "rx", "ry", "rz", "gripper"]
    })

    # Smooth the interpolated trajectory
    if len(trajectory) >= 7:
        for key in ["x", "y", "z", "rx", "ry", "rz", "gripper"]:
            arr = np.array([p[key] for p in trajectory], dtype=np.float64)
            arr = savgol_filter(arr, window_length=7, polyorder=2)

            for i, value in enumerate(arr):
                trajectory[i][key] = float(value)

    return trajectory


def send_cartesian_pose(base, p):
    action = Base_pb2.Action()
    action.name = "smooth_teacher_waypoint"

    pose = action.reach_pose.target_pose
    pose.x = p["x"]
    pose.y = p["y"]
    pose.z = p["z"]
    pose.theta_x = p["rx"]
    pose.theta_y = p["ry"]
    pose.theta_z = p["rz"]

    base.ExecuteAction(action)


def send_gripper(base, value):
    value = max(0.0, min(1.0, float(value)))

    cmd = Base_pb2.GripperCommand()
    cmd.mode = Base_pb2.GRIPPER_POSITION

    finger = cmd.gripper.finger.add()
    finger.finger_identifier = 1
    finger.value = value

    base.SendGripperCommand(cmd)


def read_robot_feedback(base_cyclic):
    fb = base_cyclic.RefreshFeedback()
    b = fb.base

    data = {
        "actual_x": b.tool_pose_x,
        "actual_y": b.tool_pose_y,
        "actual_z": b.tool_pose_z,
        "actual_rx": b.tool_pose_theta_x,
        "actual_ry": b.tool_pose_theta_y,
        "actual_rz": b.tool_pose_theta_z,
    }

    # 6 actuator feedback
    for i in range(6):
        actuator = fb.actuators[i]

        data[f"joint_{i+1}_position_deg"] = actuator.position
        data[f"joint_{i+1}_velocity_deg_s"] = actuator.velocity
        data[f"joint_{i+1}_torque_nm"] = actuator.torque

    # Gripper feedback; structure may vary slightly by firmware
    actual_gripper = None
    try:
        actual_gripper = fb.interconnect.gripper_feedback.motor[0].position
    except Exception:
        pass

    data["actual_gripper_position"] = actual_gripper

    return data


def make_csv_fieldnames():
    fields = [
        "step",
        "timestamp",

        "commanded_x",
        "commanded_y",
        "commanded_z",
        "commanded_rx",
        "commanded_ry",
        "commanded_rz",
        "gripper_command",

        "actual_x",
        "actual_y",
        "actual_z",
        "actual_rx",
        "actual_ry",
        "actual_rz",
        "actual_gripper_position",
    ]

    for i in range(6):
        fields += [
            f"joint_{i+1}_position_deg",
            f"joint_{i+1}_velocity_deg_s",
            f"joint_{i+1}_torque_nm",
        ]

    return fields


def main():
    teacher_actions = load_teacher_actions(INPUT_CSV)
    trajectory = interpolate_teacher_actions(teacher_actions, HZ)

    print(f"Loaded {len(teacher_actions)} discrete teacher waypoints.")
    print(f"Generated {len(trajectory)} smoothed command steps.")
    print("Starting robot replay...")

    transport = None
    session_manager = None

    try:
        transport, session_manager, base, base_cyclic = connect_robot()

        fieldnames = make_csv_fieldnames()

        with open(OUTPUT_CSV, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()

            for step, p in enumerate(trajectory):
                timestamp = time.time()

                send_cartesian_pose(base, p)
                send_gripper(base, p["gripper"])

                time.sleep(WAIT_AFTER_COMMAND)

                actual = read_robot_feedback(base_cyclic)

                row = {
                    "step": step,
                    "timestamp": timestamp,

                    "commanded_x": p["x"],
                    "commanded_y": p["y"],
                    "commanded_z": p["z"],
                    "commanded_rx": p["rx"],
                    "commanded_ry": p["ry"],
                    "commanded_rz": p["rz"],
                    "gripper_command": p["gripper"],
                }

                row.update(actual)
                writer.writerow(row)

                print(f"Recorded step {step + 1}/{len(trajectory)}")

        print(f"Done. Saved real trajectory to: {OUTPUT_CSV}")

    finally:
        if session_manager is not None:
            session_manager.CloseSession()

        if transport is not None:
            transport.disconnect()


if __name__ == "__main__":
    main()