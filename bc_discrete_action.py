# windows_lite_discrete_waypoints_record_continuous_fixed_v2.py

import csv
import time
import threading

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
OUTPUT_CSV = "recorded_discrete_real_trajectory.csv"

RECORD_HZ = 20
ACTION_TIMEOUT = 30.0
GRIPPER_DELAY = 0.2

POSE_EPS = 1e-4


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
                "duration": float(row.get("duration", 1.0)),
            })

    if len(actions) < 1:
        raise ValueError("teacher_actions.csv is empty.")

    return actions


def pose_distance(a, b):
    if b is None:
        return 999.0

    pos_diff = (
        abs(a["x"] - b["x"])
        + abs(a["y"] - b["y"])
        + abs(a["z"] - b["z"])
    )

    rot_diff = (
        abs(a["rx"] - b["rx"])
        + abs(a["ry"] - b["ry"])
        + abs(a["rz"] - b["rz"])
    )

    return pos_diff + 0.001 * rot_diff


def send_cartesian_action(base, p, waypoint_id):
    action = Base_pb2.Action()
    action.name = f"teacher_waypoint_{waypoint_id}"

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


def wait_for_action_end(base, timeout):
    event = threading.Event()
    result = {"status": "timeout"}

    def callback(notification):
        if notification.action_event == Base_pb2.ACTION_END:
            result["status"] = "end"
            event.set()
        elif notification.action_event == Base_pb2.ACTION_ABORT:
            result["status"] = "abort"
            event.set()

    handle = base.OnNotificationActionTopic(
        callback,
        Base_pb2.NotificationOptions()
    )

    event.wait(timeout)
    base.Unsubscribe(handle)

    return result["status"]


def read_feedback(base_cyclic):
    fb = base_cyclic.RefreshFeedback()
    b = fb.base

    row = {
        "actual_x": b.tool_pose_x,
        "actual_y": b.tool_pose_y,
        "actual_z": b.tool_pose_z,
        "actual_rx": b.tool_pose_theta_x,
        "actual_ry": b.tool_pose_theta_y,
        "actual_rz": b.tool_pose_theta_z,

        "tool_twist_linear_x": b.tool_twist_linear_x,
        "tool_twist_linear_y": b.tool_twist_linear_y,
        "tool_twist_linear_z": b.tool_twist_linear_z,
        "tool_twist_angular_x": b.tool_twist_angular_x,
        "tool_twist_angular_y": b.tool_twist_angular_y,
        "tool_twist_angular_z": b.tool_twist_angular_z,
    }

    for i in range(6):
        actuator = fb.actuators[i]
        row[f"joint_{i + 1}_position_deg"] = actuator.position
        row[f"joint_{i + 1}_velocity_deg_s"] = actuator.velocity
        row[f"joint_{i + 1}_torque_nm"] = actuator.torque

    actual_gripper = None
    try:
        actual_gripper = fb.interconnect.gripper_feedback.motor[0].position
    except Exception:
        pass

    row["actual_gripper_position"] = actual_gripper

    return row


def make_fieldnames():
    fields = [
        "sample_id",
        "timestamp",
        "elapsed_time",
        "active_waypoint",
        "same_pose_skip_cartesian",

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

        "tool_twist_linear_x",
        "tool_twist_linear_y",
        "tool_twist_linear_z",
        "tool_twist_angular_x",
        "tool_twist_angular_y",
        "tool_twist_angular_z",

        "actual_gripper_position",
    ]

    for i in range(6):
        fields += [
            f"joint_{i + 1}_position_deg",
            f"joint_{i + 1}_velocity_deg_s",
            f"joint_{i + 1}_torque_nm",
        ]

    return fields


def make_row(sample_id, global_start, waypoint_id, p, feedback, same_pose):
    now = time.time()

    row = {
        "sample_id": sample_id,
        "timestamp": now,
        "elapsed_time": now - global_start,
        "active_waypoint": waypoint_id,
        "same_pose_skip_cartesian": int(same_pose),

        "commanded_x": p["x"],
        "commanded_y": p["y"],
        "commanded_z": p["z"],
        "commanded_rx": p["rx"],
        "commanded_ry": p["ry"],
        "commanded_rz": p["rz"],
        "gripper_command": p["gripper"],
    }

    row.update(feedback)
    return row


def record_for_duration(
    writer,
    f,
    base_cyclic,
    sample_id,
    global_start,
    waypoint_id,
    p,
    duration,
    same_pose,
):
    start = time.time()

    while time.time() - start < duration:
        feedback = read_feedback(base_cyclic)
        row = make_row(
            sample_id=sample_id,
            global_start=global_start,
            waypoint_id=waypoint_id,
            p=p,
            feedback=feedback,
            same_pose=same_pose,
        )

        writer.writerow(row)
        f.flush()

        sample_id += 1
        time.sleep(1.0 / RECORD_HZ)

    return sample_id


def record_until_action_done(
    writer,
    f,
    base,
    base_cyclic,
    sample_id,
    global_start,
    waypoint_id,
    p,
    same_pose,
):
    action_done = threading.Event()
    status_holder = {"status": None}

    def wait_thread():
        status_holder["status"] = wait_for_action_end(base, ACTION_TIMEOUT)
        action_done.set()

    t = threading.Thread(target=wait_thread)
    t.start()

    while not action_done.is_set():
        feedback = read_feedback(base_cyclic)
        row = make_row(
            sample_id=sample_id,
            global_start=global_start,
            waypoint_id=waypoint_id,
            p=p,
            feedback=feedback,
            same_pose=same_pose,
        )

        writer.writerow(row)
        f.flush()

        sample_id += 1
        time.sleep(1.0 / RECORD_HZ)

    t.join()

    return sample_id, status_holder["status"]


def main():
    actions = load_teacher_actions(INPUT_CSV)

    transport = None
    session_manager = None

    try:
        transport, session_manager, base, base_cyclic = connect_robot()

        fieldnames = make_fieldnames()
        sample_id = 0
        global_start = time.time()
        last_pose = None

        with open(OUTPUT_CSV, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()

            for waypoint_id, p in enumerate(actions):
                print(f"Executing waypoint {waypoint_id + 1}/{len(actions)}")

                same_pose = pose_distance(p, last_pose) < POSE_EPS

                if same_pose:
                    print("Same Cartesian pose detected; skip Cartesian action, only update gripper.")
                else:
                    send_cartesian_action(base, p, waypoint_id)
                    time.sleep(GRIPPER_DELAY)

                send_gripper(base, p["gripper"])

                if same_pose:
                    status = "same_pose_gripper_only"
                else:
                    sample_id, status = record_until_action_done(
                        writer=writer,
                        f=f,
                        base=base,
                        base_cyclic=base_cyclic,
                        sample_id=sample_id,
                        global_start=global_start,
                        waypoint_id=waypoint_id,
                        p=p,
                        same_pose=same_pose,
                    )

                sample_id = record_for_duration(
                    writer=writer,
                    f=f,
                    base_cyclic=base_cyclic,
                    sample_id=sample_id,
                    global_start=global_start,
                    waypoint_id=waypoint_id,
                    p=p,
                    duration=p["duration"],
                    same_pose=same_pose,
                )

                print(f"Waypoint {waypoint_id + 1} finished: {status}")

                if status == "abort":
                    raise RuntimeError("Robot action aborted.")

                last_pose = p

        print(f"Done. Saved continuous trajectory to: {OUTPUT_CSV}")

    finally:
        if session_manager:
            session_manager.CloseSession()

        if transport:
            transport.disconnect()


if __name__ == "__main__":
    main()