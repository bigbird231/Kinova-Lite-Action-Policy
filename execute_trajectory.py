"""Execute one pasted Cartesian trajectory on a Kinova Gen3.

The trajectory must already be expressed in the Kinova base frame in metres.
Kinova's ``ReachPose`` action performs the inverse kinematics internally.

This script is intended for the Windows laptop connected to the robot. It does
not read any output from ``3_cv_inference``. Paste one path into --trajectory
for each run.
"""

import argparse
import ast
import csv
import json
import math
import os
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from kortex_api.RouterClient import RouterClient
from kortex_api.SessionManager import SessionManager
from kortex_api.TCPTransport import TCPTransport
from kortex_api.autogen.client_stubs.BaseClientRpc import BaseClient
from kortex_api.autogen.client_stubs.BaseCyclicClientRpc import BaseCyclicClient
from kortex_api.autogen.messages import Base_pb2, Session_pb2


DEFAULT_WORKSPACE = (0.15, 0.75, -0.45, 0.45, 0.02, 0.55)
CONFIRMATION_TEXT = "EXECUTE TRAJECTORY"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Validate or execute one pasted robot-base Cartesian path."
    )
    parser.add_argument(
        "--trajectory",
        required=True,
        help='Python/JSON list in metres, e.g. "[[0.42,0.01,0.18],[0.43,0.01,0.18]]".',
    )
    parser.add_argument(
        "--orientation",
        nargs=3,
        type=float,
        default=None,
        metavar=("RX", "RY", "RZ"),
        help=(
            "Optional fixed tool orientation in Kinova theta_x/theta_y/theta_z degrees. "
            "If omitted, preserve the tool orientation measured immediately before execution."
        ),
    )
    parser.add_argument("--robot-ip", default="192.168.1.10")
    parser.add_argument("--username", default="admin")
    parser.add_argument("--password", default="admin")
    parser.add_argument("--port", type=int, default=10000)
    parser.add_argument("--waypoint-dwell", type=float, default=0.0)
    parser.add_argument("--action-timeout", type=float, default=30.0)
    parser.add_argument("--record-hz", type=float, default=20.0)
    parser.add_argument(
        "--workspace",
        nargs=6,
        type=float,
        default=DEFAULT_WORKSPACE,
        metavar=("XMIN", "XMAX", "YMIN", "YMAX", "ZMIN", "ZMAX"),
        help="Allowed robot-base workspace in metres.",
    )
    parser.add_argument(
        "--max-step",
        type=float,
        default=0.04,
        help="Reject adjacent trajectory points farther apart than this many metres.",
    )
    parser.add_argument(
        "--max-start-distance",
        type=float,
        default=0.08,
        help="Reject execution if the current tool pose is too far from point 1.",
    )
    parser.add_argument(
        "--gripper-position",
        type=float,
        default=None,
        help="Optional 0..1 gripper command sent once before motion; omit to leave it unchanged.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--run-name", default="kinova_trajectory")
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Enable robot motion. Without this flag, only validate and summarize the path.",
    )
    return parser.parse_args()


def parse_trajectory(text):
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        try:
            value = ast.literal_eval(text)
        except (ValueError, SyntaxError) as exc:
            raise ValueError("--trajectory is not a valid JSON/Python list.") from exc

    if not isinstance(value, (list, tuple)) or not value:
        raise ValueError("The trajectory must be a non-empty list.")

    points = []
    for index, point in enumerate(value):
        if not isinstance(point, (list, tuple)) or len(point) != 3:
            raise ValueError(f"Trajectory point {index} must contain exactly [x, y, z].")
        xyz = tuple(float(component) for component in point)
        if not all(math.isfinite(component) for component in xyz):
            raise ValueError(f"Trajectory point {index} contains a non-finite value.")
        points.append(xyz)
    return points


def euclidean(a, b):
    return math.sqrt(sum((left - right) ** 2 for left, right in zip(a, b)))


def validate_trajectory(points, workspace, max_step):
    xmin, xmax, ymin, ymax, zmin, zmax = workspace
    if not (xmin < xmax and ymin < ymax and zmin < zmax):
        raise ValueError("Each workspace minimum must be below its maximum.")
    if max_step <= 0:
        raise ValueError("--max-step must be positive.")

    for index, (x, y, z) in enumerate(points):
        if not (xmin <= x <= xmax and ymin <= y <= ymax and zmin <= z <= zmax):
            raise ValueError(
                f"Point {index} {(x, y, z)} is outside workspace "
                f"x=[{xmin},{xmax}], y=[{ymin},{ymax}], z=[{zmin},{zmax}]."
            )

    steps = [euclidean(points[i - 1], points[i]) for i in range(1, len(points))]
    for index, step in enumerate(steps, start=1):
        if step > max_step:
            raise ValueError(
                f"Step {index - 1}->{index} is {step:.4f} m, above --max-step {max_step:.4f} m."
            )
    return steps


def connect_robot(args):
    transport = TCPTransport()
    transport.connect(args.robot_ip, args.port)
    router = RouterClient(transport, RouterClient.basicErrorCallback)

    session_info = Session_pb2.CreateSessionInfo()
    session_info.username = args.username
    session_info.password = args.password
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


def read_feedback(base_cyclic):
    feedback = base_cyclic.RefreshFeedback()
    base = feedback.base
    row = {
        "actual_x": base.tool_pose_x,
        "actual_y": base.tool_pose_y,
        "actual_z": base.tool_pose_z,
        "actual_rx": base.tool_pose_theta_x,
        "actual_ry": base.tool_pose_theta_y,
        "actual_rz": base.tool_pose_theta_z,
        "tool_twist_linear_x": base.tool_twist_linear_x,
        "tool_twist_linear_y": base.tool_twist_linear_y,
        "tool_twist_linear_z": base.tool_twist_linear_z,
        "tool_twist_angular_x": base.tool_twist_angular_x,
        "tool_twist_angular_y": base.tool_twist_angular_y,
        "tool_twist_angular_z": base.tool_twist_angular_z,
    }
    for index, actuator in enumerate(feedback.actuators, start=1):
        row[f"joint_{index}_position_deg"] = actuator.position
        row[f"joint_{index}_velocity_deg_s"] = actuator.velocity
        row[f"joint_{index}_torque_nm"] = actuator.torque
    try:
        row["actual_gripper_position"] = feedback.interconnect.gripper_feedback.motor[0].position
    except Exception:
        row["actual_gripper_position"] = None
    return row


def send_gripper(base, value):
    value = max(0.0, min(1.0, float(value)))
    command = Base_pb2.GripperCommand()
    command.mode = Base_pb2.GRIPPER_POSITION
    finger = command.gripper.finger.add()
    finger.finger_identifier = 1
    finger.value = value
    base.SendGripperCommand(command)


def execute_pose_and_record(
    base,
    base_cyclic,
    point,
    orientation,
    waypoint_index,
    timeout,
    record_hz,
    writer,
    csv_file,
    run_start,
    sample_id,
):
    completed = threading.Event()
    result = {"status": "timeout"}

    def callback(notification):
        if notification.action_event == Base_pb2.ACTION_END:
            result["status"] = "end"
            completed.set()
        elif notification.action_event == Base_pb2.ACTION_ABORT:
            result["status"] = "abort"
            completed.set()

    handle = base.OnNotificationActionTopic(callback, Base_pb2.NotificationOptions())
    action = Base_pb2.Action()
    action.name = f"trajectory_waypoint_{waypoint_index:04d}"
    pose = action.reach_pose.target_pose
    pose.x, pose.y, pose.z = point
    pose.theta_x, pose.theta_y, pose.theta_z = orientation

    try:
        base.ExecuteAction(action)
        deadline = time.time() + timeout
        while not completed.is_set() and time.time() < deadline:
            feedback = read_feedback(base_cyclic)
            row = {
                "sample_id": sample_id,
                "timestamp_unix_s": time.time(),
                "elapsed_s": time.time() - run_start,
                "waypoint_index": waypoint_index,
                "commanded_x": point[0],
                "commanded_y": point[1],
                "commanded_z": point[2],
                "commanded_rx": orientation[0],
                "commanded_ry": orientation[1],
                "commanded_rz": orientation[2],
            }
            row.update(feedback)
            writer.writerow(row)
            csv_file.flush()
            sample_id += 1
            time.sleep(1.0 / record_hz)
        if not completed.is_set():
            result["status"] = "timeout"
    finally:
        base.Unsubscribe(handle)
    return sample_id, result["status"]


def feedback_fieldnames(actuator_count):
    fields = [
        "sample_id", "timestamp_unix_s", "elapsed_s", "waypoint_index",
        "commanded_x", "commanded_y", "commanded_z",
        "commanded_rx", "commanded_ry", "commanded_rz",
        "actual_x", "actual_y", "actual_z", "actual_rx", "actual_ry", "actual_rz",
        "tool_twist_linear_x", "tool_twist_linear_y", "tool_twist_linear_z",
        "tool_twist_angular_x", "tool_twist_angular_y", "tool_twist_angular_z",
        "actual_gripper_position",
    ]
    for index in range(1, actuator_count + 1):
        fields.extend(
            [
                f"joint_{index}_position_deg",
                f"joint_{index}_velocity_deg_s",
                f"joint_{index}_torque_nm",
            ]
        )
    return fields


def print_summary(points, steps, orientation, workspace):
    path_length = sum(steps)
    print("Trajectory validation passed")
    print(f"  points: {len(points)}")
    print(f"  start:  {points[0]}")
    print(f"  end:    {points[-1]}")
    print(f"  path length: {path_length:.4f} m")
    print(f"  maximum step: {max(steps, default=0.0):.4f} m")
    if orientation is None:
        print("  fixed orientation: preserve the robot's orientation at execution start")
    else:
        print(f"  fixed orientation: {tuple(orientation)} deg (explicit override)")
    print(f"  workspace: {tuple(workspace)}")


def main():
    args = parse_args()
    if args.record_hz <= 0 or args.action_timeout <= 0 or args.waypoint_dwell < 0:
        raise ValueError("Recording rate and timeout must be positive; dwell cannot be negative.")

    points = parse_trajectory(args.trajectory)
    steps = validate_trajectory(points, args.workspace, args.max_step)
    print_summary(points, steps, args.orientation, args.workspace)

    if not args.execute:
        print("Validation only: no robot connection or motion occurred. Add --execute to run it.")
        return

    transport = None
    session_manager = None
    base = None
    try:
        transport, session_manager, base, base_cyclic = connect_robot(args)
        initial_feedback = read_feedback(base_cyclic)
        current = (
            initial_feedback["actual_x"],
            initial_feedback["actual_y"],
            initial_feedback["actual_z"],
        )
        if args.orientation is None:
            execution_orientation = (
                initial_feedback["actual_rx"],
                initial_feedback["actual_ry"],
                initial_feedback["actual_rz"],
            )
            orientation_source = "measured_at_execution_start"
        else:
            execution_orientation = tuple(args.orientation)
            orientation_source = "command_line_override"

        start_distance = euclidean(current, points[0])
        print(f"Current tool position: {current}")
        print(
            "Orientation held throughout trajectory: "
            f"{execution_orientation} deg ({orientation_source})"
        )
        print(f"Distance to first point: {start_distance:.4f} m")
        if start_distance > args.max_start_distance:
            raise RuntimeError(
                f"First point is {start_distance:.4f} m from the current tool position; "
                f"limit is {args.max_start_distance:.4f} m. Pre-position the robot safely."
            )

        print("Keep the emergency stop accessible and clear the robot workspace.")
        confirmation = input(f'Type "{CONFIRMATION_TEXT}" to move the robot: ').strip()
        if confirmation != CONFIRMATION_TEXT:
            print("Cancelled: confirmation text did not match.")
            return

        if args.gripper_position is not None:
            send_gripper(base, args.gripper_position)
            time.sleep(0.5)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = args.output_dir / f"{args.run_name}_{timestamp}"
        output_dir.mkdir(parents=True, exist_ok=False)
        csv_path = output_dir / "robot_feedback.csv"
        metadata_path = output_dir / "run_metadata.json"

        actuator_count = len(base_cyclic.RefreshFeedback().actuators)
        fieldnames = feedback_fieldnames(actuator_count)
        statuses = []
        sample_id = 0
        run_start = time.time()

        with csv_path.open("w", newline="") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
            writer.writeheader()
            for index, point in enumerate(points):
                print(f"Executing waypoint {index + 1}/{len(points)}: {point}")
                sample_id, status = execute_pose_and_record(
                    base=base,
                    base_cyclic=base_cyclic,
                    point=point,
                    orientation=execution_orientation,
                    waypoint_index=index,
                    timeout=args.action_timeout,
                    record_hz=args.record_hz,
                    writer=writer,
                    csv_file=csv_file,
                    run_start=run_start,
                    sample_id=sample_id,
                )
                statuses.append(status)
                print(f"Waypoint {index + 1}: {status}")
                if status != "end":
                    try:
                        base.Stop()
                    except Exception:
                        pass
                    raise RuntimeError(f"Waypoint {index + 1} finished with status: {status}")
                if args.waypoint_dwell:
                    time.sleep(args.waypoint_dwell)

        metadata = {
            "schema_version": 1,
            "run_name": args.run_name,
            "robot_ip": args.robot_ip,
            "trajectory_robot_base_m": [list(point) for point in points],
            "fixed_orientation_deg": list(execution_orientation),
            "orientation_source": orientation_source,
            "workspace_m": list(args.workspace),
            "max_step_m": args.max_step,
            "max_start_distance_m": args.max_start_distance,
            "gripper_position_command": args.gripper_position,
            "waypoint_statuses": statuses,
            "actuator_count": actuator_count,
            "record_hz": args.record_hz,
            "elapsed_s": time.time() - run_start,
            "feedback_csv": str(csv_path.resolve()),
        }
        metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        print(f"Trajectory complete. Results: {output_dir.resolve()}")
    except KeyboardInterrupt:
        if base is not None:
            try:
                base.Stop()
            except Exception:
                pass
        print("Interrupted; stop command sent.", file=sys.stderr)
        raise
    finally:
        if session_manager is not None:
            session_manager.CloseSession()
        if transport is not None:
            transport.disconnect()


if __name__ == "__main__":
    main()
