import time
import threading

from kortex_api.TCPTransport import TCPTransport
from kortex_api.RouterClient import RouterClient
from kortex_api.SessionManager import SessionManager
from kortex_api.autogen.client_stubs.BaseClientRpc import BaseClient
from kortex_api.autogen.messages import Session_pb2, Base_pb2

ROBOT_IP = "192.168.1.10"
USERNAME = "admin"
PASSWORD = "admin"


def connect():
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
    return transport, session_manager, base


def wait_action(base, timeout=20):
    event = threading.Event()

    def callback(notification):
        if notification.action_event in [
            Base_pb2.ACTION_END,
            Base_pb2.ACTION_ABORT
        ]:
            event.set()

    handle = base.OnNotificationActionTopic(
        callback,
        Base_pb2.NotificationOptions()
    )

    finished = event.wait(timeout)
    base.Unsubscribe(handle)
    return finished


def move_cartesian(base, x, y, z, rx, ry, rz):
    mode = Base_pb2.ServoingModeInformation()
    mode.servoing_mode = Base_pb2.SINGLE_LEVEL_SERVOING
    base.SetServoingMode(mode)

    action = Base_pb2.Action()
    action.name = "safe_cartesian_move"

    pose = action.reach_pose.target_pose
    pose.x = x
    pose.y = y
    pose.z = z
    pose.theta_x = rx
    pose.theta_y = ry
    pose.theta_z = rz

    base.ExecuteAction(action)

    if not wait_action(base):
        raise RuntimeError("Cartesian action timeout or no completion event")


def close_gripper(base, value=0.8):
    cmd = Base_pb2.GripperCommand()
    cmd.mode = Base_pb2.GRIPPER_POSITION

    finger = cmd.gripper.finger.add()
    finger.finger_identifier = 1
    finger.value = value

    base.SendGripperCommand(cmd)
    time.sleep(2)


if __name__ == "__main__":
    transport = None
    session_manager = None

    try:
        transport, session_manager, base = connect()

        move_cartesian(base, x=0.60, y=0.062, z=0.085, rx=157.5, ry=3.9, rz=93.3)
        close_gripper(base, 0.8)

    finally:
        if session_manager:
            session_manager.CloseSession()
        if transport:
            transport.disconnect()