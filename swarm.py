import socket
import time
from itertools import permutations

import cv2
import numpy as np

# IPs printed by each ESP32 on the serial monitor
ROBOTS = {
    1: "10.0.0.175",
    2: "10.0.0.236",
    3: "10.0.0.224",
}
PORT = 4210

MARKER_SIZE = 0.05      # m
FORMATION_RADIUS = 0.20 # m, robot to center of the triangle
SAFE_DIST = 0.22        # m, robots closer than this push apart
GROUP_SPEED = 1     # m/s
MAX_LAG = 0.08          # m, group waits if a robot is this far behind
ARRIVE_DIST = 0.03      # m, stop when this close
RESTART_DIST = 0.06     # m, once stopped, stay stopped until this far away

K_DIST = 3.0
K_TURN = 0.5
MAX_FORWARD = 1       # motor commands are -1 to 1
MAX_TURN = 0.8
HEADING_DEADBAND = np.radians(8)  # ignore smaller heading errors
SPIN_ANGLE = np.radians(45)       # turn on the spot above this error
TURN_SCALE = {1: 1.0, 2: 1.0, 3: 0.4}  # lower this for a robot that oscillates

DISPLAY_SCALE = 1.5     # window size relative to the camera image

LOST_AFTER = 0.3        # s
SEND_EVERY = 0.05       # s

half = MARKER_SIZE / 2
obj_points = np.array([
    [-half,  half, 0],
    [ half,  half, 0],
    [ half, -half, 0],
    [-half, -half, 0],
], dtype=np.float32)

angles = np.radians([-90, 30, 150])
SLOTS = FORMATION_RADIUS * np.column_stack([np.cos(angles), np.sin(angles)])


def approx_camera(w, h):
    f = float(w)
    camera_matrix = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]])
    return camera_matrix, np.zeros((5, 1))


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def find_robots(frame, detector, camera_matrix, dist_coeffs):
    """Returns {id: (xy, z, heading)} in the camera frame and draws on frame."""
    found = {}
    corners, ids, _ = detector.detectMarkers(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    if ids is None:
        return found
    cv2.aruco.drawDetectedMarkers(frame, corners, ids)

    for c, marker_id in zip(corners, ids.flatten()):
        marker_id = int(marker_id)
        if marker_id not in ROBOTS:
            continue
        img_points = c.reshape(4, 2).astype(np.float32)
        ok, rvec, tvec = cv2.solvePnP(obj_points, img_points, camera_matrix, dist_coeffs,
                                      flags=cv2.SOLVEPNP_IPPE_SQUARE)
        if not ok:
            continue
        x, y, z = tvec.flatten()
        # top edge of the marker is the front of the robot
        forward = cv2.Rodrigues(rvec)[0][:, 1]
        heading = np.arctan2(forward[1], forward[0])
        found[marker_id] = (np.array([x, y]), z, heading)

        cv2.drawFrameAxes(frame, camera_matrix, dist_coeffs, rvec, tvec, MARKER_SIZE * 0.6)
        px, py = img_points[0].astype(int)
        cv2.putText(frame, f"ID:{marker_id} X:{x:.2f} Y:{y:.2f} Z:{z:.2f}m",
                    (int(px), max(int(py) - 12, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
    return found


def assign_slots(positions, center):
    """Pick the slot for each robot that needs the least driving."""
    ids = list(positions)
    best = min(permutations(range(len(SLOTS))),
               key=lambda p: sum(np.linalg.norm(positions[i] - center - SLOTS[s])
                                 for i, s in zip(ids, p)))
    return {i: SLOTS[s] for i, s in zip(ids, best)}


def robot_command(robot_id, positions, heading, target, stopped=False):
    pos = positions[robot_id]
    move = target - pos
    for other, p in positions.items():
        gap = np.linalg.norm(pos - p)
        if other != robot_id and 0 < gap < SAFE_DIST:
            move = move + 2 * (SAFE_DIST - gap) * (pos - p) / gap

    dist = np.linalg.norm(move)
    if dist < (RESTART_DIST if stopped else ARRIVE_DIST):
        return 0.0, 0.0

    # image y points down, so a positive error is a right turn
    err = wrap(np.arctan2(move[1], move[0]) - heading)
    turn = 0.0
    if abs(err) > HEADING_DEADBAND:
        turn = np.clip(K_TURN * err, -MAX_TURN, MAX_TURN) * TURN_SCALE[robot_id]
    if abs(err) > SPIN_ANGLE:
        forward = 0.0
    else:
        forward = min(K_DIST * dist, MAX_FORWARD) * np.cos(err)
        # the firmware boosts small commands, so never reverse a wheel while driving
        turn = np.clip(turn, -forward, forward)
    return float(forward + turn), float(forward - turn)


def step_center(center, goal, positions, slots, dt):
    lag = max(np.linalg.norm(center + slots[i] - positions[i]) for i in positions)
    to_goal = goal - center
    dist = np.linalg.norm(to_goal)
    if lag > MAX_LAG or dist < 1e-6:
        return center
    return center + to_goal / dist * min(GROUP_SPEED * dt, dist)


def clamp_goal(goal, z, camera_matrix):
    """Keep the whole formation inside the camera view."""
    f, cx, cy = camera_matrix[0, 0], camera_matrix[0, 2], camera_matrix[1, 2]
    room = np.array([cx, cy]) * z / f - FORMATION_RADIUS - MARKER_SIZE
    room = np.maximum(room, 0)
    return np.clip(goal, -room, room)


def to_pixel(xy, z, camera_matrix):
    f, cx, cy = camera_matrix[0, 0], camera_matrix[0, 2], camera_matrix[1, 2]
    return int(xy[0] * f / z + cx), int(xy[1] * f / z + cy)


def send(sock, robot_id, left, right):
    msg = f"{round(left * 100)},{round(right * 100)}".encode()
    try:
        sock.sendto(msg, (ROBOTS[robot_id], PORT))
    except OSError as e:
        print(f"robot {robot_id}: {e}")


def main():
    cap = cv2.VideoCapture(1)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    ret, frame = cap.read()
    if not ret:
        raise RuntimeError("Could not read from webcam.")
    h, w = frame.shape[:2]
    camera_matrix, dist_coeffs = approx_camera(w, h)

    detector = cv2.aruco.ArucoDetector(
        cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_250),
        cv2.aruco.DetectorParameters(),
    )
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    clicks = []

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            clicks.append((x / DISPLAY_SCALE, y / DISPLAY_SCALE))

    cv2.namedWindow("Swarm", cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback("Swarm", on_mouse)

    last_seen = {}
    stopped = {i: False for i in ROBOTS}
    running = False
    center = goal = slots = None
    last_time = time.monotonic()
    last_send = 0.0

    print("space: start/stop, click: set goal, q: quit")
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            now = time.monotonic()
            dt = min(now - last_time, 0.1)
            last_time = now

            for i, pose in find_robots(frame, detector, camera_matrix, dist_coeffs).items():
                last_seen[i] = (now, pose)
            poses = {i: p for i, (t, p) in last_seen.items() if now - t < LOST_AFTER}
            missing = [i for i in ROBOTS if i not in poses]
            commands = {i: (0.0, 0.0) for i in ROBOTS}

            if not missing:
                positions = {i: p[0] for i, p in poses.items()}
                z = float(np.mean([p[1] for p in poses.values()]))

                if clicks:
                    u, v = clicks[-1]
                    clicks.clear()
                    clicked = np.array([u - w / 2, v - h / 2]) * z / camera_matrix[0, 0]
                    goal = clamp_goal(clicked, z, camera_matrix)

                if running:
                    if center is None:
                        center = clamp_goal(np.mean(list(positions.values()), axis=0),
                                            z, camera_matrix)
                        slots = assign_slots(positions, center)
                    if goal is not None:
                        center = step_center(center, goal, positions, slots, dt)
                    for i in ROBOTS:
                        target = center + slots[i]
                        commands[i] = robot_command(i, positions, poses[i][2], target,
                                                    stopped[i])
                        stopped[i] = commands[i] == (0.0, 0.0)
                        cv2.circle(frame, to_pixel(target, z, camera_matrix), 6, (255, 0, 0), 2)
                if goal is not None:
                    cv2.drawMarker(frame, to_pixel(goal, z, camera_matrix), (0, 0, 255),
                                   cv2.MARKER_CROSS, 20, 2)

            if now - last_send >= SEND_EVERY:
                last_send = now
                for i, (left, right) in commands.items():
                    send(sock, i, left, right)

            status = "RUNNING" if running else "STOPPED"
            if missing:
                status += f" | can't see {missing}"
            cv2.putText(frame, status, (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
            cv2.imshow("Swarm", cv2.resize(frame, None, fx=DISPLAY_SCALE, fy=DISPLAY_SCALE))

            key = cv2.waitKey(1) & 0xFF
            if key == ord(" "):
                running = not running
                center = None
                stopped = {i: False for i in ROBOTS}
            elif key == ord("q"):
                break
    finally:
        for _ in range(3):
            for i in ROBOTS:
                send(sock, i, 0, 0)
            time.sleep(0.02)
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
