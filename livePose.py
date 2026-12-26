import cv2
import numpy as np

#data = np.load("calibration.npz")
#camera_matrix = data["camera_matrix"]
#dist_coeffs = data["dist_coeffs"]


# marker side length in meters (black square edge)
MARKER_SIZE = 0.05  # e.g., 5 cm = 0.05 m

# 3D object points of marker corners in the marker's local frame (Z = 0)
half = MARKER_SIZE / 2.0
obj_points = np.array([
    [-half,  half, 0.0], # top-left
    [ half,  half, 0.0], # top-right
    [ half, -half, 0.0], # bottom-right
    [-half, -half, 0.0], # bottom-left
], dtype=np.float32)

MARKER_SIZE = 0.05 # m

cap = cv2.VideoCapture(0)
ret, frame = cap.read()
if not ret:
    raise RuntimeError("Could not read from webcam.")

h, w = frame.shape[:2]
focal_length = float(w) # rough approx.
camera_matrix = np.array([
    [focal_length, 0.0, w / 2.0],
    [0.0, focal_length, h / 2.0],
    [0.0, 0.0, 1.0],
], dtype=np.float32)
dist_coeffs = np.zeros((5, 1), dtype=np.float32)

# ArUco detector
aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_250)
parameters = cv2.aruco.DetectorParameters()
detector = cv2.aruco.ArucoDetector(aruco_dict, parameters)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    corners, ids, _ = detector.detectMarkers(gray)

    if ids is not None:
        cv2.aruco.drawDetectedMarkers(frame, corners, ids)

        for i, marker_id in enumerate(ids.flatten()):
            img_points = corners[i].reshape(4, 2).astype(np.float32)

            # Estimate 3D pose (rvec = rotation, tvec = translation in m)
            success, rvec, tvec = cv2.solvePnP(
                obj_points,
                img_points,
                camera_matrix,
                dist_coeffs,
                flags=cv2.SOLVEPNP_IPPE_SQUARE,
            )

            if success:
                # Draw XYZ axes (Red = X, Green = Y, Blue = Z)
                cv2.drawFrameAxes(
                    frame, camera_matrix, dist_coeffs, rvec, tvec, MARKER_SIZE * 0.6
                )

                # Display ID and X, Y, Z pos relative to camera
                x, y, z = tvec.flatten()
                top_left = tuple(img_points[0].astype(int))
                label = f"ID:{marker_id} | X:{x:.2f} Y:{y:.2f} Z:{z:.2f}m"
                cv2.putText(
                    frame,
                    label,
                    (top_left[0], max(top_left[1] - 12, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 255, 0),
                    2,
                )

    cv2.imshow("ArUco ID & Pose", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
