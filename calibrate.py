import cv2
import numpy as np

# printed board length in meters
SQUARES_X = 5
SQUARES_Y = 7
SQUARE_LENGTH = 0.030
MARKER_LENGTH = 0.022
ARUCO_DICT = cv2.aruco.DICT_6X6_250

dictionary = cv2.aruco.getPredefinedDictionary(ARUCO_DICT)
board = cv2.aruco.CharucoBoard(
    (SQUARES_X, SQUARES_Y), SQUARE_LENGTH, MARKER_LENGTH, dictionary
)
detector = cv2.aruco.CharucoDetector(board)

# uncomment to save a board image for printing
# board_img = board.generateImage((1000, 1400), marginSize=40)
# cv2.imwrite("charuco_board.png", board_img)

cap = cv2.VideoCapture(0)
all_charuco_corners = []
all_charuco_ids = []
image_size = None

print("Press 'c' to capture a calibration frame (aim for 15-25 varied angles).")
print("Press 'q' when finished capturing to compute and save calibration.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    if image_size is None:
        image_size = (frame.shape[1], frame.shape[0])

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    charuco_corners, charuco_ids, marker_corners, marker_ids = detector.detectBoard(gray)

    display = frame.copy()
    if marker_ids is not None and len(marker_ids) > 0:
        cv2.aruco.drawDetectedMarkers(display, marker_corners, marker_ids)
    if charuco_ids is not None and len(charuco_ids) > 0:
        cv2.aruco.drawDetectedCornersCharuco(display, charuco_corners, charuco_ids)

    cv2.putText(
        display,
        f"Captured frames: {len(all_charuco_corners)} | 'c': capture, 'q': calibrate",
        (15, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (0, 255, 0),
        2,
    )
    cv2.imshow("ChArUco Calibration", display)

    key = cv2.waitKey(1) & 0xFF
    if key == ord("c"):
        # skip frames with too few corners
        if charuco_ids is not None and len(charuco_ids) >= 6:
            all_charuco_corners.append(charuco_corners)
            all_charuco_ids.append(charuco_ids)
            print(f"Captured frame #{len(all_charuco_corners)} ({len(charuco_ids)} corners)")
        else:
            print("Not enough corners detected. Adjust angle or lighting and try again.")
    elif key == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

if len(all_charuco_corners) < 10:
    raise RuntimeError("Capture at least 10-15 valid frames for reliable calibration.")

obj_points = []
img_points = []
for corners, ids in zip(all_charuco_corners, all_charuco_ids):
    obj_pts, img_pts = board.matchImagePoints(corners, ids)
    obj_points.append(obj_pts)
    img_points.append(img_pts)

ret, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
    obj_points, img_points, image_size, None, None
)

print(f"\nCalibration complete! Reprojection RMS error: {ret:.4f} px")
print("Camera Matrix:\n", camera_matrix)
print("Distortion Coefficients:\n", dist_coeffs.ravel())

np.savez("calibration.npz", camera_matrix=camera_matrix, dist_coeffs=dist_coeffs)
print("Saved to calibration.npz")

# per-frame error
for i, (obj_pts, img_pts) in enumerate(zip(obj_points, img_points)):
    img_pts_proj, _ = cv2.projectPoints(obj_pts, rvecs[i], tvecs[i], camera_matrix, dist_coeffs)
    error = np.linalg.norm(img_pts.reshape(-1, 2) - img_pts_proj.reshape(-1, 2), axis=1).mean()
    print(f"Frame {i+1} reprojection error: {error:.4f} px")
