import cv2
import numpy as np

aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_250)
marker_id = 1
marker_size = 200

marker = cv2.aruco.generateImageMarker(aruco_dict, marker_id, marker_size)

# Add white border so detectors can isolate the black frame cleanly
border = 20
canvas = np.ones((marker_size + 2 * border, marker_size + 2 * border), dtype=np.uint8) * 255
canvas[border:border + marker_size, border:border + marker_size] = marker

cv2.imwrite("aruco_1.png", canvas)
