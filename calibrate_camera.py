import cv2
import numpy as np
import os
import glob

np.set_printoptions(suppress=True)

CHECKERBOARD = (6, 9)
criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

objpoints = []
imgpoints = []

objp = np.zeros((CHECKERBOARD[1] * CHECKERBOARD[0], 3), np.float32)
objp[:, :2] = np.mgrid[0:CHECKERBOARD[0], 0:CHECKERBOARD[1]].T.reshape(-1, 2)

images = glob.glob('./images/chessboard/*.JPG')
if len(images) == 0:
    print("No images found. Check the path and file extension.")
    exit()

for fname in images:
    img = cv2.imread(fname)
    img = cv2.pyrDown(img)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    ret, corners = cv2.findChessboardCorners(gray, (CHECKERBOARD[1], CHECKERBOARD[0]), None)
    if ret:
        objpoints.append(objp.copy())
        corners2 = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
        imgpoints.append(corners2)

        img = cv2.drawChessboardCorners(img, CHECKERBOARD, corners2, ret)
        cv2.imshow('img', img)
        cv2.waitKey(500)
    else:
        print(f"Checkerboard corners not found in image {fname}")

cv2.destroyAllWindows()

print(f"Number of object points: {len(objpoints)}")
print(f"Number of image points: {len(imgpoints)}")

if len(objpoints) > 0 and len(imgpoints) > 0:
    ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(objpoints, imgpoints, gray.shape[::-1], None, None)
    
    print("ret: \n")
    print(ret)
    print("Camera matrix : \n")
    print(mtx)
    print("dist : \n")
    print(dist)
    print("rvecs : \n")
    print(rvecs)
    print("tvecs : \n")
    print(tvecs)

    if not os.path.exists("./camera_params"):
        os.makedirs("./camera_params")
    
    np.save("./camera_params/ret", ret)
    np.save("./camera_params/mtx", mtx)
    np.save("./camera_params/dist", dist)
    np.save("./camera_params/rvecs", rvecs)
    np.save("./camera_params/tvecs", tvecs)
else:
    print("Not enough points for calibration.")
