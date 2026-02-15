import cv2
import numpy as np
import os
from tqdm import tqdm
import matplotlib.pyplot as plt
from pathlib import Path

# -------------------- CONFIGURATION -----------------------

K = np.load(Path("./camera_params/mtx.npy")).astype(np.float64)

downscale = 2
scale_factor = 2.0 / float(downscale)

K[0, 0] *= scale_factor
K[1, 1] *= scale_factor
K[0, 2] *= scale_factor
K[1, 2] *= scale_factor

IMAGE_FOLDERS = [
    'images/Wall 1',
    'images/Wall 2',
    'images/Wall 3',
    'images/Wall 4'
]

# -------------------- UTILITIES ---------------------------

def downscale_image(img, factor):
    for _ in range(int(factor / 2)):
        img = cv2.pyrDown(img)
    return img


def find_features(img1, img2):
    gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

    sift = cv2.SIFT_create()
    kp1, des1 = sift.detectAndCompute(gray1, None)
    kp2, des2 = sift.detectAndCompute(gray2, None)

    bf = cv2.BFMatcher()
    matches = bf.knnMatch(des1, des2, k=2)

    good = [m for m, n in matches if m.distance < 0.7 * n.distance]

    pts1 = np.float32([kp1[m.queryIdx].pt for m in good])
    pts2 = np.float32([kp2[m.trainIdx].pt for m in good])

    return pts1, pts2


def triangulate(P1, P2, pts1, pts2):
    pts1 = pts1.T.astype(np.float32)
    pts2 = pts2.T.astype(np.float32)

    cloud = cv2.triangulatePoints(P1, P2, pts1, pts2)
    cloud /= cloud[3]
    return cloud


def reprojection_error(X, pts, Rt, K, homogenity=True):
    R = Rt[:, :3]
    t = Rt[:, 3]
    rvec, _ = cv2.Rodrigues(R)

    if homogenity:
        X = cv2.convertPointsFromHomogeneous(X.T)

    proj, _ = cv2.projectPoints(X, rvec, t, K, None)
    proj = proj[:, 0, :]

    error = cv2.norm(proj, pts, cv2.NORM_L2)
    return error / len(proj)


def solve_pnp(X, pts, K):
    if len(X) < 4 or len(pts) < 4:
        raise ValueError("PnP needs at least 4 correspondences")

    success, rvec, tvec, inliers = cv2.solvePnPRansac(
        X.astype(np.float32),
        pts.astype(np.float32),
        K,
        None
    )

    if not success:
        raise ValueError("PnP failed")

    R, _ = cv2.Rodrigues(rvec)
    return R, tvec


def common_points(pts1, pts2, pts3, threshold=6.0):
    idx1, idx2 = [], []

    for i in range(pts1.shape[0]):
        dist = np.linalg.norm(pts2 - pts1[i], axis=1)
        j = np.argmin(dist)
        if dist[j] < threshold:
            idx1.append(i)
            idx2.append(j)

    idx1 = np.array(idx1)
    idx2 = np.array(idx2)

    temp1 = np.delete(pts2, idx2, axis=0)
    temp2 = np.delete(pts3, idx2, axis=0)

    return idx1, idx2, temp1, temp2


def sample_colors(img, pts):
    h, w = img.shape[:2]
    colors = []

    for pt in pts:
        x, y = int(pt[0]), int(pt[1])
        x = np.clip(x, 0, w - 1)
        y = np.clip(y, 0, h - 1)
        colors.append(img[y, x])

    return np.array(colors)


def save_ply(points, colors, index):
    os.makedirs("Point_Cloud", exist_ok=True)

    points = points.reshape(-1, 3) * 200
    colors = colors.reshape(-1, 3)
    verts = np.hstack([points, colors])

    header = f"""ply
format ascii 1.0
element vertex {len(verts)}
property float x
property float y
property float z
property uchar blue
property uchar green
property uchar red
end_header
"""

    with open(f"Point_Cloud/sparse{index}.ply", "w") as f:
        f.write(header)
        np.savetxt(f, verts, "%f %f %f %d %d %d")

    print("Point cloud saved.")


# -------------------- MAIN PIPELINE -----------------------

def run_sfm(folder, index):

    print(f"\nProcessing: {folder}")

    images = sorted([
        f for f in os.listdir(folder)
        if f.lower().endswith(('.jpg', '.png'))
    ])

    if len(images) < 3:
        print("Not enough images.")
        return

    img0 = downscale_image(cv2.imread(os.path.join(folder, images[0])), downscale)
    img1 = downscale_image(cv2.imread(os.path.join(folder, images[1])), downscale)

    pts0, pts1 = find_features(img0, img1)

    E, mask = cv2.findEssentialMat(pts0, pts1, K, cv2.RANSAC, 0.999, 1.0)
    pts0 = pts0[mask.ravel() == 1]
    pts1 = pts1[mask.ravel() == 1]

    _, R, t, _ = cv2.recoverPose(E, pts0, pts1, K)

    Rt0 = np.hstack((np.eye(3), np.zeros((3, 1))))
    Rt1 = np.hstack((R, t))

    P1 = K @ Rt0
    P2 = K @ Rt1

    cloud = triangulate(P1, P2, pts0, pts1)
    print("Initial reprojection error:",
          reprojection_error(cloud, pts1, Rt1, K))

    X_total = cloud.T[:, :3]
    colors_total = sample_colors(img1, pts1)

    img_prev = img1
    pts_prev = pts1
    P_prev = P2

    for i in tqdm(range(2, len(images))):

        img_curr = downscale_image(
            cv2.imread(os.path.join(folder, images[i])),
            downscale
        )

        pts_match_prev, pts_match_curr = find_features(img_prev, img_curr)

        idx1, idx2, temp1, temp2 = common_points(
            pts_prev,
            pts_match_prev,
            pts_match_curr
        )

        if len(idx1) < 6:
            print("Not enough common points. Stopping.")
            break

        try:
            R_new, t_new = solve_pnp(
                X_total[idx1],
                pts_match_curr[idx2],
                K
            )
        except Exception as e:
            print("PnP failed:", e)
            break

        Rt_new = np.hstack((R_new, t_new))
        P_new = K @ Rt_new

        new_cloud = triangulate(P_prev, P_new, temp1, temp2)
        print("Reprojection error:",
              reprojection_error(new_cloud, temp2, Rt_new, K))

        new_cloud = new_cloud.T[:, :3]

        X_total = np.vstack((X_total, new_cloud))
        colors_total = np.vstack((
            colors_total,
            sample_colors(img_curr, temp2)
        ))

        img_prev = img_curr
        pts_prev = pts_match_curr
        P_prev = P_new

    save_ply(X_total, colors_total, index)
    print("Finished.")

# -------------------- ENTRY POINT -------------------------

if __name__ == "__main__":
    for idx, folder in enumerate(IMAGE_FOLDERS):
        run_sfm(folder, idx)

