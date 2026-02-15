import open3d as o3d
import csv
import numpy as np
import cv2

# Load point clouds from four different walls
wall1_cloud = o3d.io.read_point_cloud("./Point_Cloud/sparse0.ply")
wall2_cloud = o3d.io.read_point_cloud("./Point_Cloud/sparse1.ply")
wall3_cloud = o3d.io.read_point_cloud("./Point_Cloud/sparse2.ply")
wall4_cloud = o3d.io.read_point_cloud("./Point_Cloud/sparse3.ply") 

# Define rotation matrices for each wall
# Assuming each wall is oriented along the X, Y, or Z axis

def normalize_points(cloud):
    points = np.asarray(cloud.points)
    centroid = points.mean(axis=0)
    points -= centroid
    max_extent = np.max(np.linalg.norm(points, axis=1))
    points /= max_extent
    cloud.points = o3d.utility.Vector3dVector(points)
    return cloud

wall1_cloud = normalize_points(wall1_cloud)
wall2_cloud = normalize_points(wall2_cloud)
wall3_cloud = normalize_points(wall3_cloud)
wall4_cloud = normalize_points(wall4_cloud)

R_x_180 = np.array([
    [1, 0, 0],
    [0, -1, 0],
    [0, 0, -1]
])

rotations_y = [
    np.array([[-1, 0, 0],   # 180 degrees around Y-axis
              [0, 1, 0],
              [0, 0, -1]]),
    np.array([[0, 0, -1],   # -90 degrees around Y-axis
              [0, 1, 0],
              [1, 0, 0]]),
    np.eye(3),  # No rotation (0 degrees)
    np.array([[0, 0, 1],    # 90 degrees around Y-axis
              [0, 1, 0],
              [-1, 0, 0]]),
]

rotations = [R_x_180 @ R_y for R_y in rotations_y]
distance = 0
translations = [
    np.array([0, 0, 0]),   
    np.array([0.78, 0, 0.45]),
    np.array([0.25, 0, 0.62]),  
    np.array([-0.25, 0, 0.15])
]


transformation_matrices = [np.column_stack((np.vstack((r, [0, 0, 0])), np.hstack((t, 1)))) for r, t in zip(rotations, translations)]

wall1_cloud.transform(transformation_matrices[0])
wall2_cloud.transform(transformation_matrices[1])
wall3_cloud.transform(transformation_matrices[2])
wall4_cloud.transform(transformation_matrices[3])

combined_cloud = wall1_cloud + wall2_cloud + wall3_cloud + wall4_cloud 

ply_header = '''ply
    format ascii 1.0
    element vertex %(vert_num)d
    property float x
    property float y
    property float z
    property uchar blue
    property uchar green
    property uchar red
    end_header
    '''

verts = np.hstack([combined_cloud.points, np.asarray(combined_cloud.colors) * 255])

with open('./Point_Cloud/output.ply', 'w') as f:
    f.write(ply_header % dict(vert_num=len(verts)))
    np.savetxt(f, verts, '%f %f %f %d %d %d')




