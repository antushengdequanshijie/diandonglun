import cv2
import numpy as np

# 在原图中选取车厢四个点（图像坐标）
img_pts = np.array([
    [
        142,
        187
    ],
    [
        896,
        287
    ],
    [
        1045,
        1099
    ],
    [
        139,
        995
    ]
], dtype=np.float32)

# BEV 的实际尺寸（例如车厢宽 2.5m，长 4m，以 cm 做单位）
width = 700
height = 700
bev_pts = np.array([
    [0, 0],
    [width, 0],
    [width, height],
    [0, height]
], dtype=np.float32)

# 计算单应性矩阵
H, _ = cv2.findHomography(img_pts, bev_pts, cv2.RANSAC)
np.save("test_data/mid.npy", H)
img = cv2.imread("test_data/mid.jpg")
H = np.load("test_data/mid.npy")

bev = cv2.warpPerspective(img, H, (width, width))
bev_rot = cv2.rotate(bev, cv2.ROTATE_180)
cv2.imwrite("test_data/mid_bev.jpg", bev)

