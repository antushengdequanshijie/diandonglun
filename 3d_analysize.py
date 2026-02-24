import cv2
import torch
import numpy as np
from transformers import DPTImageProcessor, DPTForDepthEstimation
from scipy.spatial import ConvexHull
import open3d as o3d


# ======================
# 1. 加载 HuggingFace 深度模型
# ======================
def load_depth_model_hf():
    processor = DPTImageProcessor.from_pretrained("Intel/dpt-large")
    model = DPTForDepthEstimation.from_pretrained("Intel/dpt-large")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()

    print(">>> 模型加载完成")
    return processor, model, device


# ======================
# 2. 深度推理
# ======================
def estimate_depth(img_rgb, processor, model, device):
    inputs = processor(images=img_rgb, return_tensors="pt").to(device)

    with torch.no_grad():
        outputs = model(**inputs)

    depth = outputs.predicted_depth

    depth = torch.nn.functional.interpolate(
        depth.unsqueeze(1),
        size=img_rgb.shape[:2],
        mode="bicubic",
        align_corners=False
    ).squeeze().cpu().numpy()

    depth = depth - depth.min()
    depth = depth / (depth.max() + 1e-6)

    return depth


# ======================
# 3. 深度图 + 单应性矩阵 → BEV 点云
# ======================
def depth_to_bev_pointcloud(depth, H, bev_size):
    h, w = depth.shape

    xs, ys = np.meshgrid(np.arange(w), np.arange(h))
    pix = np.stack([xs, ys, np.ones_like(xs)], axis=-1).reshape(-1, 3)

    pix_h = pix @ H.T
    pix_bev = pix_h[:, :2] / pix_h[:, 2:3]

    z = depth.reshape(-1, 1)

    pc_bev = np.concatenate([pix_bev, z], axis=1)

    pc_bev = pc_bev[
        (pc_bev[:, 0] >= 0) & (pc_bev[:, 0] < bev_size) &
        (pc_bev[:, 1] >= 0) & (pc_bev[:, 1] < bev_size)
    ]
    return pc_bev


# ======================
# 4. 偏载计算
# ======================
def compute_bias_bev(pc_bev, bev_width):
    left = pc_bev[pc_bev[:, 0] < bev_width / 2]
    right = pc_bev[pc_bev[:, 0] >= bev_width / 2]

    left = left[left[:, 2] > 0.01]
    right = right[right[:, 2] > 0.01]

    def vol(pts):
        if len(pts) < 30:
            return 0
        return ConvexHull(pts).volume

    vl = vol(left)
    vr = vol(right)
    v_max = max(vl, vr)
    bias = abs(vl - vr) / (v_max + 1e-6)

    return vl, vr, bias


# ======================
# 5. pc_bev 生成 2D 图像（用于保存 jpg）
# ======================
def render_pc_bev_as_image(pc_bev, bev_size):
    img = np.zeros((bev_size, bev_size), dtype=np.uint8)

    xs = pc_bev[:, 0].astype(int)
    ys = pc_bev[:, 1].astype(int)
    zs = pc_bev[:, 2]

    xs = np.clip(xs, 0, bev_size - 1)
    ys = np.clip(ys, 0, bev_size - 1)

    # 把深度映射到 0~255
    zs_norm = (zs - zs.min()) / (zs.max() - zs.min() + 1e-6)
    zs_255 = (zs_norm * 255).astype(np.uint8)

    img[ys, xs] = zs_255

    return img


# ======================
# 6. Open3D 点云可视化
# ======================
def visualize_pointcloud(pc, color=[0, 1, 0]):
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pc)
    pcd.colors = o3d.utility.Vector3dVector(np.tile(color, (pc.shape[0], 1)))
    o3d.visualization.draw_geometries([pcd])


def visualize_left_right(pc_bev, bev_width):
    left = pc_bev[pc_bev[:, 0] < bev_width / 2]
    right = pc_bev[pc_bev[:, 0] >= bev_width / 2]

    pc_l = o3d.geometry.PointCloud()
    pc_l.points = o3d.utility.Vector3dVector(left)
    pc_l.colors = o3d.utility.Vector3dVector(np.tile([1, 0, 0], (left.shape[0], 1)))

    pc_r = o3d.geometry.PointCloud()
    pc_r.points = o3d.utility.Vector3dVector(right)
    pc_r.colors = o3d.utility.Vector3dVector(np.tile([0, 0, 1], (right.shape[0], 1)))

    o3d.visualization.draw_geometries([pc_l, pc_r])


# ======================
# 7. 主程序
# ======================
if __name__ == "__main__":
    img = cv2.imread("test_data/mid.jpg")
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    processor, model, device = load_depth_model_hf()

    print(">>> 深度预测中...")
    depth = estimate_depth(img_rgb, processor, model, device)
    cv2.imwrite("test_data/mid_depth.jpg", (depth * 255).astype(np.uint8))

    H = np.load("test_data/mid.npy")
    bev_size = 700

    print(">>> 深度直接生成 BEV 点云...")
    pc_bev = depth_to_bev_pointcloud(depth, H, bev_size)

    print(">>> 偏载计算中...")
    vl, vr, bias = compute_bias_bev(pc_bev, bev_size)

    print("\n========== BEV 偏载分析结果 ==========")
    print(f"左侧体积: {vl:.3f}")
    print(f"右侧体积: {vr:.3f}")
    print(f"偏载程度(0~1): {bias:.3f}")
    print("====================================\n")

    # -------------------------
    # ⭐⭐ pc_bev 生成 2D 图像 ⭐⭐
    # -------------------------
    pc_bev_img = render_pc_bev_as_image(pc_bev, bev_size)
    cv2.imwrite("pc_bev_vis.jpg", pc_bev_img)

    mid = bev_size // 2
    # cv2.imwrite("pc_bev_left.jpg", pc_bev_img[:, :mid])
    # cv2.imwrite("pc_bev_right.jpg", pc_bev_img[:, mid:])

    # print("pc_bev_vis.jpg / 左右半图 已保存")/

    # -------------------------
    # Open3D 可视化
    # -------------------------
    # print(">>> 显示 BEV 点云（绿色）")
    # visualize_pointcloud(pc_bev, color=[0, 1, 0])
    #
    # print(">>> 显示左右点云（红=左，蓝=右）")
    # visualize_left_right(pc_bev, bev_size)
