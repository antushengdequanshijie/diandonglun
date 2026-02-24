import cv2
import json
import os

# -----------------------------
# 你想显示的屏幕大小（可改）
# -----------------------------
SCREEN_W = 1920
SCREEN_H = 1080

# 全局变量
points_scaled = []      # 在缩放图上点的坐标
scale = 1.0             # 缩放比例，用于反映射
img = None              # 显示用（缩放后）
img_ori = None          # 原图
window_name = "Select 4 Points"


def mouse_callback(event, x, y, flags, param):
    global points_scaled, img

    if event == cv2.EVENT_LBUTTONDOWN:
        if len(points_scaled) < 4:
            points_scaled.append((x, y))
            cv2.circle(img, (x, y), 6, (0, 255, 0), -1)
            cv2.putText(img, f"P{len(points_scaled)}", (x + 10, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
            cv2.imshow(window_name, img)


def save_points_json(json_path, points_original):
    data = {"points": points_original}
    with open(json_path, "w") as f:
        json.dump(data, f, indent=4)
    print(f"保存成功：{json_path}")


def select_points(image_path, json_out="points.json"):
    global img, img_ori, scale, points_scaled

    img_ori = cv2.imread(image_path)
    if img_ori is None:
        print("Error: cannot load image")
        return

    # -----------------------------
    # Step 1: 图像缩放
    # -----------------------------
    h, w = img_ori.shape[:2]
    scale = min(SCREEN_W / w, SCREEN_H / h)

    if scale < 1:
        img = cv2.resize(img_ori, (int(w * scale), int(h * scale)))
    else:
        scale = 1.0
        img = img_ori.copy()

    print(f"原始尺寸: {w}x{h}")
    print(f"显示尺寸: {img.shape[1]}x{img.shape[0]}")
    print(f"缩放比例 scale = {scale}")

    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(window_name, mouse_callback)
    cv2.imshow(window_name, img)

    print("请在图中依次点击 4 个点...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    # -----------------------------
    # Step 2: 把缩放后的点坐标映射回原图
    # -----------------------------
    points_original = []
    for (xs, ys) in points_scaled:
        xo = int(xs / scale)
        yo = int(ys / scale)
        points_original.append([xo, yo])

    print("缩放图坐标:", points_scaled)
    print("原图映射坐标:", points_original)

    # -----------------------------
    # Step 3: 保存到 JSON
    # -----------------------------
    save_points_json(json_out, points_original)


if __name__ == "__main__":
    select_points("test_data/mid.jpg", "test_data/mid.json")
