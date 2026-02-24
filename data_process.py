import os
import json
import cv2

# 输入与输出路径
data_root = "../data/yolo/night"                # 根目录（包含两个子文件夹）
output_dir = "../data/yolo/output_crops"       # 截图输出目录
os.makedirs(output_dir, exist_ok=True)

def process_json(json_path):
    # 读取 JSON
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # 处理 shapes
    for shape in data.get("shapes", []):
        # 将 label 统一置为 "1"
        if shape.get("label") != "1":
            shape["label"] = "1"

        # 获取坐标点
        points = shape.get("points", [])
        if len(points) != 2:
            continue  # 只处理矩形

        (x1, y1), (x2, y2) = points
        x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])

        # 拼接图片路径
        image_name = data.get("imagePath", "")
        img_path = os.path.join(os.path.dirname(json_path), image_name)

        if not os.path.exists(img_path):
            print(f"[警告] 找不到图像文件: {img_path}")
            continue

        # 读取图像
        img = cv2.imread(img_path)
        if img is None:
            print(f"[错误] 无法读取图像: {img_path}")
            continue

        # 截取 ROI
        crop = img[y1:y2, x1:x2]

        # 输出文件名
        base_name = os.path.splitext(image_name)[0]
        save_name = f"{base_name}_{x1}_{y1}_{x2}_{y2}.jpg"
        save_path = os.path.join(output_dir, save_name)

        cv2.imwrite(save_path, crop)
        print(f"✅ 已保存: {save_path}")

def main():
    for root, dirs, files in os.walk(data_root):
        for file in files:
            if file.endswith(".json"):
                json_path = os.path.join(root, file)
                process_json(json_path)

if __name__ == "__main__":
    main()
