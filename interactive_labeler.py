"""
多标签交互式图片标注工具（基于 OpenCV）

功能：
- 在窗口中显示图片，支持键盘交互式标注
- 按键说明：
  * 0~9 ：为当前图片添加一个标签（可多选）
  * 空格 / Enter ：确认当前图片标注并进入下一张
  * b ：撤销上一个添加的标签
  * s ：跳过当前图片（不记录）
  * q 或 ESC ：退出并保存日志
- 已标注图片自动跳过：程序启动时会读取 CSV 文件，跳过已标注图片，支持断点续标
- 多标签支持：同一图片可添加多个标签（标签间用分号 ';' 记录）
- 标注记录：
  * 结果保存至 CSV 文件，格式为：
        timestamp, relpath, label
        2025-10-27T03:00:00Z, subdir/img001.jpg, 0;3;7
  * 每行表示一张图片及其对应的所有标签
- 可选模式：
  * move 模式：移动文件到对应类别目录（默认）
  * copy 模式：复制文件到对应类别目录（保留原文件）

运行环境：
- 需要安装 OpenCV（pip install opencv-python）
- 需在带 GUI 的环境下运行（例如 Windows、X11、Wayland 等）

示例用法：
    python labeler.py --img-dir ./images --out-root ./classified --out-csv labels.csv --num-classes 10 --copy
"""

from __future__ import annotations

import argparse
import csv
import shutil
from datetime import datetime
from pathlib import Path
from typing import List, Tuple


def safe_move(src: Path, dst: Path) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    final = dst
    if not final.exists():
        shutil.move(str(src), str(final))
        return final
    stem = dst.stem
    suffix = dst.suffix
    i = 1
    while True:
        candidate = dst.parent / f"{stem}_{i}{suffix}"
        if not candidate.exists():
            shutil.move(str(src), str(candidate))
            return candidate
        i += 1


def safe_copy(src: Path, dst: Path) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    final = dst
    if not final.exists():
        shutil.copy2(str(src), str(final))
        return final
    stem = dst.stem
    suffix = dst.suffix
    i = 1
    while True:
        candidate = dst.parent / f"{stem}_{i}{suffix}"
        if not candidate.exists():
            shutil.copy2(str(src), str(candidate))
            return candidate
        i += 1


def write_log_row(csv_path: Path, relpath: str, label: str) -> None:
    header = not csv_path.exists()
    with csv_path.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        if header:
            writer.writerow(["timestamp", "relpath", "label"])
        writer.writerow([datetime.utcnow().isoformat(), relpath, label])


def gather_files(img_dir: Path, patterns: List[str], recursive: bool) -> List[Path]:
    files: List[Path] = []
    for pat in patterns:
        if recursive:
            files.extend(sorted(img_dir.rglob(pat)))
        else:
            files.extend(sorted(img_dir.glob(pat)))
    # remove directories and duplicates
    seen = set()
    out = []
    for p in files:
        if p.is_file() and p.name not in seen:
            seen.add(p.name)
            out.append(p)
    return out


def run_labeler(
    img_dir: Path,
    out_root: Path,
    csv_path: Path,
    patterns: List[str],
    recursive: bool,
    copy_mode: bool,
    num_classes: int = 10,
):
    try:
        import cv2
    except Exception as e:
        print("需要安装 OpenCV (pip install opencv-python)。错误：", e)
        return 2

    files = gather_files(img_dir, patterns, recursive)
    if not files:
        print("未找到图片文件，检查路径和模式。")
        return 1

    # === 加载已标注的图片列表（断点续标） ===
    annotated = set()
    if csv_path.exists():
        import csv
        with csv_path.open("r", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                if "relpath" in row:
                    annotated.add(row["relpath"])
        print(f"已标注图片数量: {len(annotated)}（将自动跳过）")

    window = "labeler"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)

    print("按键说明:")
    print("  0~9 = 添加一个标签（可多选）")
    print("  Enter/空格 = 确认当前图片并进入下一张")
    print("  b = 撤销上一个标签")
    print("  q/ESC = 退出")

    history: List[Tuple[str, str]] = []  # (relpath, label)
    i = 0

    while i < len(files):
        p = files[i]
        relpath = str(p.relative_to(img_dir))

        # === 自动跳过已标注图片 ===
        if relpath in annotated:
            print(f"已标注，跳过: {relpath}")
            i += 1
            continue

        img = cv2.imread(str(p))
        if img is None:
            print(f"无法读取图片，跳过: {p}")
            i += 1
            continue

        labels: List[str] = []

        while True:
            disp = img.copy()
            h, w = img.shape[:2]
            max_dim = 1200
            if max(h, w) > max_dim:
                scale = max_dim / max(h, w)
                disp = cv2.resize(disp, (int(w * scale), int(h * scale)))

            cv2.putText(disp, f"{p.name}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.putText(disp, f"{i+1}/{len(files)}", (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 1)
            cv2.putText(disp, f"Labels: {','.join(labels)}", (10, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            cv2.imshow(window, disp)

            key = cv2.waitKey(0) & 0xFF

            if 48 <= key <= 57:  # 0~9
                label = chr(key)
                if int(label) >= num_classes:
                    print(f"标签 {label} 超出范围 0~{num_classes-1}")
                    continue
                if label not in labels:
                    labels.append(label)
                    history.append((relpath, label))
                    print(f"添加标签 {label}")

            elif key in (ord("b"), ord("B")):
                if labels:
                    removed = labels.pop()
                    print(f"撤销标签: {removed}")
                else:
                    print("当前图片无标签可撤销")

            elif key in (13, 32):  # Enter 或 空格
                if labels:
                    write_log_row(csv_path, relpath, ";".join(labels))
                    annotated.add(relpath)
                    print(f"记录 {p.name}: {labels}")
                else:
                    print(f"跳过未标注图片: {p.name}")
                i += 1
                break

            elif key in (ord("q"), 27):
                print("退出，保存日志。")
                cv2.destroyAllWindows()
                return 0

            else:
                print("未识别按键:", key)

    cv2.destroyAllWindows()
    return 0





def main(argv=None):
    p = argparse.ArgumentParser(description="多类别交互式图片标注工具（移动或复制到 0~9 目录）")
    p.add_argument("--img-dir", default="../data/yolo/night/pos", help="包含图片的目录")
    p.add_argument("--out-root", default="../data/classify/night", help="输出目录，内部自动创建 0~9 子目录")
    p.add_argument("--out-csv", default="../data/classify/day/labels.csv", help="记录标签的 csv 文件路径")
    p.add_argument("--patterns", nargs="*", default=["*.jpg", "*.jpeg", "*.png", "*.bmp"], help="图片后缀")
    p.add_argument("--recursive", action="store_true", help="递归查找图片")
    p.add_argument("--copy", action="store_true", help="复制文件到目标而不是移动（保留原文件）")
    p.add_argument("--num-classes", type=int, default=10, help="类别数量（默认10，对应 0~9）")
    args = p.parse_args(argv)

    img_dir = Path(args.img_dir)
    out_root = Path(args.out_root)
    csv_path = Path(args.out_csv)
    # out_root.mkdir(parents=True, exist_ok=True)

    return run_labeler(img_dir, out_root, csv_path, args.patterns, args.recursive, args.copy, args.num_classes)



if __name__ == "__main__":
    raise SystemExit(main())
