"""Task 2 MNIST-board detector helpers with student TODO extension points.

This file belongs to Task 2. The simulator runner imports it so that a Task 2
implementation can be tested both offline and inside the Unity simulator.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import cv2
import numpy as np

from simulator_client.protocol import Matrix3x3
from model import classify_mnist_digit

Point2D = tuple[float, float]
CornerSet = tuple[Point2D, Point2D, Point2D, Point2D] # 定义一个类型别名，表示四个角点的集合
RgbPixel = tuple[int, int, int] # 定义一个类型别名，表示一个 RGB 像素值
ImageLike = np.ndarray # 定义一个类型别名，表示一个图像，NumPy 数组都可以视为图像
WARP_OUTPUT_SIZE = 128 # 透视变换后裁剪图像的尺寸（128×128），model文件的preprocess_mnist_crop函数会将其缩放到 28×28 以供分类器使用
MNIST_INNER_RATIO = 0.69 #在裁剪时，将检测到的红色边框四边形向内收缩的比例，可调整

# 数据类，表示轴对齐的矩形框，包含 x, y, width, height 和中心点 center。用于描述目标板的大致位置。
@dataclass(frozen=True)
class BoundingBox:
    x: float
    y: float
    width: float
    height: float

    @property
    def center(self) -> Point2D:
        return (self.x + self.width * 0.5, self.y + self.height * 0.5)

# 表示一个完整的检测结果，包含数字类别、置信度、边界框、角点坐标，以及可选的 PnP 结果（旋转向量 rvec 和平移向量 tvec）
@dataclass
class Detection:
    class_id: int
    confidence: float
    bbox: BoundingBox
    corners: CornerSet
    rvec: object | None = None
    tvec: object | None = None

# 根据四个角点计算最小外接轴对齐矩形
def _bbox_from_corners(corners: Sequence[Point2D]) -> BoundingBox:
    if len(corners) != 4:
        raise ValueError(f"Expected 4 corners, got {len(corners)}")

    # 使用列表推导式提取所有角点的 x 坐标和 y 坐标
    xs = [float(point[0]) for point in corners]
    ys = [float(point[1]) for point in corners]
    min_x = min(xs)
    max_x = max(xs)
    min_y = min(ys)
    max_y = max(ys)
    return BoundingBox(
        x=min_x,
        y=min_y,
        width=max_x - min_x + 1.0, # 因为像素坐标是离散的，从 min_x 到 max_x（包含两端）的像素数要 + 1
        height=max_y - min_y + 1.0,
    )

# 根据角点计算裁剪区域
def _crop_bounds(corners: Sequence[Point2D], image_width: int, image_height: int) -> tuple[int, int, int, int]:
    bbox = _bbox_from_corners(corners)
    x0 = max(0, min(image_width, int(np.floor(bbox.x)))) # 计算裁剪区域的左上角坐标，确保在图像范围内，并大于0
    y0 = max(0, min(image_height, int(np.floor(bbox.y))))
    x1 = max(0, min(image_width, int(np.ceil(bbox.x + bbox.width))))
    y1 = max(0, min(image_height, int(np.ceil(bbox.y + bbox.height))))
    return x0, y0, x1, y1

# 接收原图和角点候选列表，返回裁剪后的图像列表。
# 对每个检测到的目标板四边形区域（透视畸变的红色边框），通过透视变换将其校正为正视图，并裁剪出内部的数字区域
# 输出固定尺寸（128×128）的归一化图像列表，供 MNIST 分类器使用
def crop_bbox(image: np.ndarray, corner_candidates: Sequence[Sequence[Point2D]]) -> list[np.ndarray]:
    
    crops: list[np.ndarray] = []
    for corners in corner_candidates: #遍历每个候选角点
        if len(corners) != 4:
            continue

        # 将角点坐标转换为 NumPy 数组
        src = np.array(corners, dtype=np.float32)

        # 将检测到的红色边框四边形的四个角点向内收缩
        # 避免透视变换后图像中包含红色边框，只保留数字部分
        center = np.mean(src, axis=0) # 四边形的中心
        src = center + (src - center) * MNIST_INNER_RATIO 

        # 定义透视变换的目标四边形坐标
        dst = np.array(
            [
                [0, 0],
                [WARP_OUTPUT_SIZE - 1, 0],
                [WARP_OUTPUT_SIZE - 1, WARP_OUTPUT_SIZE - 1],
                [0, WARP_OUTPUT_SIZE - 1],
            ],
            dtype=np.float32,
        )
        # 计算透视变换矩阵，只会将 src 区域内的像素映射到输出图像，去除了红色边框
        perspective = cv2.getPerspectiveTransform(src, dst) # 根据源四边形和目标四边形的对应点，计算 3×3 透视变换矩阵
        # 将原图中的四边形区域映射到 128×128 的正方形图像上
        warped = cv2.warpPerspective(
            image,
            perspective,
            (WARP_OUTPUT_SIZE, WARP_OUTPUT_SIZE),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0),
        )
        crops.append(warped)
    return crops

# 将四个无序角点排序为 左上 → 右上 → 右下 → 左下 的稳定顺序
def order_corners(corners: Sequence[Point2D]) -> CornerSet:
    """将四个角点排序为：左上、右上、右下、左下"""
    pts = np.array(corners, dtype=np.float32)
    # 按 x+y 排序，最小为左上，最大为右下
    s = pts.sum(axis=1)
    rect = np.zeros((4, 2), dtype=np.float32)
    rect[0] = pts[np.argmin(s)]   # 左上
    rect[2] = pts[np.argmax(s)]   # 右下
    # 按 x-y 排序，最小为右上，最大为左下
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]  # 右上
    rect[3] = pts[np.argmax(diff)]  # 左下
    return (tuple(rect[0]), tuple(rect[1]), tuple(rect[2]), tuple(rect[3]))


def detect_bbox(image: ImageLike, threshold: int = 200) -> list[CornerSet]:
    """
    从一张 BGR 图像中找出所有红色边框的四边形区域（目标板），提取其四个角点，
    并按“左上、右上、右下、左下”的顺序返回候选角点的列表
    """
    print("[DEBUG] detect_bbox called")

    if image.dtype != np.uint8:
        image = image.astype(np.uint8)

    # 转换到 HSV 色彩空间，便于提取红色区域
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)

    # 定义红色的两个色调范围
    lower_red1 = np.array([0, 30, 30])
    upper_red1 = np.array([15, 255, 255])
    lower_red2 = np.array([160, 30, 30])
    upper_red2 = np.array([180, 255, 255])

    # 根据两个红色范围，合并得到二值图像（在阈值内的像素为白色，其余黑色）
    mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
    mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
    mask = cv2.bitwise_or(mask1, mask2)

    # 形态学闭运算，填充红色区域中的小孔
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    # 查找轮廓，获取所有红色区域的外边界
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    print(f"[DEBUG] Found {len(contours)} contours")

    corner_candidates = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 500:          # 面积小于 500 像素的轮廓视为噪音，跳过
            print(f"[DEBUG] Skipped contour area={area} (too small)")
            continue
        # 计算轮廓的周长，并进行多边形逼近，得到近似的四边形
        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)

        if len(approx) != 4:    # 必须是四边形
            print(f"[DEBUG] Skipped non-quadrilateral, vertices={len(approx)}")
            continue
        if not cv2.isContourConvex(approx):
            print("[DEBUG] Skipped non-convex")
            continue

        # 检查边长比例，避免细长形
        pts = approx.reshape(4, 2)
        # 计算四边形的宽高比
        edges = [np.linalg.norm(pts[i] - pts[(i+1)%4]) for i in range(4)]
        edge_ratio = max(edges) / (min(edges) + 1e-6)
        if edge_ratio > 2.5:    # 求最长边与最短边的比值。如果比值过大（>2.5），丢弃
            print(f"[DEBUG] Skipped bad aspect ratio {edge_ratio:.2f}")
            continue

        corners = order_corners(pts)
        corner_candidates.append(corners)
        print(f"[DEBUG] Accepted candidate, area={area}, ratio={edge_ratio:.2f}")

    print(f"[DEBUG] Returning {len(corner_candidates)} candidates")
    return corner_candidates

# 全局缓存 MNIST 模型，避免重复加载
_MNIST_MODEL = None

# 全局缓存函数，确保 MNIST 分类模型只加载一次
def _get_mnist_model():
    global _MNIST_MODEL
    if _MNIST_MODEL is None:
        from model import load_mnist_model
        _MNIST_MODEL = load_mnist_model()
    return _MNIST_MODEL


def detect_mnist_board(image: ImageLike, threshold: int = 200) -> list[Detection]:
    """
    检测目标板并识别数字，返回所有有效的目标板检测信息 Detection 对象列表（不含 rvec/tvec)。
    """
    # 1. 检测候选角点
    corner_candidates = detect_bbox(image, threshold)

    # 2. 裁剪出透视校正后的数字区域
    crops = crop_bbox(image, corner_candidates)

    detections = []
    for corners, crop in zip(corner_candidates, crops):
        # 直接调用 classify_mnist_digit，只传入裁剪图，模型加载由函数内部处理（有缓存）
        class_id, confidence = classify_mnist_digit(crop)
        if confidence > 0.7:
            bbox = _bbox_from_corners(corners)
            detections.append(Detection(
                class_id=class_id,
                confidence=confidence,
                bbox=bbox,
                corners=corners,
            ))
    return detections


def solve_pnp(
    detections: Sequence[Detection],
    camera_matrix: Matrix3x3,
    board_width_meters: float,
    board_height_meters: float,
    dist_coeffs: Sequence[float] | None = None,
) -> list[Detection]:
    """
    对每个有效的 Detection 计算 rvec 和 tvec,返回填充后的检测结果列表。
    """
    half_w = board_width_meters / 2.0
    half_h = board_height_meters / 2.0

    # 目标板的四个角点（局部坐标系，顺序与 corners 一致）
    object_points = np.array([
        [-half_w, -half_h, 0],   # 左上
        [ half_w, -half_h, 0],   # 右上
        [ half_w,  half_h, 0],   # 右下
        [-half_w,  half_h, 0],   # 左下
    ], dtype=np.float32)

    camera_mat = np.array(camera_matrix, dtype=np.float64)
    if dist_coeffs is None:
        dist = np.zeros((4, 1), dtype=np.float64)
    else:
        dist = np.array(dist_coeffs, dtype=np.float64).reshape(-1, 1)

    result = []
    for det in detections:
        image_points = np.array(det.corners, dtype=np.float32)

        success, rvec, tvec = cv2.solvePnP(
            object_points, image_points, camera_mat, dist,
            flags=cv2.SOLVEPNP_ITERATIVE
        )

        if success:
            det.rvec = rvec
            det.tvec = tvec
            result.append(det)
        # 如果失败，跳过该检测（不加入结果）
    return result
