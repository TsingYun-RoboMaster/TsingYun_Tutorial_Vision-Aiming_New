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
CornerSet = tuple[Point2D, Point2D, Point2D, Point2D]
RgbPixel = tuple[int, int, int]
ImageLike = np.ndarray
WARP_OUTPUT_SIZE = 128
MNIST_INNER_RATIO = 0.69


@dataclass(frozen=True)
class BoundingBox:
    x: float
    y: float
    width: float
    height: float

    @property
    def center(self) -> Point2D:
        return (self.x + self.width * 0.5, self.y + self.height * 0.5)


@dataclass
class Detection:
    class_id: int
    confidence: float
    bbox: BoundingBox
    corners: CornerSet
    rvec: object | None = None
    tvec: object | None = None


def _bbox_from_corners(corners: Sequence[Point2D]) -> BoundingBox:
    if len(corners) != 4:
        raise ValueError(f"Expected 4 corners, got {len(corners)}")

    xs = [float(point[0]) for point in corners]
    ys = [float(point[1]) for point in corners]
    min_x = min(xs)
    max_x = max(xs)
    min_y = min(ys)
    max_y = max(ys)
    return BoundingBox(
        x=min_x,
        y=min_y,
        width=max_x - min_x + 1.0,
        height=max_y - min_y + 1.0,
    )


def _crop_bounds(corners: Sequence[Point2D], image_width: int, image_height: int) -> tuple[int, int, int, int]:
    bbox = _bbox_from_corners(corners)
    x0 = max(0, min(image_width, int(np.floor(bbox.x))))
    y0 = max(0, min(image_height, int(np.floor(bbox.y))))
    x1 = max(0, min(image_width, int(np.ceil(bbox.x + bbox.width))))
    y1 = max(0, min(image_height, int(np.ceil(bbox.y + bbox.height))))
    return x0, y0, x1, y1


def crop_bbox(image: np.ndarray, corner_candidates: Sequence[Sequence[Point2D]]) -> list[np.ndarray]:
    crops: list[np.ndarray] = []
    for corners in corner_candidates:
        if len(corners) != 4:
            continue

        # `corners` are expected in LU, RU, RD, LD order.
        src = np.array(corners, dtype=np.float32)

        # Shrink the source quad toward its center so the warp removes the outer red border.
        center = np.mean(src, axis=0)
        src = center + (src - center) * MNIST_INNER_RATIO

        dst = np.array(
            [
                [0, 0],
                [WARP_OUTPUT_SIZE - 1, 0],
                [WARP_OUTPUT_SIZE - 1, WARP_OUTPUT_SIZE - 1],
                [0, WARP_OUTPUT_SIZE - 1],
            ],
            dtype=np.float32,
        )

        perspective = cv2.getPerspectiveTransform(src, dst)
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


def order_corners(corners: Sequence[Point2D]) -> CornerSet:
    # 把四个角点稳定排序为：左上(LU)、右上(RU)、右下(RD)、左下(LD)。
    # 经典方法：x+y 最小为左上、最大为右下；x-y 最小为左下、最大为右上。
    pts = np.asarray(corners, dtype=np.float32).reshape(-1, 2)
    if pts.shape[0] != 4:
        raise ValueError(f"Expected 4 corners, got {pts.shape[0]}")

    s = pts.sum(axis=1)
    diff = pts[:, 0] - pts[:, 1]
    lu = pts[int(np.argmin(s))]
    rd = pts[int(np.argmax(s))]
    ru = pts[int(np.argmax(diff))]
    ld = pts[int(np.argmin(diff))]
    return (
        (float(lu[0]), float(lu[1])),
        (float(ru[0]), float(ru[1])),
        (float(rd[0]), float(rd[1])),
        (float(ld[0]), float(ld[1])),
    )


def detect_bbox(image: ImageLike, threshold: int = 200) -> list[CornerSet]:
    # 检测红色目标板候选，返回每个候选的四个有序角点。
    # 输入按 RGB 约定处理（与 runner / 测试一致）。
    img = np.asarray(image, dtype=np.uint8)
    if img.ndim != 3 or img.shape[2] != 3:
        raise ValueError("detect_bbox expects an RGB image")

    r = img[:, :, 0].astype(np.int16)
    g = img[:, :, 1].astype(np.int16)
    b = img[:, :, 2].astype(np.int16)

    # 红色像素：R 通道高，且明显高于 G、B。
    red_mask = ((r >= threshold) & (r - g >= 60) & (r - b >= 60)).astype(np.uint8) * 255

    # 形态学闭运算填补边框缝隙，开运算去掉小噪点。
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_CLOSE, kernel)
    red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_OPEN, kernel)

    contours, _ = cv2.findContours(red_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    image_area = float(img.shape[0] * img.shape[1])
    corner_candidates: list[CornerSet] = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < max(100.0, image_area * 0.0005):  # 太小的忽略
            continue

        perimeter = cv2.arcLength(contour, True)
        polygon = cv2.approxPolyDP(contour, 0.04 * perimeter, True)
        if len(polygon) != 4 or not cv2.isContourConvex(polygon):
            continue

        pts = polygon.reshape(-1, 2)
        w = np.linalg.norm(pts[0] - pts[1])
        h = np.linalg.norm(pts[1] - pts[2])
        if w < 1 or h < 1:
            continue
        aspect = max(w, h) / min(w, h)
        if aspect > 4.0:  # 长宽比过于离谱的排除
            continue

        corner_candidates.append(order_corners([tuple(p) for p in pts]))

    return corner_candidates


def detect_mnist_board(image: ImageLike, threshold: int = 200, min_confidence: float = 0.5) -> list[Detection]:
    # 检测 + 分类 MNIST 目标板，返回置信度足够的 Detection 列表。
    candidates = detect_bbox(image, threshold=threshold)
    if not candidates:
        return []

    crops = crop_bbox(np.asarray(image, dtype=np.uint8), candidates)

    detections: list[Detection] = []
    for corners, crop in zip(candidates, crops):
        digit, confidence = classify_mnist_digit(crop)
        if confidence < min_confidence:
            continue
        detections.append(
            Detection(
                class_id=int(digit),
                confidence=float(confidence),
                bbox=_bbox_from_corners(corners),
                corners=corners,
            )
        )
    return detections


def solve_pnp(
    detections: Sequence[Detection],
    camera_matrix: Matrix3x3,
    board_width_meters: float,
    board_height_meters: float,
    dist_coeffs: Sequence[float] | None = None,
) -> list[Detection]:
    # 为每个有效 Detection 计算 rvec / tvec（板子坐标系原点在板中心，z 轴朝外）。
    half_w = board_width_meters / 2.0
    half_h = board_height_meters / 2.0
    # 角点顺序与 detection.corners 一致：LU, RU, RD, LD。
    object_points = np.array(
        [
            [-half_w, -half_h, 0.0],
            [half_w, -half_h, 0.0],
            [half_w, half_h, 0.0],
            [-half_w, half_h, 0.0],
        ],
        dtype=np.float32,
    )

    camera_array = np.asarray(camera_matrix, dtype=np.float64).reshape(3, 3)
    if dist_coeffs is None:
        dist_array = np.zeros((5, 1), dtype=np.float64)
    else:
        dist_array = np.asarray(dist_coeffs, dtype=np.float64).reshape(-1, 1)

    result: list[Detection] = []
    for detection in detections:
        image_points = np.asarray(detection.corners, dtype=np.float32).reshape(-1, 2)
        ok, rvec, tvec = cv2.solvePnP(
            object_points,
            image_points,
            camera_array,
            dist_array,
            flags=cv2.SOLVEPNP_IPPE_SQUARE,
        )
        if not ok:
            continue
        detection.rvec = rvec
        detection.tvec = tvec
        result.append(detection)
    return result
