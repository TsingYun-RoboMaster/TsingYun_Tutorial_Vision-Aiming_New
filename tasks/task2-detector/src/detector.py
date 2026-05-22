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
    pts = np.array(corners, dtype=np.float32)
    if pts.shape != (4, 2):
        raise ValueError(f"Expected 4 corners, got {pts.shape}")

    center = np.mean(pts, axis=0)
    angles = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
    sorted_pts = pts[np.argsort(angles)]

    top_two = sorted_pts[np.argsort(sorted_pts[:, 1])[:2]]
    bottom_two = sorted_pts[np.argsort(sorted_pts[:, 1])[2:]]

    top_left, top_right = sorted(top_two, key=lambda point: point[0])
    bottom_left, bottom_right = sorted(bottom_two, key=lambda point: point[0])

    return (
        (float(top_left[0]), float(top_left[1])),
        (float(top_right[0]), float(top_right[1])),
        (float(bottom_right[0]), float(bottom_right[1])),
        (float(bottom_left[0]), float(bottom_left[1])),
    )


def _build_red_mask(image_array: np.ndarray, threshold: int) -> np.ndarray:
    hsv = cv2.cvtColor(image_array, cv2.COLOR_BGR2HSV)
    lower_red1 = np.array([0, 80, 80], dtype=np.uint8)
    upper_red1 = np.array([10, 255, 255], dtype=np.uint8)
    lower_red2 = np.array([160, 80, 80], dtype=np.uint8)
    upper_red2 = np.array([180, 255, 255], dtype=np.uint8)

    red_mask = cv2.inRange(hsv, lower_red1, upper_red1) | cv2.inRange(hsv, lower_red2, upper_red2)
    if np.count_nonzero(red_mask) < 300:
        red_mask = np.max(image_array, axis=2) > threshold
        red_mask = red_mask.astype(np.uint8) * 255

    red_mask = cv2.GaussianBlur(red_mask, (5, 5), 0)
    red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7)), iterations=2)
    red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)), iterations=1)
    return red_mask


def detect_bbox(image: ImageLike, threshold: int = 200) -> list[CornerSet]:
    image_array = np.asarray(image)
    if image_array.ndim == 2:
        image_array = cv2.cvtColor(image_array, cv2.COLOR_GRAY2BGR)
    elif image_array.ndim == 3 and image_array.shape[2] == 4:
        image_array = cv2.cvtColor(image_array, cv2.COLOR_BGRA2BGR)

    red_mask = _build_red_mask(image_array, threshold)
    contours, _ = cv2.findContours(red_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    corner_candidates: list[CornerSet] = []

    for contour in contours:
        area = cv2.contourArea(contour)
        if area < 500:
            continue

        perimeter = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.02 * perimeter, True)

        if len(approx) == 4 and cv2.isContourConvex(approx):
            corners = [tuple(point[0].astype(float)) for point in approx]
        else:
            rect = cv2.minAreaRect(contour)
            corners = [tuple(point.astype(float)) for point in cv2.boxPoints(rect)]

        corners = order_corners(corners)
        bbox = _bbox_from_corners(corners)
        if bbox.width < 32 or bbox.height < 32:
            continue

        aspect_ratio = bbox.width / bbox.height
        if aspect_ratio < 0.4 or aspect_ratio > 2.5:
            continue

        corner_candidates.append(corners)

    return corner_candidates


def detect_mnist_board(image: ImageLike, threshold: int = 200) -> list[Detection]:
    corner_candidates = detect_bbox(image, threshold)
    crops = crop_bbox(image, corner_candidates)
    detections: list[Detection] = []

    for corners, crop in zip(corner_candidates, crops):
        class_id, confidence = classify_mnist_digit(crop)
        if confidence < 0.1:
            continue

        bbox = _bbox_from_corners(corners)
        detections.append(
            Detection(
                class_id=class_id,
                confidence=float(confidence),
                bbox=bbox,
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
    half_width = board_width_meters / 2.0
    half_height = board_height_meters / 2.0
    object_points = np.array(
        [
            [-half_width, -half_height, 0.0],
            [half_width, -half_height, 0.0],
            [half_width, half_height, 0.0],
            [-half_width, half_height, 0.0],
        ],
        dtype=np.float32,
    )

    camera_array = np.asarray(camera_matrix, dtype=np.float64)
    if camera_array.shape != (3, 3):
        raise ValueError("camera_matrix must be a 3x3 matrix")

    if dist_coeffs is None:
        dist_array = np.zeros((5, 1), dtype=np.float64)
    else:
        dist_array = np.asarray(dist_coeffs, dtype=np.float64).reshape(-1, 1)

    solved_detections: list[Detection] = []
    for detection in detections:
        image_points = np.array(detection.corners, dtype=np.float32)
        result = cv2.solvePnP(object_points, image_points, camera_array, dist_array, flags=cv2.SOLVEPNP_ITERATIVE)
        if len(result) == 3:
            success, rvec, tvec = result
        else:
            success, rvec, tvec, _ = result

        if not success:
            continue

        detection.rvec = rvec
        detection.tvec = tvec
        solved_detections.append(detection)

    return solved_detections
