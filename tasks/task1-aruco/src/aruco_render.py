import json
from pathlib import Path

import cv2
import numpy as np

TASK_ROOT = Path(__file__).resolve().parents[1]

CAMERA_PARAMS_PATH = TASK_ROOT / "output" / "camera_params.json"

ARUCO_VIDEO_PATH = TASK_ROOT / "data" / "aruco" / "aruco.mp4"

ARUCO_DICTIONARY = "DICT_4X4_50"
MARKER_LENGTH_METERS = 0.01

ARUCO_OUTPUT_VIDEO_PATH = TASK_ROOT / "output" / "aruco_result.mp4"

MODEL_PATH = TASK_ROOT / "res" / "models" / "african_head.obj"
OUTPUT_DIR = TASK_ROOT / "output"

# 从 JSON 文件中读取之前保存的相机标定参数，并将其转换为 NumPy 数组格式
def load_camera_params(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    camera_matrix = np.array(data["camera_matrix"], dtype=np.float32)
    dist_coeffs = np.array(data["dist_coeffs"], dtype=np.float32)
    return camera_matrix, dist_coeffs

# 加载一个简单的 OBJ 格式的 3D 模型文件，提取其中的顶点（v）和三角面（f），返回顶点列表和面列表
def load_obj(model_path):
    """Load the vertices and faces from a small OBJ model."""
    vertices: list[tuple[float, float, float]] = []
    faces: list[tuple[int, int, int]] = []

    for raw_line in Path(model_path).read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue

        if line.startswith("v "):
            parts = line.split()
            if len(parts) < 4:
                continue
            vertices.append((float(parts[1]), float(parts[2]), float(parts[3])))
            continue

        if line.startswith("f "):
            parts = line.split()[1:]
            if len(parts) < 3:
                continue

            indices: list[int] = []
            for token in parts:
                vertex_text = token.split("/")[0]
                if not vertex_text:
                    continue
                obj_index = int(vertex_text)
                if obj_index > 0:
                    indices.append(obj_index - 1)
                else:
                    indices.append(len(vertices) + obj_index)

            if len(indices) < 3:
                continue

            for i in range(1, len(indices) - 1):
                faces.append((indices[0], indices[i], indices[i + 1]))

    return vertices, faces

# 根据字典名称（字典的类型标识符，不是文件名）获取 OpenCV 中对应的 ArUco 字典对象
def get_aruco_dictionary(name):
    if not hasattr(cv2.aruco, name):
        raise ValueError(f"Unknown ArUco dictionary: {name}")
    return cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, name))

# 在一帧图像中检测 ArUco 标记，返回检测到的角点坐标和对应的 ID
def detect_markers(frame, dictionary):
    if hasattr(cv2.aruco, "ArucoDetector"):
        detector = cv2.aruco.ArucoDetector(dictionary)
        corners, ids, _ = detector.detectMarkers(frame)
    else:
        corners, ids, _ = cv2.aruco.detectMarkers(frame, dictionary)
    return corners, ids

# 生成 ArUco 标记的四个角点在物体局部坐标系中的 3D 坐标，原点是标记的中心
def create_marker_object_points(marker_length_meters):
    half = marker_length_meters * 0.5
    return np.array(
        [
            [-half, half, 0.0],
            [half, half, 0.0],
            [half, -half, 0.0],
            [-half, -half, 0.0],
        ],
        dtype=np.float32,
    )

# 检查 PnP 解算得到的位姿结果（旋转向量 rvec 和平移向量 tvec）是否有效
def _is_valid_pose_result(result):
    if result is None:
        return False
    if not isinstance(result, tuple) or len(result) != 2:
        return False
    rvec, tvec = result
    rvec = np.asarray(rvec)
    tvec = np.asarray(tvec)
    return rvec.size == 3 and tvec.size == 3 and np.all(np.isfinite(rvec)) and np.all(np.isfinite(tvec))

"""通过 PnP算法,根据 ArUco 标记的图像角点和已知的物理尺寸，计算出标记相对于相机的位姿(旋转向量 rvec 和平移向量 tvec)"""
def estimate_marker_pose(marker_corners, marker_length_meters, camera_matrix, dist_coeffs):
    object_points = create_marker_object_points(marker_length_meters)
    # 处理角点形状,Ensure marker_corners is (4,2)
    if marker_corners.ndim == 3 and marker_corners.shape[0] == 1:
        corners_2d = marker_corners[0].reshape(4, 2)
    else:
        corners_2d = marker_corners.reshape(4, 2)

    # 调用 solvePnP
    success, rvec, tvec = cv2.solvePnP(
        object_points,
        corners_2d,
        camera_matrix,
        dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE
    )

    if not success:
        raise RuntimeError("solvePnP failed for the detected marker")

    if not _is_valid_pose_result((rvec, tvec)):
        raise RuntimeError("solvePnP returned invalid pose parameters")

    return rvec, tvec

"""将加载的 3D 模型渲染到当前帧上，使其看起来像是附着在 ArUco 标记上并悬浮于其上方"""
def render_virtual_object(frame, rvec, tvec, camera_matrix, dist_coeffs, vertices, faces):
     # Convert vertices to numpy array (N,3)
    vertices_np = np.array(vertices, dtype=np.float32) #将顶点列表转为 NumPy 数组

    # 计算模型的包围盒与最大尺寸
    min_xyz = np.min(vertices_np, axis=0) # (min_x, min_y, min_z)
    max_xyz = np.max(vertices_np, axis=0)
    bbox_size = max_xyz - min_xyz
    max_dim = max(bbox_size)

    # 希望模型的最大维度约为标记边长的 80%，这样模型能正好放在标记上方而不超出
    target_size = MARKER_LENGTH_METERS * 0.8
    scale = target_size / max_dim if max_dim > 0 else 1.0

    # 将模型居中并缩放
    center = (min_xyz + max_xyz) / 2.0
    vertices_scaled = (vertices_np - center) * scale

    # 组合旋转：先绕 Y 轴转 90 度，再绕 X 轴转 90 度
    angle_y = np.pi / 2
    cos_y = np.cos(angle_y)
    sin_y = np.sin(angle_y)
    Ry = np.array([
        [cos_y, 0, sin_y],
        [0, 1, 0],
        [-sin_y, 0, cos_y]
    ], dtype=np.float32)

    angle_x = np.pi / 2
    cos_x = np.cos(angle_x)
    sin_x = np.sin(angle_x)
    Rx = np.array([
        [1, 0, 0],
        [0, cos_x, -sin_x],
        [0, sin_x, cos_x]
    ], dtype=np.float32)

    # 先应用 Y 旋转，再应用 X 旋转（注意矩阵乘法的顺序：先 Y 后 X 等价于 R = Rx @ Ry）
    R = Rx @ Ry
    vertices_scaled = vertices_scaled @ R.T



    # 为了让模型看起来“浮在”标记上方，沿 Z 轴正方向平移一段距离（标记边长的 30%）
    translate_z = MARKER_LENGTH_METERS * 0.3
    vertices_scaled += np.array([0.0, 0.0, translate_z], dtype=np.float32)

    # 利用当前的相机位姿（rvec, tvec）和内参，将每个世界坐标系的 3D 点转换成图像上的像素坐标
    projected, _ = cv2.projectPoints(
        vertices_scaled, rvec, tvec, camera_matrix, dist_coeffs
    )
    # projected 形状为 (N, 1, 2)，其中 N 是顶点数。需要将其转换为 (N, 2) 的整数坐标
    projected = projected.squeeze(axis=1).astype(np.int32)

    # 绘制每个三角形面
    for (i0, i1, i2) in faces: #遍历所有三角形面，取出三个顶点对应的 2D 坐标
        pt0 = tuple(projected[i0])
        pt1 = tuple(projected[i1])
        pt2 = tuple(projected[i2])

        # 用 cv2.line 画出三角形的三条边，颜色为绿色 (0,255,0)，线宽 2 像素
        cv2.line(frame, pt0, pt1, (0, 255, 0), 2)
        cv2.line(frame, pt1, pt2, (0, 255, 0), 2)
        cv2.line(frame, pt2, pt0, (0, 255, 0), 2)

#对于一帧图像，检测其中的 ArUco 标记，然后在每个标记位置绘制检测框并渲染 3D 模型，最后返回处理后的图像
def process_frame(frame, dictionary, camera_matrix, dist_coeffs, vertices, faces):
    output = frame.copy()
    corners, ids = detect_markers(frame, dictionary)

    if ids is None or len(ids) == 0:
        return output
    # 在 output 上绘制检测到的标记框（通常是绿色边框和标记 ID 文字）
    cv2.aruco.drawDetectedMarkers(output, corners, ids)

    for marker_corners, _ in zip(corners, ids):
        rvec, tvec = estimate_marker_pose(
            marker_corners,
            MARKER_LENGTH_METERS,
            camera_matrix,
            dist_coeffs,
        )
        render_virtual_object(
            output,
            rvec,
            tvec,
            camera_matrix,
            dist_coeffs,
            vertices,
            faces,
        )

    return output

# 从视频文件逐帧读取图像，对每一帧调用 process_frame 进行 ArUco 标记检测与 3D 模型渲染，
# 然后将处理后的帧写入输出视频文件，并实时显示在窗口中，直到用户按 ESC 键或视频结束。
def run_aruco_render(dictionary, camera_matrix, dist_coeffs, capture, vertices, faces):
    ok, frame = capture.read()
    if not ok:
        raise SystemExit("Cannot read the first frame from the source.")

    height, width = frame.shape[:2]
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(ARUCO_OUTPUT_VIDEO_PATH),
        cv2.VideoWriter_fourcc(*"mp4v"),
        30.0,
        (width, height),
    )

    try:
        while ok:
            result = process_frame(frame, dictionary, camera_matrix, dist_coeffs, vertices, faces)
            writer.write(result)
            cv2.imshow("aruco", result)

            if cv2.waitKey(1) & 0xFF == 27:
                break

            ok, frame = capture.read()
    finally:
        writer.release()
        capture.release()
        cv2.destroyAllWindows()

    print(f"Saved video result to: {ARUCO_OUTPUT_VIDEO_PATH}")


def main():
    if not CAMERA_PARAMS_PATH.exists():
        raise SystemExit(f"Camera parameters not found: {CAMERA_PARAMS_PATH}")

    camera_matrix, dist_coeffs = load_camera_params(CAMERA_PARAMS_PATH)
    vertices, faces = load_obj(MODEL_PATH)
    dictionary = get_aruco_dictionary(ARUCO_DICTIONARY)
    capture = cv2.VideoCapture(str(ARUCO_VIDEO_PATH)) #打开视频文件进行读取

    if not capture.isOpened():
        raise SystemExit(f"Cannot open video: {ARUCO_VIDEO_PATH}")

    run_aruco_render(dictionary, camera_matrix, dist_coeffs, capture, vertices, faces)


if __name__ == "__main__":
    main()
