import json
from pathlib import Path

import cv2
import numpy as np

TASK_ROOT = Path(__file__).resolve().parents[1] #获取当前文件所在目录的父目录

CALIBRATION_IMAGES_DIR = TASK_ROOT / "data" / "calibration"

# glob通配符
CALIBRATION_IMAGE_GLOB = "*.jpg"

CALIBRATION_TARGET_TYPE = "chessboard"
PATTERN_SIZE = (9, 6)      # 内角点数量: 横向9个，纵向6个
SQUARE_SIZE_METERS = 0.026     # 方格边长，单位米

CAMERA_PARAMS_PATH = TASK_ROOT / "output" / "camera_params.json" #标定结果的保存位置

#返回一个按文件名排序的列表，包含所有位于标定图片文件夹中、符合指定扩展名的图片文件路径
def list_calibration_images():
    return sorted(Path(CALIBRATION_IMAGES_DIR).glob(CALIBRATION_IMAGE_GLOB))


def create_board_points(pattern_size, square_size_meters):
    """生成棋盘格角点的三维坐标(世界坐标系,Z=0)"""
    cols, rows = pattern_size  # cols: 横向角点数, rows: 纵向角点数
    points = np.zeros((cols * rows, 3), dtype=np.float32)  #创建一个全零的 NumPy 数组，形状为 (总角点数, 3)
    # 计算当前角点在 points 数组中的一维索引，采用行优先顺序：先排完第0行所有列，再排第1行，依此类推
    for row in range(rows):
        for col in range(cols):
            idx = row * cols + col
            points[idx, 0] = col * square_size_meters   # x
            points[idx, 1] = row * square_size_meters   # y
            # points[idx, 2] = 0  # z 已经为零
    return points


def detect_calibration_points(gray_image, pattern_size):
    """检测棋盘格角点并亚像素精化"""
    # CALIB_CB_ADAPTIVE_THRESH 表示使用自适应阈值来二值化图像，有助于应对不均匀光照
    # CALIB_CB_NORMALIZE_IMAGE 表示在二值化前先对图像进行归一化（调整对比度）
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE #定义检测标志位
    # 在灰度图 gray_image 中查找棋盘格内角点,返回值found 是布尔值，corners 是检测到的角点坐标
    found, corners = cv2.findChessboardCorners(gray_image, pattern_size, flags)
    if not found: #如果没找到棋盘格
        return False, np.array([])
    # 亚像素精化,stop_criteria定义了亚像素精化的停止准则
    # TERM_CRITERIA_EPS 表示精度达到阈值0.001时停止，TERM_CRITERIA_MAX_ITER 表示达到最大迭代次数30时停止。
    stop_criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001) #满足其一即停止
    #对初步检测到的角点进行亚像素精化，(5, 5) 是常用的搜索窗口的半尺寸，(-1, -1) 表示没有死区，即整个窗口的所有像素都参与计算
    #精化后的结果返回给 refined，形状与 corners 相同，但坐标更精确
    refined = cv2.cornerSubPix(gray_image, corners, (5, 5), (-1, -1), stop_criteria)
    return True, refined


def _is_valid_calibration_result(result):
    """校验相机标定返回的结果是否有效"""
    if result is None:
        return False
    if not isinstance(result, tuple) or len(result) != 2: #检查 result 是否为元组且长度为 2
        return False
    #将元组中的两个元素分别赋值给 camera_matrix 和 dist_coeffs，并将它们转换为 NumPy 数组
    camera_matrix, dist_coeffs = result
    camera_matrix = np.asarray(camera_matrix)
    dist_coeffs = np.asarray(dist_coeffs)
    return (
        camera_matrix.shape == (3, 3) #检查 内参矩阵 是否为 3x3 的矩阵
        and dist_coeffs.size >= 4 #检查 畸变系数向量 是否至少包含 4 个元素（常见的畸变系数数量）
        and np.all(np.isfinite(camera_matrix))  #确保内参矩阵中的所有值都是有限数
        and np.all(np.isfinite(dist_coeffs))  
        and abs(float(camera_matrix[2, 2])) > 1e-12 #确保内参矩阵的 (2,2) 元素非零，否则矩阵奇异
    )


def calibrate_camera(object_points, image_points, image_size):
    """调用 OpenCV 进行相机标定"""
    # object_points: 一个列表，长度等于成功检测到棋盘格的图片数量，每个元素是一张图片中所有棋盘格角点的三维世界坐标，形状为 (N, 3)
    # image_points: 同样长度的列表，每个元素是对应图片中检测到的二维图像坐标
    # image_size: (width, height)，表示图像的宽度和高度（像素）
    # 两个 None：分别是初始内参矩阵和畸变系数（如果不提供，OpenCV 会自动初始化）
    # ret: 一个布尔值，是标定的均方根误差，成功时为正数
    # rvecs 每张图片的旋转向量（外参），列表；tvecs 每张图片的平移向量（外参），列表
    ret, camera_matrix, dist_coeffs, rvecs, tvecs = cv2.calibrateCamera(
        object_points, image_points, image_size, None, None
    )
    if not ret or not _is_valid_calibration_result((camera_matrix, dist_coeffs)):
        raise RuntimeError("Camera calibration failed or produced invalid parameters.")
    return camera_matrix, dist_coeffs


def save_camera_params(camera_matrix, dist_coeffs, image_size, output_path):
    """将相机标定得到的内参矩阵、畸变系数和图像尺寸保存为一个 JSON 文件"""
    output_path.parent.mkdir(parents=True, exist_ok=True) #获取输出文件的父目录，并创建该目录（如果不存在的话）
    data = {
        "image_width": int(image_size[0]),
        "image_height": int(image_size[1]),
        "camera_matrix": camera_matrix.tolist(), #将 NumPy 数组转换为 Python 列表（.tolist()）
        "dist_coeffs": dist_coeffs.reshape(-1).tolist(), #.reshape(-1) 将任意形状展平为一维数组
    }
    output_path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def main():
    image_paths = list_calibration_images()
    if not image_paths: #如果为空
        raise SystemExit(f"No calibration images found in {CALIBRATION_IMAGES_DIR} matching {CALIBRATION_IMAGE_GLOB}")

    board_points = create_board_points(PATTERN_SIZE, SQUARE_SIZE_METERS)

    object_points = []
    image_points = []
    image_size = None

    for image_path in image_paths:
        image = cv2.imread(str(image_path)) #读取彩色图像（BGR 顺序）

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) #转换为灰度图
        #从灰度图的 shape 获取图像尺寸，但要求所有标定图片必须来自同一相机且分辨率完全一致，否则image_size只取最后一张图片
        image_size = (gray.shape[1], gray.shape[0]) 

        found, points = detect_calibration_points(gray, PATTERN_SIZE)
        if not found:
            print(f"Skip image without valid points: {image_path.name}")
            continue

        object_points.append(board_points.copy()) #将三维点 board_points 的副本加入 object_points 列表
        image_points.append(points) #将检测到的二维点 points 加入 image_points 列表
        print(f"Use image: {image_path.name}")

    if not object_points:
        raise SystemExit("No valid calibration images were collected.")

    camera_matrix, dist_coeffs = calibrate_camera(object_points, image_points, image_size)
    save_camera_params(camera_matrix, dist_coeffs, image_size, CAMERA_PARAMS_PATH)

    print(f"Saved camera parameters to: {CAMERA_PARAMS_PATH}")


if __name__ == "__main__":
    main()
