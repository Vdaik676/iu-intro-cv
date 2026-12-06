# -*- coding: utf-8 -*-
"""Калибровка камеры, метрология на плоскости и стереореконструкция."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def read_image(path):
    image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError('Не удалось прочитать ' + str(path))
    return image


def board_points(columns, rows, square_m):
    """Внутренние углы шахматки: row-major, все расстояния в метрах."""
    columns, rows = int(columns), int(rows)
    if columns < 2 or rows < 2 or not np.isfinite(square_m) or square_m <= 0:
        raise ValueError('Некорректные размеры шахматной доски')
    xx, yy = np.meshgrid(np.arange(columns), np.arange(rows))
    return np.column_stack((xx.ravel(), yy.ravel(), np.zeros(columns * rows))).astype(np.float32) * float(square_m)


def reprojection_errors(objects, images, K, distortion, rvecs, tvecs):
    """Для каждой позы sqrt(mean(||проекция-наблюдение||²)), в пикселях."""
    if not (len(objects) == len(images) == len(rvecs) == len(tvecs)):
        raise ValueError('Количество поз и наблюдений различается')
    errors = []
    for obj, obs, rvec, tvec in zip(objects, images, rvecs, tvecs):
        projected, _ = cv2.projectPoints(np.asarray(obj, np.float32), rvec, tvec, K, distortion)
        observed = np.asarray(obs, np.float64).reshape(-1, 2)
        projected = projected.reshape(-1, 2)
        if observed.shape != projected.shape or len(observed) == 0:
            raise ValueError('Некорректные соответствия точек')
        errors.append(np.sqrt(np.mean(np.sum((projected - observed) ** 2, axis=1))))
    return np.asarray(errors, dtype=np.float64)


def calibrate(objects, images, image_size):
    """Вернуть RMS, K, dist, rvecs, tvecs, per_image; image_size=(W,H)."""
    if len(objects) < 3 or len(objects) != len(images):
        raise ValueError('Для калибровки необходимо минимум три позы')
    size = tuple(int(v) for v in image_size)
    if len(size) != 2 or min(size) <= 0:
        raise ValueError('Некорректное разрешение')
    object_pts = [np.asarray(p, np.float32).reshape(-1, 3) for p in objects]
    image_pts = [np.asarray(p, np.float32).reshape(-1, 1, 2) for p in images]
    if any(len(o) < 4 or len(o) != len(i) for o, i in zip(object_pts, image_pts)):
        raise ValueError('Неполные или несовпадающие наборы углов')
    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(object_pts, image_pts, size, None, None)
    errors = reprojection_errors(object_pts, image_pts, K, dist, rvecs, tvecs)
    return float(rms), K, dist, rvecs, tvecs, errors


def plane_measure(pixels, K, distortion, rvec, tvec):
    """Луч из пикселя пересечь с Z=0 доски; вернуть точки в СК доски (метры)."""
    uv = np.asarray(pixels, dtype=np.float64).reshape(-1, 1, 2)
    K = np.asarray(K, dtype=np.float64)
    rvec = np.asarray(rvec, dtype=np.float64).reshape(3, 1)
    tvec = np.asarray(tvec, dtype=np.float64).reshape(3)
    normalized = cv2.undistortPoints(uv, K, distortion).reshape(-1, 2)
    rays_camera = np.column_stack((normalized, np.ones(len(normalized))))
    rotation, _ = cv2.Rodrigues(rvec)
    rays_world = rays_camera @ rotation
    camera_center = -rotation.T @ tvec
    denom = rays_world[:, 2]
    if np.any(np.abs(denom) < 1e-12):
        raise ValueError('Луч параллелен плоскости шахматной доски')
    distances = -camera_center[2] / denom
    if np.any(distances <= 0):
        raise ValueError('Плоскость находится за камерой')
    points = camera_center + distances[:, None] * rays_world
    points[:, 2] = 0.0
    return points


def disparity_metrics(prediction, truth, valid):
    """bad-2.0 в %, RMSE в px; маска GT обязательна, невалидный prediction — ошибка."""
    predicted = np.asarray(prediction, np.float64)
    expected = np.asarray(truth, np.float64)
    mask = np.asarray(valid, dtype=bool)
    if predicted.shape != expected.shape or mask.shape != expected.shape:
        raise ValueError('Формы массивов не совпадают')
    gt_mask = mask & np.isfinite(expected)
    count = int(gt_mask.sum())
    if count == 0:
        raise ValueError('Валидные пиксели эталона отсутствуют')
    available = gt_mask & np.isfinite(predicted) & (predicted > 0)
    coverage = int(available.sum()) / count * 100.0
    bad = gt_mask & ~available
    bad[available] = np.abs(predicted[available] - expected[available]) > 2.0
    rmse = None
    if np.count_nonzero(available) == count:
        rmse = float(np.sqrt(np.mean((predicted[gt_mask] - expected[gt_mask]) ** 2)))
    return dict(valid_pixels=count, bad2_pct=float(np.count_nonzero(bad) * 100.0 / count),
                rmse_px=rmse, coverage_pct=float(coverage))


def stereo_depth(disparity, focal_px, baseline_m, doffs=0.0):
    """Z=fB/(d+doffs); неизвестная/неположительная диспаратность → NaN."""
    if not (np.isfinite(focal_px) and focal_px > 0 and np.isfinite(baseline_m)
            and baseline_m > 0 and np.isfinite(doffs)):
        raise ValueError('Некорректные параметры стереокамеры')
    d = np.asarray(disparity, dtype=np.float64)
    depth = np.full(d.shape, np.nan, dtype=np.float64)
    ok = np.isfinite(d) & (d > 0) & (d + doffs > 0)
    depth[ok] = focal_px * baseline_m / (d[ok] + doffs)
    return depth


def sgbm(left, right, num_disparities=32, block_size=5):
    """Вход — ректифицированная пара. OpenCV fixed point /16 → пиксели."""
    if num_disparities <= 0 or num_disparities % 16 != 0:
        raise ValueError('num_disparities должен быть положительным и кратным 16')
    if block_size < 1 or block_size % 2 == 0:
        raise ValueError('block_size должен быть положительным нечётным')
    if left.shape[:2] != right.shape[:2] or left.shape[1] <= num_disparities + block_size:
        raise ValueError('Некорректный размер стереопары')
    def gray(im):
        if im.ndim == 2:
            return np.ascontiguousarray(im, dtype=np.uint8)
        return cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    left_gray, right_gray = gray(left), gray(right)
    matcher = cv2.StereoSGBM_create(
        minDisparity=0, numDisparities=int(num_disparities), blockSize=int(block_size),
        P1=8 * block_size ** 2, P2=32 * block_size ** 2,
        disp12MaxDiff=1, uniquenessRatio=5, speckleWindowSize=0,
        speckleRange=2, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
    disparity = matcher.compute(left_gray, right_gray).astype(np.float32) / 16.0
    disparity[disparity <= 0] = np.nan
    return disparity


def point_cloud(depth, K):
    """Плотное XYZ в системе левой камеры; пиксели отсчитываются от (0,0)."""
    z = np.asarray(depth, dtype=np.float64)
    if z.ndim != 2:
        raise ValueError('Глубина должна быть двумерным массивом')
    K = np.asarray(K, dtype=np.float64)
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    if fx <= 0 or fy <= 0:
        raise ValueError('Некорректная калибровочная матрица')
    v, u = np.indices(z.shape)
    cloud = np.stack(((u - cx) * z / fx, (v - cy) * z / fy, z), axis=-1)
    cloud[~np.isfinite(z) | (z <= 0)] = np.nan
    return cloud


def write_ply(path, xyz, colors):
    valid = np.isfinite(xyz).all(axis=-1)
    points, rgb = xyz[valid], colors[valid][:, ::-1]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'w', encoding='utf-8', newline='\n') as f:
        f.write('ply\nformat ascii 1.0\nelement vertex %d\n' % len(points))
        f.write('property float x\nproperty float y\nproperty float z\n')
        f.write('property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n')
        for p, c in zip(points, rgb):
            f.write('%.6f %.6f %.6f %d %d %d\n' % (*p, *c))


def detect_board(folder, columns, rows, square_m):
    objects, images, names, size = [], [], [], None
    for p in sorted(Path(folder).glob('*')):
        if p.suffix.lower() not in ('.png', '.jpg', '.jpeg'):
            continue
        gray = cv2.cvtColor(read_image(p), cv2.COLOR_BGR2GRAY)
        current = (gray.shape[1], gray.shape[0])
        if size is not None and current != size:
            raise ValueError('Все фото калибровки должны иметь один размер')
        size = current
        ok, corners = cv2.findChessboardCornersSB(gray, (columns, rows))
        if not ok:
            ok, corners = cv2.findChessboardCorners(gray, (columns, rows),
                            cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
            if ok:
                corners = cv2.cornerSubPix(gray, corners, (5, 5), (-1, -1),
                         (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001))
        if ok:
            objects.append(board_points(columns, rows, square_m))
            images.append(corners)
            names.append(p.name)
    return objects, images, size, names


def calibration_report(objects, images, size, max_error=None):
    before = calibrate(objects, images, size)
    keep = np.ones(len(objects), bool) if max_error is None else before[-1] <= max_error
    if keep.sum() < 3:
        raise ValueError('После отбраковки осталось меньше трёх поз')
    selected = calibrate([o for o,k in zip(objects,keep) if k],
                         [p for p,k in zip(images,keep) if k], size)
    rms, K, distortion, rotations, translations, errors = selected
    return dict(rms_before=float(before[0]), rms_after=float(rms), K=K.tolist(),
                distortion=distortion.ravel().tolist(), per_image_before_px=before[-1].tolist(),
                per_image_after_px=errors.tolist(), kept_indices=np.flatnonzero(keep).tolist(),
                rvecs=[r.ravel().tolist() for r in rotations],
                tvecs_m=[t.ravel().tolist() for t in translations])


def main():
    parser = argparse.ArgumentParser(description='HW4: калибровка и 3D')
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('calibrate')
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument('--observations', help='NPZ: object_points, image_points, image_size')
    source.add_argument('--images', help='Папка фото шахматки')
    p.add_argument('--columns', type=int, default=7)
    p.add_argument('--rows', type=int, default=5)
    p.add_argument('--square-m', type=float, default=0.03)
    p.add_argument('--max-error', type=float)
    p.add_argument('-o', '--output', required=True)
    p = sub.add_parser('stereo')
    p.add_argument('sample', help='Папка left.png/right.png/gt.npz')
    p.add_argument('--num-disparities', type=int, default=32)
    p.add_argument('--block-size', type=int, default=5)
    p.add_argument('-o', '--output', required=True, help='Каталог результата')
    p = sub.add_parser('measure')
    p.add_argument('spec', help='JSON: K, distortion, rvec, tvec_m, pixels, truth_length_m')
    p = sub.add_parser('pose')
    p.add_argument('image')
    p.add_argument('--calibration', required=True, help='JSON из команды calibrate')
    p.add_argument('--columns', type=int, default=7)
    p.add_argument('--rows', type=int, default=5)
    p.add_argument('--square-m', type=float, default=0.03)
    p.add_argument('-o', '--output', required=True)
    args = parser.parse_args()
    if args.command == 'calibrate':
        if args.observations:
            with np.load(args.observations, allow_pickle=False) as data:
                objects, images, size = data['object_points'], data['image_points'], data['image_size']
        else:
            objects, images, size, _ = detect_board(args.images, args.columns, args.rows, args.square_m)
        result = calibration_report(objects, images, size, args.max_error)
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(result, indent=2), encoding='utf-8')
    elif args.command == 'stereo':
        folder = Path(args.sample)
        left, right = read_image(folder/'left.png'), read_image(folder/'right.png')
        with np.load(folder/'gt.npz', allow_pickle=False) as data:
            truth, valid, K = data['disparity'], data['valid'], data['K']
            baseline, doffs = float(data['baseline_m']), float(data['doffs'])
        disparity = sgbm(left, right, args.num_disparities, args.block_size)
        result = disparity_metrics(disparity, truth, valid)
        depth = stereo_depth(disparity, K[0,0], baseline, doffs)
        out = Path(args.output)
        out.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out/'result.npz', disparity=disparity, depth_m=depth)
        write_ply(out/'cloud.ply', point_cloud(depth, K), left)
        (out/'metrics.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    elif args.command == 'pose':
        data = json.loads(Path(args.calibration).read_text(encoding='utf-8'))
        K, distortion = np.float64(data['K']), np.float64(data['distortion'])
        gray = cv2.cvtColor(read_image(args.image), cv2.COLOR_BGR2GRAY)
        found, corners = cv2.findChessboardCornersSB(gray, (args.columns, args.rows))
        if not found:
            found, corners = cv2.findChessboardCorners(gray, (args.columns, args.rows),
                        cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
            if found:
                corners = cv2.cornerSubPix(gray, corners, (5, 5), (-1, -1),
                         (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001))
        if not found:
            raise ValueError('Доска не найдена на кадре измерения')
        objects = board_points(args.columns, args.rows, args.square_m)
        ok, rvec, tvec = cv2.solvePnP(objects, corners, K, distortion)
        if not ok:
            raise ValueError('solvePnP не нашёл позу')
        result = dict(K=K.tolist(), distortion=distortion.tolist(), rvec=rvec.ravel().tolist(),
                      tvec_m=tvec.ravel().tolist(), board_origin_distance_m=float(np.linalg.norm(tvec)),
                      reprojection_rms_px=float(reprojection_errors([objects], [corners], K,
                                               distortion, [rvec], [tvec])[0]))
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(result, indent=2), encoding='utf-8')
    else:
        data = json.loads(Path(args.spec).read_text(encoding='utf-8'))
        xyz = plane_measure(data['pixels'], np.float64(data['K']), np.float64(data['distortion']),
                            np.float64(data['rvec']), np.float64(data['tvec_m']))
        length = float(np.linalg.norm(xyz[1] - xyz[0]))
        result = dict(points_m=xyz.tolist(), length_m=length,
                      relative_error_pct=100*abs(length-data['truth_length_m'])/data['truth_length_m'],
                      board_origin_distance_m=float(np.linalg.norm(data['tvec_m'])))
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == '__main__':
    main()
