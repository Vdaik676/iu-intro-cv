
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np


def read_image(path):
    image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError('Не удалось прочитать изображение: ' + str(path))
    return image


def write_image(path, image):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(path.suffix, image)
    if not ok:
        raise ValueError('Ошибка кодирования: ' + str(path))
    encoded.tofile(path)


def normalize_points(points):
    """Нормализация Хартли: центроид 0, среднее расстояние sqrt(2)."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if len(points) < 2 or not np.isfinite(points).all():
        raise ValueError('Недостаточно корректных точек')
    centroid = points.mean(axis=0)
    shifted = points - centroid
    distance = np.linalg.norm(shifted, axis=1).mean()
    if distance <= 1e-12:
        raise ValueError('Совпадающие точки')
    scale = np.sqrt(2.0) / distance
    T = np.array([[scale, 0, -scale * centroid[0]],
                  [0, scale, -scale * centroid[1]],
                  [0, 0, 1]], dtype=np.float64)
    return shifted * scale, T


def dlt(src, dst):
    """Нормализованный DLT; H отображает src в dst, H[2,2]=1."""
    src = np.asarray(src, dtype=np.float64).reshape(-1, 2)
    dst = np.asarray(dst, dtype=np.float64).reshape(-1, 2)
    if len(src) != len(dst) or len(src) < 4:
        raise ValueError('DLT требует не менее четырёх пар точек')
    if not np.isfinite(src).all() or not np.isfinite(dst).all():
        raise ValueError('Координаты должны быть конечными')
    if np.linalg.matrix_rank(src - src.mean(0)) < 2 or np.linalg.matrix_rank(dst - dst.mean(0)) < 2:
        raise ValueError('Точки вырождены (лежат на прямой)')
    source, T_src = normalize_points(src)
    target, T_dst = normalize_points(dst)
    x, y = source.T
    u, v = target.T
    A = np.zeros((2 * len(src), 9), dtype=np.float64)
    A[0::2, :3] = -np.column_stack((x, y, np.ones(len(x))))
    A[0::2, 6:] = np.column_stack((u*x, u*y, u))
    A[1::2, 3:6] = -np.column_stack((x, y, np.ones(len(x))))
    A[1::2, 6:] = np.column_stack((v*x, v*y, v))
    _, singular, vt = np.linalg.svd(A, full_matrices=True)
    if len(singular) < 8 or singular[7] <= singular[0] * 1e-12:
        raise ValueError('Вырожденная система DLT')
    H_normalized = vt[-1].reshape(3, 3)
    H = np.linalg.inv(T_dst) @ H_normalized @ T_src
    if not np.isfinite(H).all() or abs(H[2, 2]) < 1e-12:
        raise ValueError('Не удалось нормировать гомографию')
    return H / H[2, 2]


def project(points, H):
    points = np.asarray(points, np.float64).reshape(-1, 2)
    q = np.column_stack([points, np.ones(len(points))]) @ np.asarray(H).T
    valid = np.abs(q[:, 2]) > 1e-12
    out = np.full((len(points), 2), np.inf)
    out[valid] = q[valid, :2] / q[valid, 2:3]
    return out


def ransac_homography(src, dst, threshold=3.0, iterations=500, seed=0):
    """Свой цикл RANSAC, свой DLT, маска инлаеров в исходном порядке."""
    src = np.asarray(src, dtype=np.float64).reshape(-1, 2)
    dst = np.asarray(dst, dtype=np.float64).reshape(-1, 2)
    if len(src) != len(dst) or len(src) < 4:
        raise ValueError('Недостаточно соответствий для RANSAC')
    rng = np.random.default_rng(seed)
    best_mask = np.zeros(len(src), dtype=bool)
    best_error = float('inf')
    best_H = None
    for _ in range(iterations):
        indices = rng.choice(len(src), size=4, replace=False)
        try:
            H = dlt(src[indices], dst[indices])
        except (ValueError, np.linalg.LinAlgError):
            continue
        err = np.linalg.norm(project(src, H) - dst, axis=1)
        inliers = np.isfinite(err) & (err <= threshold)
        score = int(inliers.sum())
        if score < 4:
            continue
        mean_error = float(err[inliers].mean())
        if score > best_mask.sum() or (score == best_mask.sum() and mean_error < best_error):
            best_mask, best_H, best_error = inliers, H, mean_error
    if best_H is None:
        raise ValueError('RANSAC не нашёл гомографию')
    
    for _ in range(3):
        try:
            H = dlt(src[best_mask], dst[best_mask])
        except (ValueError, np.linalg.LinAlgError):
            break
        err = np.linalg.norm(project(src, H) - dst, axis=1)
        updated = np.isfinite(err) & (err <= threshold)
        if updated.sum() < 4:
            break
        best_H = H
        if np.array_equal(updated, best_mask):
            return best_H, best_mask
        best_mask = updated
    return dlt(src[best_mask], dst[best_mask]), best_mask


def match_points(image1, image2, detector='sift', ratio=0.75):
    """SIFT/ORB и ratio test; вернуть две согласованные Nx2 матрицы."""
    if detector == 'sift':
        feature = cv2.SIFT_create()
        norm = cv2.NORM_L2
    elif detector == 'orb':
        feature = cv2.ORB_create(nfeatures=4000)
        norm = cv2.NORM_HAMMING
    else:
        raise ValueError('Неизвестный детектор')
    grey1 = cv2.cvtColor(image1, cv2.COLOR_BGR2GRAY) if image1.ndim == 3 else image1
    grey2 = cv2.cvtColor(image2, cv2.COLOR_BGR2GRAY) if image2.ndim == 3 else image2
    kp1, desc1 = feature.detectAndCompute(grey1, None)
    kp2, desc2 = feature.detectAndCompute(grey2, None)
    if desc1 is None or desc2 is None or len(desc2) < 2:
        raise ValueError('Нет достаточных признаков')
    knn = cv2.BFMatcher(norm).knnMatch(desc1, desc2, k=2)
    good = [pair[0] for pair in knn if len(pair) == 2 and pair[0].distance < ratio * pair[1].distance]
    if len(good) < 4:
        raise ValueError('Менее четырёх хороших соответствий')
    src = np.float64([kp1[m.queryIdx].pt for m in good])
    dst = np.float64([kp2[m.trainIdx].pt for m in good])
    return src, dst


def image_corners(image):
    h, w = image.shape[:2]
    return np.float64([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]])


def feather_blend(images, transforms):
    """H_i: кадр i → система первого кадра; чёрный цвет не означает пустоту."""
    if not images or len(images) != len(transforms):
        raise ValueError('Число изображений и матриц должно совпадать')
    all_corners = np.vstack([project(image_corners(img), H) for img, H in zip(images, transforms)])
    if not np.isfinite(all_corners).all():
        raise ValueError('Неверные преобразования холста')
    minimum = np.floor(all_corners.min(axis=0))
    maximum = np.ceil(all_corners.max(axis=0))
    width, height = (maximum - minimum + 1).astype(int)
    if width <= 0 or height <= 0 or width * height > 200_000_000:
        raise ValueError('Неверный размер холста')
    shift = np.array([[1, 0, -minimum[0]],
                      [0, 1, -minimum[1]],
                      [0, 0, 1]], dtype=np.float64)
    total = np.zeros((height, width, 3), dtype=np.float64)
    weights_sum = np.zeros((height, width), dtype=np.float64)
    for img, H in zip(images, transforms):
        M = shift @ H
        warped = cv2.warpPerspective(img, M, (width, height))
        mask = cv2.warpPerspective(np.ones(img.shape[:2], dtype=np.uint8), M,
                                   (width, height), flags=cv2.INTER_NEAREST)
        
        distance = cv2.distanceTransform(mask, cv2.DIST_L2, 3)
        weight = np.where(mask > 0, np.maximum(distance, 1.0), 0.0)
        total += warped.astype(np.float64) * weight[:, :, None]
        weights_sum += weight
    image = np.clip(np.round(total / np.maximum(weights_sum[:, :, None], 1e-12)), 0, 255).astype(np.uint8)
    return image, shift


def smooth_homography(previous, current, corners, alpha=0.4):
    """EMA проекций углов: alpha=1 означает текущий кадр без сглаживания."""
    current = np.asarray(current, dtype=np.float64)
    if not 0 < alpha <= 1:
        raise ValueError('alpha должна быть в (0, 1]')
    if previous is None or alpha == 1:
        return current / current[2, 2]
    corners = np.asarray(corners, dtype=np.float64).reshape(-1, 2)
    prior = project(corners, previous)
    now = project(corners, current)
    if not np.isfinite(prior).all() or not np.isfinite(now).all():
        raise ValueError('Неверные углы для сглаживания')
    return dlt(corners, (1 - alpha) * prior + alpha * now)


def overlay(frame, texture, H, opacity=0.8):
    """H переводит углы texture в координаты кадра."""
    if not 0 <= opacity <= 1:
        raise ValueError('Неверная прозрачность')
    height, width = frame.shape[:2]
    warped = cv2.warpPerspective(texture, H, (width, height))
    
    mask = cv2.warpPerspective(np.ones(texture.shape[:2], dtype=np.uint8) * 255,
                               H, (width, height))
    amount = (mask.astype(np.float32) / 255 * opacity)[:, :, None]
    result = frame.astype(np.float32) * (1 - amount) + warped.astype(np.float32) * amount
    return np.clip(np.round(result), 0, 255).astype(np.uint8)


def stitch(images, detector='sift', ratio=0.75, seed=0):
    transforms, reports = [np.eye(3)], []
    for i in range(1, len(images)):
        a, b = match_points(images[i], images[i-1], detector, ratio)
        H, mask = ransac_homography(a, b, seed=seed)
        transforms.append(transforms[-1] @ H)
        error = np.linalg.norm(project(a[mask], H) - b[mask], axis=1).mean()
        reports.append(dict(pair=[i, i-1], matches=len(a), inlier_ratio=float(mask.mean()),
                            reprojection_px=float(error)))
    panorama, _ = feather_blend(images, transforms)
    return panorama, reports


def ar_video(reference, texture, source, output=None, detector='sift', alpha=0.4, display=False):
    source = int(source) if str(source).isdigit() else str(source)
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise ValueError('Не удалось открыть видео/камеру')
    writer, previous, count, tracked = None, None, 0, 0
    started = time.perf_counter()
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            count += 1
            try:
                a, b = match_points(reference, frame, detector)
                H, _ = ransac_homography(a, b, iterations=150)
                previous = smooth_homography(previous, H, image_corners(reference), alpha)
                
                tex = cv2.resize(texture, (reference.shape[1], reference.shape[0]))
                frame = overlay(frame, tex, previous)
                tracked += 1
            except ValueError:
                previous = None  
            if output:
                if writer is None:
                    Path(output).parent.mkdir(parents=True, exist_ok=True)
                    fps = cap.get(cv2.CAP_PROP_FPS) or 15
                    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*'mp4v'),
                                             fps, (frame.shape[1], frame.shape[0]))
                    if not writer.isOpened():
                        raise ValueError('Не удалось открыть выходное видео')
                writer.write(frame)
            if display:
                cv2.imshow('AR: Esc = выход', frame)
                if cv2.waitKey(1) == 27:
                    break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if display:
            cv2.destroyAllWindows()
    elapsed = time.perf_counter() - started
    if not count:
        raise ValueError('Видео не содержит кадров')
    return dict(frames=count, tracked=tracked, fps=count / elapsed)


def main():
    parser = argparse.ArgumentParser(description='HW3: панорама и AR')
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('panorama')
    p.add_argument('images', nargs='+')
    p.add_argument('-o', '--output', required=True)
    p.add_argument('--detector', choices=['sift', 'orb'], default='sift')
    p.add_argument('--seed', type=int, default=0)
    p = sub.add_parser('dlt-check')
    p.add_argument('correspondences', help='JSON: src, dst (точные пары)')
    p = sub.add_parser('ar')
    p.add_argument('reference')
    p.add_argument('texture')
    p.add_argument('--source', required=True)
    p.add_argument('-o', '--output')
    p.add_argument('--alpha', type=float, default=0.4)
    p.add_argument('--display', action='store_true')
    args = parser.parse_args()
    if args.command == 'panorama':
        image, report = stitch([read_image(p) for p in args.images], args.detector, seed=args.seed)
        write_image(args.output, image)
        result = dict(shape=list(image.shape), pairs=report)
    elif args.command == 'dlt-check':
        data = json.loads(Path(args.correspondences).read_text(encoding='utf-8'))
        src, dst = np.float64(data['src']), np.float64(data['dst'])
        mine = dlt(src, dst)
        library, _ = cv2.findHomography(src, dst, method=0)
        delta = float(np.linalg.norm(mine / mine[2, 2] - library / library[2, 2]))
        result = dict(frobenius=delta, passed=delta < 1e-6)
    else:
        result = ar_video(read_image(args.reference), read_image(args.texture), args.source,
                          args.output, alpha=args.alpha, display=args.display)
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == '__main__':
    main()
