import cv2
import numpy as np

from src import dip
from src.inpaint_manual import diffusion_inpaint, exemplar_inpaint, fmm_inpaint


def _to_gray(image):
    array = np.asarray(image)
    if array.ndim == 2:
        return array
    if array.ndim == 3 and array.shape[2] == 4:
        array = cv2.cvtColor(array, cv2.COLOR_BGRA2BGR)
    return cv2.cvtColor(array, cv2.COLOR_BGR2GRAY)


def _to_gray_manual(image):
    array = np.asarray(image)
    if array.ndim == 2:
        return array.astype(np.float64)
    if array.ndim == 3 and array.shape[2] == 4:
        array = array[:, :, :3]
    if array.ndim != 3:
        raise ValueError("Anh phai la ma tran 2D hoac 3D")
    return (
        array[:, :, 0].astype(np.float64) * 0.114
        + array[:, :, 1].astype(np.float64) * 0.587
        + array[:, :, 2].astype(np.float64) * 0.299
    )


def _clip_uint8(array):
    return np.clip(np.rint(array), 0, 255).astype(np.uint8)


def _odd_kernel(size, minimum=3):
    return max(minimum, int(size) | 1)


def _manual_components(mask):
    height, width = mask.shape
    labels = np.zeros((height, width), dtype=np.int32)
    groups = []
    neighbors = (
        (-1, -1), (-1, 0), (-1, 1),
        (0, -1), (0, 1),
        (1, -1), (1, 0), (1, 1),
    )
    for start_y, start_x in np.argwhere(mask > 0):
        start_y, start_x = int(start_y), int(start_x)
        if labels[start_y, start_x]:
            continue
        label = len(groups) + 1
        stack = [(start_y, start_x)]
        points = []
        labels[start_y, start_x] = label
        while stack:
            cy, cx = stack.pop()
            points.append((cy, cx))
            for dy, dx in neighbors:
                ny, nx = cy + dy, cx + dx
                if 0 <= ny < height and 0 <= nx < width and mask[ny, nx] > 0 and not labels[ny, nx]:
                    labels[ny, nx] = label
                    stack.append((ny, nx))
        groups.append(np.asarray(points, dtype=np.int32))
    return labels, groups


def _convex_hull_area(points):
    if len(points) < 3:
        return 0.0
    ordered = sorted((int(x), int(y)) for y, x in points)

    def cross(origin, a, b):
        return (a[0] - origin[0]) * (b[1] - origin[1]) - (a[1] - origin[1]) * (b[0] - origin[0])

    lower = []
    for point in ordered:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], point) <= 0:
            lower.pop()
        lower.append(point)
    upper = []
    for point in reversed(ordered):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], point) <= 0:
            upper.pop()
        upper.append(point)
    hull = lower[:-1] + upper[:-1]
    area = 0.0
    for index, (x1, y1) in enumerate(hull):
        x2, y2 = hull[(index + 1) % len(hull)]
        area += x1 * y2 - x2 * y1
    return abs(area) * 0.5


def _manual_component_features(points, gray, local_mean, label):
    area = int(len(points))
    ys = points[:, 0]
    xs = points[:, 1]
    x, y = int(xs.min()), int(ys.min())
    box_width = int(xs.max() - x + 1)
    box_height = int(ys.max() - y + 1)
    hull_area = _convex_hull_area(points)
    solidity = float(area / hull_area) if hull_area > 0 else 1.0
    aspect_ratio = float(max(box_width, box_height) / max(1, min(box_width, box_height)))
    extent = float(area / max(1, box_width * box_height))
    local_contrast = float(np.mean(np.abs(local_mean[ys, xs] - gray[ys, xs])))
    total_pixels = int(gray.size)

    if aspect_ratio >= 4.0:
        kind = "scratch"
    elif area < 64 and extent >= 0.45:
        kind = "dust"
    elif area >= max(256, int(0.01 * total_pixels)):
        kind = "peeling"
    else:
        kind = "defect"

    return {
        "id": int(label),
        "area": area,
        "bbox": [x, y, box_width, box_height],
        "centroid": [float(xs.mean()), float(ys.mean())],
        "aspect_ratio": aspect_ratio,
        "extent": extent,
        "solidity": solidity,
        "local_contrast": local_contrast,
        "kind": kind,
        "confidence": float(min(1.0, local_contrast / 64.0)),
    }


def _manual_blur(gray, sigma):
    size = max(3, int(np.ceil(sigma * 6.0)) | 1)
    return dip.gaussian_blur_float(gray, size=size, sigma=sigma)


def dilate_mask(mask, iterations=1, kernel_size=3):
    kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
    return cv2.dilate(mask, kernel, iterations=max(0, int(iterations)))


def erode_mask(mask, iterations=1, kernel_size=3):
    kernel = np.ones((kernel_size, kernel_size), dtype=np.uint8)
    return cv2.erode(mask, kernel, iterations=max(0, int(iterations)))


def normalize_mask(mask, image_shape=None):
    if mask is None:
        raise ValueError("Mask khong duoc la None")

    array = np.asarray(mask)
    if array.ndim == 3:
        array = cv2.cvtColor(array, cv2.COLOR_BGR2GRAY) if array.shape[2] in (3, 4) else array[:, :, 0]

    if image_shape is not None and array.shape[:2] != tuple(image_shape[:2]):
        raise ValueError(
            "Mask phai cung kich thuoc voi anh: "
            f"{array.shape[:2]} != {tuple(image_shape[:2])}"
        )

    if array.dtype != np.uint8:
        array = _clip_uint8(array)
    return np.where(array > 0, 255, 0).astype(np.uint8)


def is_empty_mask(mask):
    if mask is None:
        return True
    array = np.asarray(mask)
    if array.size == 0:
        return True
    return not bool(np.any(array > 0))


def mask_statistics(mask):
    array = np.asarray(mask)
    if array.ndim == 3:
        array = array[:, :, 0]
    total = int(array.size) if array.size else 0
    defect_pixels = int(np.count_nonzero(array > 0))
    return {
        "total_pixels": total,
        "defect_pixels": defect_pixels,
        "defect_ratio": float(defect_pixels / total) if total else 0.0,
        "is_empty": defect_pixels == 0,
    }


def inpaint(
    image,
    mask,
    radius=3,
    method="telea",
    *,
    patch_size=9,
    search_radius=15,
    iterations=300,
):
    mask_array = np.asarray(mask)
    if mask_array.ndim == 3:
        mask_array = cv2.cvtColor(mask_array, cv2.COLOR_BGR2GRAY)

    if mask_array.shape[:2] != np.asarray(image).shape[:2]:
        raise ValueError("Mask phai cung kich thuoc voi anh")

    binary_mask = np.where(mask_array > 0, 255, 0).astype(np.uint8)
    if not np.any(binary_mask):
        return np.asarray(image).copy()

    if method in ("telea", "ns"):
        flags = {"telea": cv2.INPAINT_TELEA, "ns": cv2.INPAINT_NS}
        return cv2.inpaint(image, binary_mask, float(radius), flags[method])
    if method == "fmm_manual":
        return fmm_inpaint(image, binary_mask, radius=radius)
    if method == "exemplar":
        return exemplar_inpaint(
            image,
            binary_mask,
            patch_size=patch_size,
            search_radius=search_radius,
        )
    if method == "diffusion":
        return diffusion_inpaint(image, binary_mask, iterations=iterations)
    raise ValueError(f"Phuong phap inpaint khong ho tro: {method}")


def _check_implementation(implementation):
    if implementation not in ("opencv", "manual"):
        raise ValueError(f"Implementation khong ho tro: {implementation}")


def mask_from_dark_defects(image, threshold=35, dilate=1, adaptive=False, implementation="opencv"):
    _check_implementation(implementation)
    if implementation == "manual":
        gray = _to_gray_manual(image)
        if adaptive:
            local = _manual_blur(gray, max(3.0, gray.shape[1] / 20.0))
            mask = (gray < threshold) | (
                (local - gray) >= max(8.0, float(threshold) * 0.5)
            )
        else:
            mask = gray < threshold
        result = np.where(mask, 255, 0).astype(np.uint8)
        if dilate and dilate > 0:
            result = dip.dilation(result, kernel_size=3, iterations=int(dilate))
        return result

    gray = _to_gray(image)
    if adaptive:
        local = cv2.GaussianBlur(gray, (0, 0), sigmaX=max(3.0, gray.shape[1] / 20.0))
        mask = (gray < threshold) | (
            (local.astype(np.float32) - gray.astype(np.float32)) >= max(8.0, float(threshold) * 0.5)
        )
    else:
        mask = gray < threshold
    mask = np.where(mask, 255, 0).astype(np.uint8)
    if dilate and dilate > 0:
        mask = dilate_mask(mask, iterations=dilate)
    return mask


def mask_from_light_defects(image, threshold=240, dilate=1, adaptive=False, implementation="opencv"):
    _check_implementation(implementation)
    if implementation == "manual":
        gray = _to_gray_manual(image)
        if adaptive:
            local = _manual_blur(gray, max(3.0, gray.shape[1] / 20.0))
            highlight = dip.top_hat(_clip_uint8(gray), kernel=5)
            mask = (gray > threshold) | (
                (gray - local) >= max(8.0, (255.0 - float(threshold)) * 0.5)
            ) | (highlight >= max(8.0, (255.0 - float(threshold)) * 0.5))
        else:
            mask = gray > threshold
        result = np.where(mask, 255, 0).astype(np.uint8)
        if dilate and dilate > 0:
            result = dip.dilation(result, kernel_size=3, iterations=int(dilate))
        return result

    gray = _to_gray(image)
    if adaptive:
        local = cv2.GaussianBlur(gray, (0, 0), sigmaX=max(3.0, gray.shape[1] / 20.0))
        mask = (gray > threshold) | (
            (gray.astype(np.float32) - local.astype(np.float32)) >= max(8.0, (255.0 - float(threshold)) * 0.5)
        )
    else:
        mask = gray > threshold
    mask = np.where(mask, 255, 0).astype(np.uint8)
    if dilate and dilate > 0:
        mask = dilate_mask(mask, iterations=dilate)
    return mask


def detect_scratches(image, kernel_size=9, threshold=12, sensitivity=1.0, implementation="opencv"):
    _check_implementation(implementation)
    if implementation == "manual":
        gray = _clip_uint8(_to_gray_manual(image))
        blackhat = dip.black_hat(gray, kernel=_odd_kernel(kernel_size))
        value = max(4, int(float(threshold) * float(sensitivity)))
        return np.where(blackhat >= value, 255, 0).astype(np.uint8)

    gray = _to_gray(image)
    kernel_size = max(3, int(kernel_size) | 1)
    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (kernel_size, kernel_size),
    )
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
    value = max(4, int(float(threshold) * float(sensitivity)))
    _, mask = cv2.threshold(
        blackhat,
        value,
        255,
        cv2.THRESH_BINARY,
    )
    return mask.astype(np.uint8)


def _component_features(mask, gray, local_mean):
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(
        mask,
        connectivity=8,
    )
    height, width = mask.shape
    total_pixels = height * width
    components = []

    for label in range(1, count):
        area = int(stats[label, cv2.CC_STAT_AREA])
        x = int(stats[label, cv2.CC_STAT_LEFT])
        y = int(stats[label, cv2.CC_STAT_TOP])
        box_width = int(stats[label, cv2.CC_STAT_WIDTH])
        box_height = int(stats[label, cv2.CC_STAT_HEIGHT])
        roi = labels == label
        points = np.argwhere(roi)

        if len(points) >= 3:
            point_xy = points[:, [1, 0]].astype(np.int32).reshape(-1, 1, 2)
            hull = cv2.convexHull(point_xy)
            hull_area = float(cv2.contourArea(hull))
            solidity = float(area / hull_area) if hull_area > 0 else 1.0
        else:
            solidity = 1.0

        aspect_ratio = float(max(box_width, box_height) / max(1, min(box_width, box_height)))
        extent = float(area / max(1, box_width * box_height))
        local_contrast = float(
            np.mean(np.abs(local_mean[roi].astype(np.float32) - gray[roi].astype(np.float32)))
        ) if roi.any() else 0.0

        if aspect_ratio >= 4.0:
            kind = "scratch"
        elif area < 64 and extent >= 0.45:
            kind = "dust"
        elif area >= max(256, int(0.01 * total_pixels)):
            kind = "peeling"
        else:
            kind = "defect"

        confidence = float(min(1.0, local_contrast / 64.0))
        components.append(
            {
                "id": int(label),
                "area": area,
                "bbox": [x, y, box_width, box_height],
                "centroid": [float(centroids[label, 0]), float(centroids[label, 1])],
                "aspect_ratio": aspect_ratio,
                "extent": extent,
                "solidity": solidity,
                "local_contrast": local_contrast,
                "kind": kind,
                "confidence": confidence,
            }
        )

    return components


def _detect_defects_manual(
    image,
    *,
    dark_threshold,
    light_threshold,
    dilate,
    include_scratches,
    min_area,
    max_area,
    sensitivity,
    contrast_k,
    dust_extent,
    natural_area_ratio,
    adaptive,
    local_contrast,
    scratch_threshold,
    scratch_kernel_size,
    protected_mask,
    min_aspect,
    max_aspect,
    min_solidity,
    max_solidity,
    min_extent,
    max_extent,
    return_details,
):
    gray = _to_gray_manual(image)
    height, width = gray.shape
    total_pixels = height * width

    if max_area is None:
        max_area = max(int(min_area) * 4, int(0.05 * total_pixels))

    local_sigma = max(3.0, min(height, width) / 20.0)
    local_mean = _manual_blur(gray, local_sigma)
    combined = np.zeros((height, width), dtype=np.uint8)

    if dark_threshold is not None and dark_threshold > 0:
        if adaptive:
            if local_contrast:
                local_variance = _manual_blur(
                    (gray - local_mean) ** 2, local_sigma
                )
                local_std = np.sqrt(np.maximum(local_variance, 0.0))
                adaptive_threshold = np.maximum(12.0, float(contrast_k) * local_std)
            else:
                adaptive_threshold = max(8.0, float(dark_threshold) * sensitivity * 0.5)
            dark = (gray < int(dark_threshold)) | (
                (local_mean - gray) >= adaptive_threshold
            )
            dark = dark & (gray < local_mean - 3.0)
            dark = dark & (gray < min(int(dark_threshold) * 2, 96))
        else:
            dark = gray < int(dark_threshold)
        combined = np.where(dark, 255, 0).astype(np.uint8)

    if light_threshold is not None and light_threshold < 255:
        if adaptive:
            if local_contrast:
                local_variance = _manual_blur(
                    (gray - local_mean) ** 2, local_sigma
                )
                local_std = np.sqrt(np.maximum(local_variance, 0.0))
                adaptive_threshold = np.maximum(12.0, float(contrast_k) * local_std)
            else:
                adaptive_threshold = max(8.0, (255.0 - float(light_threshold)) * sensitivity * 0.5)
            highlight = dip.top_hat(_clip_uint8(gray), kernel=5)
            light = (gray > int(light_threshold)) | (
                (gray - local_mean) >= adaptive_threshold
            ) | (highlight >= adaptive_threshold)
            light = light & (gray > local_mean + 3.0)
            light = light & (gray > max(int(light_threshold) - 40, 192))
        else:
            light = gray > int(light_threshold)
        combined |= np.where(light, 255, 0).astype(np.uint8)

    if include_scratches:
        combined |= detect_scratches(
            image,
            kernel_size=scratch_kernel_size,
            threshold=scratch_threshold,
            sensitivity=sensitivity,
            implementation="manual",
        )

    if protected_mask is not None:
        protected = normalize_mask(protected_mask, gray.shape)
        combined &= np.bitwise_not(protected)

    components = []
    if np.any(combined):
        labels, groups = _manual_components(combined)
        del labels
        filtered = np.zeros_like(combined)
        for label, points in enumerate(groups, start=1):
            features = _manual_component_features(points, gray, local_mean, label)
            area = features["area"]
            extent = features["extent"]
            solidity = features["solidity"]
            aspect_ratio = features["aspect_ratio"]

            if area < int(min_area) or area > int(max_area):
                continue
            if local_contrast and features["local_contrast"] < max(2.0, 6.0 / sensitivity):
                continue
            if aspect_ratio < float(min_aspect) or (max_aspect is not None and aspect_ratio > float(max_aspect)):
                if not (
                    (area <= 64 and extent >= float(dust_extent))
                    or (area >= 256 and solidity < 0.75)
                ):
                    continue
            if solidity < float(min_solidity):
                continue
            if max_solidity is not None and solidity > float(max_solidity):
                continue
            if extent < float(min_extent) or extent > float(max_extent):
                continue
            if 0.9 <= solidity <= 1.1 and area > max(64, int(0.02 * total_pixels)):
                continue
            if (
                area > max(512, int(natural_area_ratio * total_pixels))
                and aspect_ratio < 2.5
                and solidity > 0.4
            ):
                continue
            filtered[points[:, 0], points[:, 1]] = 255

        combined = filtered
        _, groups = _manual_components(combined)
        components = [
            _manual_component_features(points, gray, local_mean, label)
            for label, points in enumerate(groups, start=1)
        ]

    confidence = np.zeros((height, width), dtype=np.float32)
    for component in components:
        x, y, box_width, box_height = component["bbox"]
        region = combined[y:y + box_height, x:x + box_width] > 0
        block = confidence[y:y + box_height, x:x + box_width]
        confidence[y:y + box_height, x:x + box_width] = np.where(
            region, component["confidence"], block
        )

    if dilate and dilate > 0:
        combined = dip.dilation(combined, kernel_size=3, iterations=int(dilate))
        confidence = dip.dilation(confidence, kernel_size=3, iterations=int(dilate))

    combined = np.where(combined > 0, 255, 0).astype(np.uint8)
    details = {
        "mask": combined,
        "confidence_map": confidence,
        "components": components,
        "stats": {
            "num_components": len(components),
            "defect_pixels": int(np.count_nonzero(combined)),
            "defect_ratio": float(np.count_nonzero(combined) / total_pixels),
            "image_size": [int(width), int(height)],
        },
        "parameters": {
            "dark_threshold": dark_threshold,
            "light_threshold": light_threshold,
            "dilate": dilate,
            "include_scratches": include_scratches,
            "min_area": min_area,
            "max_area": max_area,
            "contrast_k": contrast_k,
            "dust_extent": dust_extent,
            "natural_area_ratio": natural_area_ratio,
            "sensitivity": sensitivity,
            "adaptive": adaptive,
            "local_contrast": local_contrast,
            "scratch_threshold": scratch_threshold,
            "scratch_kernel_size": scratch_kernel_size,
            "protected_mask": protected_mask is not None,
            "min_aspect": min_aspect,
            "max_aspect": max_aspect,
            "min_solidity": min_solidity,
            "max_solidity": max_solidity,
            "min_extent": min_extent,
            "max_extent": max_extent,
        },
    }
    if return_details:
        return combined, details
    return combined


def detect_defects(
    image,
    dark_threshold=35,
    light_threshold=235,
    dilate=2,
    include_scratches=True,
    min_area=5,
    max_area=None,
    sensitivity=1.0,
    contrast_k=2.5,
    dust_extent=0.4,
    natural_area_ratio=0.02,
    adaptive=True,
    local_contrast=True,
    scratch_threshold=24,
    scratch_kernel_size=9,
    protected_mask=None,
    min_aspect=2.0,
    max_aspect=None,
    min_solidity=0.0,
    max_solidity=None,
    min_extent=0.0,
    max_extent=1.0,
    return_details=False,
    implementation="opencv",
):
    _check_implementation(implementation)
    if implementation == "manual":
        manual_kwargs = {
            key: value
            for key, value in locals().items()
            if key not in ("image", "implementation")
        }
        return _detect_defects_manual(image, **manual_kwargs)

    sensitivity = float(max(0.1, sensitivity))
    gray = _to_gray(image)
    height, width = gray.shape
    total_pixels = height * width

    if max_area is None:
        max_area = max(min_area * 4, int(0.05 * total_pixels))

    local_sigma = max(3.0, min(height, width) / 20.0)
    local_mean = cv2.GaussianBlur(gray, (0, 0), sigmaX=local_sigma)

    combined = np.zeros((height, width), dtype=np.uint8)

    if dark_threshold is not None and dark_threshold > 0:
        if adaptive:
            if local_contrast:
                local_variance = cv2.GaussianBlur(
                    (gray.astype(np.float32) - local_mean.astype(np.float32)) ** 2,
                    (0, 0),
                    sigmaX=local_sigma,
                )
                local_std = np.sqrt(np.maximum(local_variance, 0.0))
                adaptive_threshold = np.maximum(12.0, float(contrast_k) * local_std)
            else:
                adaptive_threshold = max(8.0, float(dark_threshold) * sensitivity * 0.5)
            dark = (gray < int(dark_threshold)) | (
                (local_mean.astype(np.float32) - gray.astype(np.float32))
                >= adaptive_threshold
            )
            dark = dark & (gray.astype(np.float32) < local_mean.astype(np.float32) - 3.0)
            dark = dark & (gray.astype(np.int32) < min(int(dark_threshold) * 2, 96))
        else:
            dark = gray < int(dark_threshold)
        combined = cv2.bitwise_or(combined, np.where(dark, 255, 0).astype(np.uint8))

    if light_threshold is not None and light_threshold < 255:
        if adaptive:
            if local_contrast:
                local_variance = cv2.GaussianBlur(
                    (gray.astype(np.float32) - local_mean.astype(np.float32)) ** 2,
                    (0, 0),
                    sigmaX=local_sigma,
                )
                local_std = np.sqrt(np.maximum(local_variance, 0.0))
                adaptive_threshold = np.maximum(12.0, float(contrast_k) * local_std)
            else:
                adaptive_threshold = max(8.0, (255.0 - float(light_threshold)) * sensitivity * 0.5)
            light = (gray > int(light_threshold)) | (
                (gray.astype(np.float32) - local_mean.astype(np.float32)) >= adaptive_threshold
            )
            light = light & (gray.astype(np.float32) > local_mean.astype(np.float32) + 3.0)
            light = light & (gray.astype(np.int32) > max(int(light_threshold) - 40, 192))
        else:
            light = gray > int(light_threshold)
        combined = cv2.bitwise_or(combined, np.where(light, 255, 0).astype(np.uint8))

    if include_scratches:
        scratch = detect_scratches(
            gray,
            kernel_size=scratch_kernel_size,
            threshold=scratch_threshold,
            sensitivity=sensitivity,
        )
        combined = cv2.bitwise_or(combined, scratch)

    if protected_mask is not None:
        protected = normalize_mask(protected_mask, gray.shape)
        combined = cv2.bitwise_and(combined, cv2.bitwise_not(protected))

    components = []
    if np.any(combined):
        count, labels, stats, _ = cv2.connectedComponentsWithStats(combined, 8)
        filtered = np.zeros_like(combined)
        for label in range(1, count):
            area = int(stats[label, cv2.CC_STAT_AREA])
            x = int(stats[label, cv2.CC_STAT_LEFT])
            y = int(stats[label, cv2.CC_STAT_TOP])
            box_width = int(stats[label, cv2.CC_STAT_WIDTH])
            box_height = int(stats[label, cv2.CC_STAT_HEIGHT])
            roi = labels == label

            if area < int(min_area):
                continue
            if area > int(max_area):
                continue

            aspect_ratio = float(max(box_width, box_height) / max(1, min(box_width, box_height)))
            extent = float(area / max(1, box_width * box_height))

            points = np.argwhere(roi)
            if len(points) >= 3:
                point_xy = points[:, [1, 0]].astype(np.int32).reshape(-1, 1, 2)
                hull = cv2.convexHull(point_xy)
                hull_area = float(cv2.contourArea(hull))
                solidity = float(area / hull_area) if hull_area > 0 else 1.0
            else:
                solidity = 1.0

            component_local_contrast = float(
                np.mean(np.abs(local_mean[roi].astype(np.float32) - gray[roi].astype(np.float32)))
            )

            if local_contrast and component_local_contrast < max(2.0, 6.0 / sensitivity):
                continue
            if aspect_ratio < float(min_aspect) or (max_aspect is not None and aspect_ratio > float(max_aspect)):
                if not (
                    (area <= 64 and extent >= float(dust_extent))
                    or (area >= 256 and solidity < 0.75)
                ):
                    continue
            if solidity < float(min_solidity):
                continue
            if max_solidity is not None and solidity > float(max_solidity):
                continue
            if extent < float(min_extent) or extent > float(max_extent):
                continue
            if 0.9 <= solidity <= 1.1 and area > max(64, int(0.02 * total_pixels)):
                continue
            if (
                area > max(512, int(natural_area_ratio * total_pixels))
                and aspect_ratio < 2.5
                and solidity > 0.4
            ):
                continue

            filtered[roi] = 255

        combined = filtered
        components = _component_features(combined, gray, local_mean)

    confidence = np.zeros((height, width), dtype=np.float32)
    for component in components:
        x, y, box_width, box_height = component["bbox"]
        confidence[y:y + box_height, x:x + box_width] = np.where(
            combined[y:y + box_height, x:x + box_width] > 0,
            component["confidence"],
            confidence[y:y + box_height, x:x + box_width],
        )

    if dilate and dilate > 0:
        combined = dilate_mask(combined, iterations=int(dilate), kernel_size=3)
        kernel = np.ones((3, 3), dtype=np.uint8)
        confidence = cv2.dilate(confidence, kernel, iterations=int(dilate))

    combined = normalize_mask(combined, gray.shape)

    details = {
        "mask": combined,
        "confidence_map": confidence,
        "components": components,
        "stats": {
            "num_components": len(components),
            "defect_pixels": int(np.count_nonzero(combined)),
            "defect_ratio": float(np.count_nonzero(combined) / total_pixels),
            "image_size": [int(width), int(height)],
        },
        "parameters": {
            "dark_threshold": dark_threshold,
            "light_threshold": light_threshold,
            "dilate": dilate,
            "include_scratches": include_scratches,
            "min_area": min_area,
            "max_area": max_area,
            "contrast_k": contrast_k,
            "dust_extent": dust_extent,
            "natural_area_ratio": natural_area_ratio,
            "sensitivity": sensitivity,
            "adaptive": adaptive,
            "local_contrast": local_contrast,
            "scratch_threshold": scratch_threshold,
            "scratch_kernel_size": scratch_kernel_size,
            "protected_mask": protected_mask is not None,
            "min_aspect": min_aspect,
            "max_aspect": max_aspect,
            "min_solidity": min_solidity,
            "max_solidity": max_solidity,
            "min_extent": min_extent,
            "max_extent": max_extent,
        },
    }

    if return_details:
        return combined, details
    return combined


def detect_defects_detail(*args, **kwargs):
    kwargs = dict(kwargs)
    kwargs["return_details"] = True
    result = detect_defects(*args, **kwargs)
    if isinstance(result, tuple):
        return result[1]
    return result


def segmentation_metrics(predicted_mask, ground_truth_mask):
    predicted = normalize_mask(predicted_mask)
    truth = normalize_mask(ground_truth_mask)
    if predicted.shape != truth.shape:
        raise ValueError("Predicted mask and ground truth mask must have the same shape")

    pred = predicted > 0
    true = truth > 0
    tp = int(np.logical_and(pred, true).sum())
    fp = int(np.logical_and(pred, ~true).sum())
    fn = int(np.logical_and(~pred, true).sum())
    tn = int(np.logical_and(~pred, ~true).sum())

    precision = float(tp / (tp + fp)) if tp + fp else 0.0
    recall = float(tp / (tp + fn)) if tp + fn else 0.0
    f1 = float(2.0 * precision * recall / (precision + recall)) if precision + recall else 0.0
    iou = float(tp / (tp + fp + fn)) if tp + fp + fn else 1.0
    accuracy = float((tp + tn) / pred.size) if pred.size else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "iou": iou,
        "accuracy": accuracy,
    }


def defect_metrics(*args, **kwargs):
    return segmentation_metrics(*args, **kwargs)


def defect_detection_metrics(*args, **kwargs):
    return segmentation_metrics(*args, **kwargs)


def compute_defect_metrics(*args, **kwargs):
    return segmentation_metrics(*args, **kwargs)


def mask_metrics(*args, **kwargs):
    return segmentation_metrics(*args, **kwargs)


def merge_masks(base_mask, edit_mask, mode="replace"):
    base = normalize_mask(base_mask)
    edit = normalize_mask(edit_mask, base.shape)
    if mode == "add":
        return np.where((base > 0) | (edit > 0), 255, 0).astype(np.uint8)
    if mode == "subtract":
        return np.where((base > 0) & (edit == 0), 255, 0).astype(np.uint8)
    if mode == "replace":
        return edit.copy()
    raise ValueError(f"Che do gop mask khong ho tro: {mode}")


def apply_brush(mask, points, radius=5, mode="add"):
    result = normalize_mask(mask)
    if not points:
        return result
    radius = max(1, int(radius))
    for point in points:
        x, y = int(point[0]), int(point[1])
        if mode == "add":
            cv2.circle(result, (x, y), radius, 255, thickness=-1)
        elif mode == "erase":
            cv2.circle(result, (x, y), radius, 0, thickness=-1)
        else:
            raise ValueError(f"Che do ve khong ho tro: {mode}")
    return result


def face_region_mask(image, scale=1.0):
    """Heuristic vung trung tam, khong phai phat hien khuon mat chinh xac."""
    gray = _to_gray(image)
    height, width = gray.shape
    mask = np.zeros((height, width), dtype=np.uint8)
    x0 = int(width * 0.25)
    x1 = int(width * 0.75)
    y0 = int(height * 0.15)
    y1 = int(height * 0.85)
    mask[y0:y1, x0:x1] = 255
    if scale != 1.0:
        mask = cv2.resize(mask, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
        mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
    return mask
