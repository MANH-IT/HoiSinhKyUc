import numpy as np


def validate(image, *, name="image", channels=None):
    array = np.asarray(image)
    if array.ndim not in (2, 3):
        raise ValueError(f"{name} phai la anh 2D hoac 3D")
    if array.ndim == 3 and array.shape[2] not in (1, 3):
        raise ValueError(f"{name} phai co 1 hoac 3 kenh mau")
    if array.shape[0] == 0 or array.shape[1] == 0:
        raise ValueError(f"{name} khong duoc rong")
    if array.ndim == 3 and array.shape[2] == 0:
        raise ValueError(f"{name} khong duoc rong")
    if array.dtype == np.bool_ or not np.issubdtype(array.dtype, np.number):
        raise TypeError(f"{name} phai co kieu so")
    if np.issubdtype(array.dtype, np.complexfloating):
        raise TypeError(f"{name} khong ho tro so phuc")
    if channels is not None and (array.ndim != 3 or array.shape[2] != channels):
        raise ValueError(f"{name} phai co {channels} kenh mau")
    if array.dtype != np.uint8 and not np.issubdtype(array.dtype, np.floating):
        raise TypeError(f"{name} ho tro uint8 hoac float")
    return array


def is_float(array):
    return np.issubdtype(array.dtype, np.floating)


def to_float_levels(image, *, name="image"):
    array = validate(image, name=name)
    values = array.astype(np.float64)
    if is_float(array):
        if not np.isfinite(values).all():
            raise ValueError(f"{name} chua gia tri khong huu han")
        if values.min() < 0.0 or values.max() > 1.0:
            raise ValueError(f"{name} float phai nam trong [0, 1]")
        return values * 255.0
    return values


def from_levels(values, template, *, output_dtype=None):
    values = np.asarray(values, dtype=np.float64)
    if output_dtype is None:
        target = np.uint8 if template.dtype == np.uint8 else np.float64
    else:
        target = np.dtype(output_dtype)
    if target == np.uint8:
        return np.clip(np.rint(values), 0, 255).astype(np.uint8)
    if np.issubdtype(target, np.floating):
        return np.clip(values / 255.0, 0.0, 1.0).astype(target)
    raise ValueError("output_dtype phai la uint8 hoac kieu float")


def positive_float(value, *, name):
    number = float(value)
    if not np.isfinite(number) or number <= 0.0:
        raise ValueError(f"{name} phai lon hon 0")
    return number


def nonnegative_float(value, *, name):
    number = float(value)
    if not np.isfinite(number) or number < 0.0:
        raise ValueError(f"{name} phai khong am")
    return number


def positive_int(value, *, name):
    number = int(value)
    if number < 1:
        raise ValueError(f"{name} phai >= 1")
    return number


def channel_order(value):
    order = str(value).lower()
    if order not in ("rgb", "bgr"):
        raise ValueError("channel_order phai la 'rgb' hoac 'bgr'")
    return order


def padding_mode(value):
    mode = str(value).lower()
    if mode not in ("reflect", "edge", "constant"):
        raise ValueError("padding phai la 'reflect', 'edge' hoac 'constant'")
    return mode
