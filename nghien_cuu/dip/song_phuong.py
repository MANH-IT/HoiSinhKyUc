import numpy as np

from nghien_cuu.dip import _chung


def loc_song_phuong(
    anh,
    *,
    ban_kinh=2,
    khong_gian_sigma=1.5,
    khoang_sigma=25.0,
    manh_hang=64,
):
    mang = _chung.xac_thuc(anh, ten="image")
    if mang.ndim != 2:
        raise ValueError("bilateral_filter hien chi ho tro anh grayscale 2D")

    ban_kinh = _chung.nguyen_duong(ban_kinh, ten="radius")
    khong_gian_sigma = _chung.thuc_duong(khong_gian_sigma, ten="sigma_space")
    khoang_sigma = _chung.thuc_duong(khoang_sigma, ten="sigma_range")
    manh_hang = _chung.nguyen_duong(manh_hang, ten="row_chunk")

    cac_muc_do = _chung.sang_cac_muc_do_thuc(mang, ten="image")
    chieu_cao, chieu_rong = cac_muc_do.shape
    da_dem = np.pad(cac_muc_do, ((ban_kinh, ban_kinh), (ban_kinh, ban_kinh)), mode="reflect")

    ket_qua = np.zeros((chieu_cao, chieu_rong), dtype=np.float64)
    trong_so_tong = np.zeros((chieu_cao, chieu_rong), dtype=np.float64)

    cac_trong_so_khong_gian = np.empty((2 * ban_kinh + 1, 2 * ban_kinh + 1), dtype=np.float64)
    for dy in range(-ban_kinh, ban_kinh + 1):
        for dx in range(-ban_kinh, ban_kinh + 1):
            khoang_cach = dy * dy + dx * dx
            cac_trong_so_khong_gian[dy + ban_kinh, dx + ban_kinh] = np.exp(
                -khoang_cach / (2.0 * khong_gian_sigma ** 2)
            )

    for bat_dau in range(0, chieu_cao, manh_hang):
        ket_thuc = min(bat_dau + manh_hang, chieu_cao)
        khoi = da_dem[bat_dau : ket_thuc + 2 * ban_kinh, :]
        cac_cua_so = np.lib.stride_tricks.sliding_window_view(
            khoi,
            (2 * ban_kinh + 1, 2 * ban_kinh + 1),
        )
        tam = cac_cua_so[:, :, ban_kinh, ban_kinh]
        hieu = cac_cua_so - tam[:, :, None, None]
        cac_trong_so_khoang = np.exp(
            -(hieu ** 2) / (2.0 * khoang_sigma ** 2)
        )

        for dy in range(2 * ban_kinh + 1):
            for dx in range(2 * ban_kinh + 1):
                cuc_bo = cac_trong_so_khoang[:, :, dy, dx]
                trong_so = cac_trong_so_khong_gian[dy, dx] * cuc_bo
                ket_qua[bat_dau:ket_thuc] += trong_so * cac_cua_so[:, :, dy, dx]
                trong_so_tong[bat_dau:ket_thuc] += trong_so

    return _chung.tu_cac_muc_do(ket_qua / trong_so_tong, mang)
