import cv2
import numpy as np
import pytest

from ma_nguon.to_mau_thu_cong import bgr_sang_yuv, to_mau_levin, ve_cac_net, yuv_sang_bgr
from ma_nguon.bo_loc_thu_cong import loc_song_phuong, hieu_chinh_gamma, sang_xam, mat_na_unsharp
from ma_nguon.tan_so import loai_bo_nhieu_tuan_hoan
from ma_nguon.cac_khuyet_diem_thu_cong import phat_hien_cac_khuyet_diem_thu_cong, cac_thanh_phan_nhan_ten
from ma_nguon.va_anh_thu_cong import va_anh_khuech_tan, va_anh_fmm
from ma_nguon.cac_chi_so_do import psnr
from ma_nguon.quy_trinh_thu_cong import CauHinhThuCong, phuc_che_thu_cong
from ma_nguon.sieu_phan_giai_thu_cong import doi_kich_thuoc_bicubic, lam_suy_giam, phong_to_ibp


def _canh(h=96, w=128):
    yy, xx = np.mgrid[0:h, 0:w]
    hinh_anh = 80 + 60 * np.sin(xx / 9.0) + 40 * (yy / h)
    hinh_anh[30:60, 40:90] += 50
    return np.clip(hinh_anh, 0, 255).astype(np.uint8)


def test_sang_xam_khop_opencv():
    bgr = np.random.default_rng(0).integers(0, 256, (40, 50, 3), dtype=np.uint8)
    chenh_lech = np.abs(sang_xam(bgr).astype(int) - cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
    assert chenh_lech.max() <= 1


def test_song_phuong_khop_opencv():
    hinh_anh = _canh()
    chenh_lech = np.abs(loc_song_phuong(hinh_anh, 9, 4, 30).astype(int) - cv2.bilateralFilter(hinh_anh, 9, 30, 4))
    assert chenh_lech.max() <= 1


def test_bicubic_khop_opencv():
    hinh_anh = _canh()
    cac_cua_ta = doi_kich_thuoc_bicubic(hinh_anh, 192, 256)
    tham_chieu = cv2.resize(hinh_anh, (256, 192), interpolation=cv2.INTER_CUBIC)
    assert np.abs(cac_cua_ta.astype(int) - tham_chieu).max() <= 1


def test_ibp_cai_thien_tren_bicubic():
    hinh_anh = _canh()
    thap = np.clip(np.rint(lam_suy_giam(hinh_anh, 2, 1.0)), 0, 255).astype(np.uint8)
    assert psnr(hinh_anh, phong_to_ibp(thap, 2, 10)) > psnr(hinh_anh, doi_kich_thuoc_bicubic(thap, 96, 128))


def test_fmm_dong_sang_opencv_va_rong_mat_na():
    hinh_anh = _canh()
    mat_na = np.zeros_like(hinh_anh)
    cv2.line(mat_na, (5, 10), (120, 80), 255, 2)
    bi_hong = hinh_anh.copy()
    bi_hong[mat_na > 0] = 0
    cac_cua_ta = va_anh_fmm(bi_hong, mat_na, 3)
    tham_chieu = cv2.inpaint(bi_hong, mat_na, 3, cv2.INPAINT_TELEA)
    assert psnr(hinh_anh, cac_cua_ta) >= psnr(hinh_anh, tham_chieu) - 2.0
    assert psnr(hinh_anh, va_anh_khuech_tan(bi_hong, mat_na, 300)) > psnr(hinh_anh, bi_hong)
    assert np.array_equal(va_anh_fmm(hinh_anh, np.zeros_like(hinh_anh)), hinh_anh)


def test_fmm_tu_choi_sai_mat_na_hinh_dang():
    with pytest.raises(ValueError):
        va_anh_fmm(_canh(), np.zeros((10, 10), np.uint8))


def test_nhan_ten_thanh_phan_so_luong():
    mat_na = np.zeros((20, 20), np.uint8)
    mat_na[2:5, 2:5] = 1
    mat_na[10:12, 10:18] = 1
    _, cac_kich_thuoc = cac_thanh_phan_nhan_ten(mat_na)
    assert sorted(cac_kich_thuoc[1:].tolist()) == [9, 16]


def test_phat_hien_khuyet_diem_tim_thay_vet_xuoc():
    hinh_anh = np.full((96, 128), 140, np.uint8)
    chuan = np.zeros_like(hinh_anh)
    cv2.line(chuan, (10, 20), (110, 70), 255, 1)
    hinh_anh[chuan > 0] = 20
    du_doan = phat_hien_cac_khuyet_diem_thu_cong(hinh_anh, gian_no=0) > 0
    assert (du_doan & (chuan > 0)).sum() / (chuan > 0).sum() > 0.8


def test_fft_notch_loai_bo_luoi():
    hinh_anh = _canh(128, 128)
    yy, xx = np.mgrid[0:128, 0:128]
    anh_nhieu = np.clip(hinh_anh * (1 + 0.3 * np.cos(2 * np.pi * (xx + yy) / 8.0)), 0, 255).astype(np.uint8)
    ra, _, cac_dinh = loai_bo_nhieu_tuan_hoan(anh_nhieu)
    assert len(cac_dinh) >= 1 and psnr(hinh_anh, ra) > psnr(hinh_anh, anh_nhieu) + 3


def test_yuv_khu_hoi_va_levin_giu_do_sang():
    bgr = np.random.default_rng(1).integers(0, 256, (20, 20, 3), dtype=np.uint8)
    assert np.abs(yuv_sang_bgr(bgr_sang_yuv(bgr)).astype(int) - bgr).max() <= 1
    xam = _canh(48, 64)
    khung_ve, mat_na = ve_cac_net(xam.shape, [{"rgb": [200, 120, 80], "width": 4, "points": [[5, 5], [60, 40]]}])
    ra = to_mau_levin(xam, khung_ve, mat_na)
    assert ra.shape == xam.shape + (3,)
    assert np.abs(sang_xam(ra).astype(int) - xam).mean() < 3.0


def test_gamma_va_unsharp():
    hinh_anh = _canh()
    assert hieu_chinh_gamma(hinh_anh, 1.0).tolist() == hinh_anh.tolist()
    assert mat_na_unsharp(hinh_anh, 0.5, 1.0).std() >= hinh_anh.std()


def test_quy_trinh_thu_cong_chay():
    ra, cac_buoc, thoi_gian = phuc_che_thu_cong(_canh(), CauHinhThuCong(phong_to=2, so_vong_ibp=2))
    assert ra.shape == (192, 256)
    assert "denoise" in cac_buoc and "sharpen" in thoi_gian


def test_fmm_tren_tong_hop_khuyet_diem_bo_du_lieu_khop_opencv():
    import importlib.util
    from pathlib import Path

    dac_ta = importlib.util.spec_from_file_location(
        "gen", Path(__file__).resolve().parents[1] / "kich_ban" / "sinh_bo_du_lieu_khuyet_diem.py")
    sinh = importlib.util.module_from_spec(dac_ta)
    dac_ta.loader.exec_module(sinh)
    cac_cua_ta, tham_chieu = [], []
    for chi_so in range(4):
        anh, mat_na = sinh.tao_mau(chi_so, 7)
        sach = cv2.GaussianBlur(np.random.default_rng(chi_so).integers(90, 170, anh.shape, dtype=np.uint8), (0, 0), 2.0)
        bi_hong = sach.copy()
        bi_hong[mat_na > 0] = anh[mat_na > 0]
        chon = mat_na > 0
        cac_cua_ta.append(psnr(sach[chon], va_anh_fmm(bi_hong, mat_na, 3)[chon]))
        tham_chieu.append(psnr(sach[chon], cv2.inpaint(bi_hong, mat_na, 3, cv2.INPAINT_TELEA)[chon]))
    assert np.mean(cac_cua_ta) >= np.mean(tham_chieu) - 0.5


def test_phat_hien_khuyet_diem_mac_dinh_nguong_k5():
    import inspect
    assert inspect.signature(phat_hien_cac_khuyet_diem_thu_cong).parameters["k_sigma"].default == 5.0
    assert CauHinhThuCong().sigma_k_khuyet_diem == 5.0
