import json
import sys
from pathlib import Path

GOC_DU_AN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(GOC_DU_AN))

import cv2
import numpy as np
import streamlit as st

from ma_nguon.cac_mo_hinh_ai import KhongSanCoMoHinh
from ma_nguon.cac_quy_tac_mau import CAC_MAU_DAT_SAN, quy_tac_mau_dat_san
import base64

from ma_nguon.va_anh import (
    phat_hien_chi_tiet_khuyet_diem,
    va_anh,
    thong_ke_mat_na,
    chuan_hoa_mat_na,
)
from ma_nguon.tien_ich_io import sang_rgb
from ma_nguon.quy_trinh import CauHinhQuyTrinh, phuc_che_mang
from ma_nguon.xem_truoc import html_so_sanh
from thanh_phan.trinh_sua_mat_na import trinh_sua_mat_na

st.set_page_config(
    page_title="Hoi Sinh Ky Uc",
    page_icon=None,
    layout="wide",
)

st.title("Hồi Sinh Ký Ức")
st.caption(
    "Phục chế ảnh chân dung liệt sĩ / chiến sĩ bằng xử lý ảnh số. "
    "Kết quả AI cần được kiểm tra thủ công trước khi in ấn."
)

with st.sidebar:
    ai_khong = st.checkbox(
        "Chế độ demo không dùng AI",
        value=True,
        help="Tắt GFPGAN/CodeFormer/Caffe/DeOldify/Real-ESRGAN và dùng backend tự cài đặt.",
    )
    st.header("Xử lý cơ bản")
    phuong_phap_khu_nhieu = st.selectbox(
        "Khử nhiễu",
        options=["median", "bilateral", "nlm", "none"],
        index=1,
        format_func=lambda gia_tri: {
            "median": "Median (nhanh)",
            "bilateral": "Bilateral (giữ chi tiết)",
            "nlm": "Non-Local Means (mạnh, chậm)",
            "none": "Không khử nhiễu",
        }[gia_tri],
    )
    cuong_do_khu_nhieu = st.slider(
        "Cường độ khử nhiễu",
        min_value=1,
        max_value=15,
        value=3,
    )
    phan_xu_ly_dip = st.selectbox(
        "Backend xử lý",
        ["opencv", "manual"],
        index=1,
        format_func=lambda gia_tri: {
            "opencv": "OpenCV (mặc định)",
            "manual": "Tự cài đặt (NumPy)",
        }[gia_tri],
        help="Manual dùng thuật toán trong ma_nguon/dip.py thay cho OpenCV.",
    )
    co_dieu_kien = st.checkbox(
        "Pipeline có điều kiện",
        value=False,
        help="Tự điều chỉnh gamma, CLAHE, sharpen, khử nhiễu và inpaint theo phân tích ảnh.",
    )
    kep_clahe = st.slider(
        "Cân bằng tương phản (CLAHE)",
        min_value=0.0,
        max_value=5.0,
        value=2.0,
        step=0.1,
    )
    gamma = st.slider(
        "Gamma",
        min_value=0.3,
        max_value=3.0,
        value=1.08,
        step=0.05,
        help="Tăng gamma để ảnh sáng hơn; giảm để tối hơn.",
    )
    phong_to = st.select_slider(
        "Phóng to",
        options=[1, 2, 4],
        value=2,
    )
    lam_net = st.slider(
        "Làm nét",
        min_value=0.0,
        max_value=2.0,
        value=0.2,
        step=0.1,
    )

    with st.expander("Tinh chỉnh chất lượng"):
        ban_kinh_lam_net = st.slider(
            "Bán kính làm nét",
            min_value=0.5,
            max_value=5.0,
            value=1.5,
            step=0.1,
            help="Bán kính nhỏ giảm quầng sáng (halo) quanh viền.",
        )
        nguong_lam_net = st.slider(
            "Ngưỡng làm nét",
            min_value=0.0,
            max_value=20.0,
            value=4.0,
            step=0.5,
            help="Chỉ làm nét vùng có chi tiết, tránh khuếch đại nhiễu.",
        )
        can_bang_trang = st.slider(
            "Cân bằng trắng",
            min_value=0.0,
            max_value=1.0,
            value=0.0,
            step=0.05,
            help="Giảm ám màu sau khi tô màu; tăng từ từ để giữ màu da.",
        )

    with st.expander("Vá vùng hỏng"):
        ban_kinh_va_anh = st.slider(
            "Bán kính inpaint",
            min_value=1,
            max_value=10,
            value=3,
        )
        phuong_phap_va_anh = st.selectbox(
            "Phương pháp inpaint",
            ["telea", "ns", "fmm_manual", "exemplar", "diffusion"],
            index=2,
            format_func=lambda gia_tri: {
                "telea": "Telea (OpenCV)",
                "ns": "Navier-Stokes (OpenCV)",
                "fmm_manual": "FMM/Telea (tự cài)",
                "exemplar": "Exemplar/Criminisi (tự cài)",
                "diffusion": "Khuếch tán (tự cài)",
            }[gia_tri],
        )
        do_nhay_khuyet_diem = st.slider(
            "Độ nhạy phát hiện",
            min_value=0.5,
            max_value=2.0,
            value=1.0,
            step=0.1,
        )
        k_tuong_phan_khuyet_diem = st.slider(
            "Ngưỡng tương phản cục bộ (k)",
            min_value=1.0,
            max_value=4.0,
            value=2.5,
            step=0.1,
        )
        dien_tich_toi_thieu_khuyet_diem = st.slider(
            "Diện tích tối thiểu",
            min_value=1,
            max_value=128,
            value=5,
        )
        gian_no_khuyet_diem = st.slider(
            "Giãn nở mask",
            min_value=0,
            max_value=4,
            value=1,
        )
        kich_thuoc_co_ve = st.slider(
            "Nét vẽ mask",
            min_value=1,
            max_value=40,
            value=8,
        )

    st.divider()
    st.header("AI nâng cao")
    phuc_che_mat = st.checkbox(
        "Phục hồi khuôn mặt (GFPGAN)",
        value=True,
        disabled=ai_khong,
    )
    bo_may_phuc_che_mat = st.selectbox(
        "Engine phục hồi",
        options=["gfpgan", "codeformer"],
        index=0,
        format_func=lambda gia_tri: {
            "gfpgan": "GFPGAN (mặc định)",
            "codeformer": "CodeFormer (nếu đã cài)",
        }[gia_tri],
        disabled=not phuc_che_mat,
    )
    do_trung_thuc = st.slider(
        "Giữ nét gốc",
        min_value=0.0,
        max_value=1.0,
        value=0.7,
        step=0.05,
        disabled=not phuc_che_mat,
    )
    to_mau = st.checkbox("Tô màu bằng AI", value=False, disabled=ai_khong)
    bo_may_to_mau = st.selectbox(
        "Bộ tô màu",
        options=["caffe", "deoldify"],
        index=0,
        format_func=lambda gia_tri: {
            "caffe": "Caffe (nhẹ, khuyên dùng)",
            "deoldify": "DeOldify (nếu đã cài)",
        }[gia_tri],
        disabled=not to_mau,
    )
    cuong_do_mau = st.slider(
        "Cường độ màu",
        min_value=0.0,
        max_value=1.0,
        value=0.95,
        step=0.05,
        disabled=not to_mau,
    )
    do_bao_hoa_mau = st.slider(
        "Độ bão hòa",
        min_value=0.0,
        max_value=2.0,
        value=1.15,
        step=0.05,
        disabled=not to_mau,
        help="Tăng để màu tươi hơn; giảm nếu màu da bị gắt.",
    )
    muot_sac_do = st.slider(
        "Làm mượt màu",
        min_value=0.0,
        max_value=1.0,
        value=0.5,
        step=0.05,
        disabled=not to_mau,
        help="Giảm vệt màu loang sau khi tô màu, giữ nguyên chi tiết sáng.",
    )
    tep_quy_tac_mau = st.file_uploader(
        "Quy tắc màu theo vùng (JSON, tùy chọn)",
        type=["json"],
        disabled=not to_mau,
    )
    cac_tuy_chon_mau_dat_san = ["(không)"] + list(CAC_MAU_DAT_SAN)
    lua_chon_mau_dat_san = st.selectbox(
        "Preset màu quân phục",
        options=cac_tuy_chon_mau_dat_san,
        index=0,
        format_func=lambda khoa: (
            "(không)"
            if khoa == "(không)"
            else f"{CAC_MAU_DAT_SAN[khoa]['label']}"
        ),
        disabled=not to_mau,
        help="Đổi tông màu áo lính theo binh chủng. Cần mask vùng áo để chính xác.",
    )
    cuong_do_mau_dat_san = st.slider(
        "Cường độ preset",
        min_value=0.0,
        max_value=1.0,
        value=0.6,
        step=0.05,
        disabled=(not to_mau or lua_chon_mau_dat_san == "(không)"),
    )
    tep_mat_na_mau = st.file_uploader(
        "Mask vùng áo cho preset (tùy chọn)",
        type=["png", "bmp", "tif", "tiff"],
        disabled=(not to_mau or lua_chon_mau_dat_san == "(không)"),
        help="Bỏ trống để áp dụng preset cho toàn ảnh.",
    )
    dung_phong_to_ai = st.checkbox(
        "Upscale bằng Real-ESRGAN",
        value=phong_to > 1,
        disabled=phong_to == 1 or ai_khong,
    )
    if ai_khong:
        phan_xu_ly_dip = "manual"
        phuc_che_mat = False
        to_mau = False
        dung_phong_to_ai = False
        if phuong_phap_va_anh in ("telea", "ns"):
            phuong_phap_va_anh = "fmm_manual"
    st.caption(
        "Mặc định đã tăng độ sáng và độ tươi. Giảm độ bão hòa nếu màu da bị gắt. "
        "Lần đầu chạy AI trên CPU có thể chậm."
    )

da_tai_len = st.file_uploader(
    "Tải lên ảnh chân dung",
    type=["jpg", "jpeg", "png", "bmp", "tif", "tiff", "webp"],
)

if da_tai_len is None:
    st.info("Chọn một ảnh để bắt đầu.")
    st.stop()

du_lieu = np.frombuffer(da_tai_len.read(), dtype=np.uint8)
anh = cv2.imdecode(du_lieu, cv2.IMREAD_COLOR)
if anh is None:
    st.error("Không đọc được ảnh. Hãy thử định dạng JPG hoặc PNG.")
    st.stop()

tep_mat_na = st.file_uploader(
    "Mask vùng hỏng (tùy chọn, ảnh trắng đen cùng kích thước)",
    type=["png", "bmp", "tif", "tiff"],
)
va_anh_tu_dong = st.checkbox(
    "Tự phát hiện vùng hỏng (xước/rách)",
    value=False,
    help="Tự tạo mask từ vết xước/rách rồi vá. Bỏ chọn nếu đã có mask.",
)

def _ma_hoa_b64_png(bgr_anh):
    thanh_cong, da_ma_hoa = cv2.imencode(".png", bgr_anh)
    if not thanh_cong:
        return None
    return "data:image/png;base64," + base64.b64encode(
        da_ma_hoa.tobytes()
    ).decode("ascii")

def _giai_ma_b64_png(url_du_lieu):
    if not url_du_lieu or "," not in url_du_lieu:
        return None
    import base64 as _base64
    du_lieu_goi = url_du_lieu.split(",", 1)[1]
    tho = _base64.b64decode(du_lieu_goi)
    mang = np.frombuffer(tho, dtype=np.uint8)
    da_giai_ma = cv2.imdecode(mang, cv2.IMREAD_GRAYSCALE)
    if da_giai_ma is None:
        return None
    return chuan_hoa_mat_na(da_giai_ma, anh.shape)

mat_na_co_so = np.zeros(anh.shape[:2], dtype=np.uint8)
cac_chi_tiet = None
if tep_mat_na is not None:
    du_lieu_mat_na = np.frombuffer(tep_mat_na.read(), dtype=np.uint8)
    mat_na_da_tai_len = cv2.imdecode(du_lieu_mat_na, cv2.IMREAD_GRAYSCALE)
    if mat_na_da_tai_len is None:
        st.error("Không đọc được mask.")
        st.stop()
    if mat_na_da_tai_len.shape[:2] != anh.shape[:2]:
        st.error(
            "Mask phải cùng kích thước với ảnh gốc "
            f"({anh.shape[1]}×{anh.shape[0]})."
        )
        st.stop()
    mat_na_co_so = chuan_hoa_mat_na(mat_na_da_tai_len, anh.shape)
elif va_anh_tu_dong:
    cac_chi_tiet = phat_hien_chi_tiet_khuyet_diem(
        anh,
        nguong_toi=35,
        nguong_sang=235,
        gian_no=gian_no_khuyet_diem,
        dien_tich_toi_thieu=dien_tich_toi_thieu_khuyet_diem,
        do_nhay=do_nhay_khuyet_diem,
        k_tuong_phan=k_tuong_phan_khuyet_diem,
        thich_nghi=True,
        tuong_phan_cuc_bo=True,
        nguong_vet_xuoc=24,
    )
    mat_na_co_so = cac_chi_tiet["mask"]

st.subheader("Mask vùng hỏng")
st.caption(
    f"Pixel khuyết điểm: {thong_ke_mat_na(mat_na_co_so)['defect_pixels']} "
    f"({thong_ke_mat_na(mat_na_co_so)['defect_ratio'] * 100:.2f}% ảnh)."
)

if cac_chi_tiet is not None:
    cac_thanh_phan = cac_chi_tiet.get("components", [])
    if cac_thanh_phan:
        st.write(
            "Thành phần phát hiện: "
            + ", ".join(
                f"{phan_tu['kind']}({phan_tu['area']}px)" for phan_tu in cac_thanh_phan[:8]
            )
        )

canh_bao_mat = False
chieu_cao, chieu_rong = anh.shape[:2]
tam = mat_na_co_so[chieu_cao // 3: 2 * chieu_cao // 3, chieu_rong // 3: 2 * chieu_rong // 3]
if tam.size and (tam > 0).mean() > 0.01:
    canh_bao_mat = True
    st.warning(
        "Mask chạm vùng trung tâm ảnh (có thể là khuôn mặt). "
        "Hãy kiểm tra kỹ trước khi vá."
    )
    xac_nhan_mat = st.checkbox(
        "Tôi xác nhận cho phép vá trên vùng trung tâm",
        value=False,
    )
else:
    xac_nhan_mat = True

bgr_co_so = cv2.cvtColor(mat_na_co_so, cv2.COLOR_GRAY2BGR)
b64_anh = _ma_hoa_b64_png(anh)
b64_mat_na = _ma_hoa_b64_png(bgr_co_so)
ket_qua_khung_ve = trinh_sua_mat_na(
    b64_anh,
    mat_na=b64_mat_na,
    kich_thuoc_co_ve=kich_thuoc_co_ve,
    khoa="mask_editor",
)

mat_na_cuoi = mat_na_co_so
if ket_qua_khung_ve and isinstance(ket_qua_khung_ve, dict) and ket_qua_khung_ve.get("mask"):
    da_giai_ma = _giai_ma_b64_png(ket_qua_khung_ve["mask"])
    if da_giai_ma is not None:
        mat_na_cuoi = da_giai_ma

if canh_bao_mat and not xac_nhan_mat:
    st.error("Cần xác nhận trước khi vá vùng trung tâm.")
    st.stop()

st.image(
    sang_rgb(cv2.addWeighted(anh, 0.7, bgr_co_so, 0.3, 0)),
    caption="Overlay mask tự động",
    width="stretch",
)

xem_truoc = va_anh(anh, mat_na_cuoi, ban_kinh=ban_kinh_va_anh, phuong_phap=phuong_phap_va_anh)
st.image(
    sang_rgb(xem_truoc),
    caption="Xem trước vá vùng hỏng",
    width="stretch",
)

mat_na_va_anh = mat_na_cuoi

cac_quy_tac_mau = None
if tep_quy_tac_mau is not None:
    try:
        cac_quy_tac_mau = json.loads(tep_quy_tac_mau.read())
        if isinstance(cac_quy_tac_mau, dict):
            cac_quy_tac_mau = cac_quy_tac_mau.get("rules", [])
    except json.JSONDecodeError:
        st.error("File quy tắc màu không phải JSON hợp lệ.")
        st.stop()

if lua_chon_mau_dat_san != "(không)":
    mat_na_mau_dat_san = None
    if tep_mat_na_mau is not None:
        du_lieu_mat_na_mau_dat_san = np.frombuffer(tep_mat_na_mau.read(), dtype=np.uint8)
        mat_na_mau_dat_san = cv2.imdecode(du_lieu_mat_na_mau_dat_san, cv2.IMREAD_GRAYSCALE)
        if mat_na_mau_dat_san is None:
            st.error("Không đọc được mask vùng áo.")
            st.stop()
        if mat_na_mau_dat_san.shape[:2] != anh.shape[:2]:
            st.error(
                "Mask vùng áo phải cùng kích thước với ảnh gốc "
                f"({anh.shape[1]}×{anh.shape[0]})."
            )
            st.stop()
    cac_quy_tac_mau = list(cac_quy_tac_mau or [])
    cac_quy_tac_mau.append(
        quy_tac_mau_dat_san(
            lua_chon_mau_dat_san,
            mat_na=mat_na_mau_dat_san,
            cuong_do=cuong_do_mau_dat_san,
        )
    )

cau_hinh = CauHinhQuyTrinh(
    khu_nhieu=phuong_phap_khu_nhieu,
    cuong_do_khu_nhieu=cuong_do_khu_nhieu,
    phan_xu_ly_dip=phan_xu_ly_dip,
    ai_khong=ai_khong,
    co_dieu_kien=co_dieu_kien,
    clahe=kep_clahe,
    gamma=gamma,
    phong_to=phong_to,
    lam_net=lam_net,
    ban_kinh_lam_net=ban_kinh_lam_net,
    nguong_lam_net=nguong_lam_net,
    muot_sac_do=muot_sac_do,
    can_bang_trang=can_bang_trang,
    phuong_phap_va_anh=phuong_phap_va_anh,
    ban_kinh_va_anh=ban_kinh_va_anh,
    va_anh_tu_dong=va_anh_tu_dong,
    phuc_che_mat=phuc_che_mat,
    bo_may_phuc_che_mat=bo_may_phuc_che_mat,
    do_trung_thuc=do_trung_thuc,
    to_mau=to_mau,
    bo_may_to_mau=bo_may_to_mau,
    cuong_do_mau=cuong_do_mau,
    do_bao_hoa_mau=do_bao_hoa_mau,
    cac_quy_tac_mau=cac_quy_tac_mau,
    dung_phong_to_ai=dung_phong_to_ai,
)

try:
    with st.spinner("Đang xử lý ảnh..."):
        cac_buoc = phuc_che_mang(
            anh,
            cau_hinh,
            mat_na_va_anh=mat_na_va_anh,
            tra_ve_cac_buoc=True,
            co_dieu_kien=co_dieu_kien,
        )
        ket_qua = cac_buoc["finished"]
except KhongSanCoMoHinh as exc:
    st.error(str(exc))
    st.info(
        "Cài AI bằng `pip install -r requirements-ai.txt`, "
        "tải model bằng `python kich_ban/tai_ve_cac_mo_hinh.py --all`, "
        "hoặc bỏ chọn các bước AI để dùng pipeline CPU."
    )
    st.stop()
except Exception as exc:
    st.error(f"Lỗi xử lý: {exc}")
    st.stop()

chieu_cao, chieu_rong = ket_qua.shape[:2]
st.success(f"Đã xử lý xong: {chieu_rong} × {chieu_cao} px")

with st.expander("Kết quả trung gian"):
    cac_ten_buoc = [
        ("input", "Ảnh gốc"),
        ("preprocessed", "Tiền xử lý"),
        ("inpainted", "Vá vùng hỏng"),
        ("face_restored", "Phục hồi khuôn mặt"),
        ("colorized", "Tô màu"),
        ("upscaled", "Phóng to"),
        ("finished", "Hoàn thiện"),
    ]
    cac_cot = st.columns(2)
    for chi_so, (khoa, nhan_ten) in enumerate(cac_ten_buoc):
        if khoa in cac_buoc:
            anh_buoc = cac_buoc[khoa]
            if anh_buoc.shape[:2] != anh.shape[:2]:
                anh_buoc = cv2.resize(
                    anh_buoc,
                    (anh.shape[1], anh.shape[0]),
                    interpolation=cv2.INTER_AREA,
                )
            with cac_cot[chi_so % 2]:
                st.image(sang_rgb(anh_buoc), caption=nhan_ten, width="stretch")
    if "condition_info" in cac_buoc:
        thong_tin = cac_buoc["condition_info"]
        st.caption(
            "Phân tích ảnh: brightness={brightness:.1f}, contrast={contrast:.1f}, "
            "sharpness={sharpness:.1f}, noise={noise:.2f}, defect_ratio={defect_ratio:.4f}".format(
                **thong_tin
            )
        )

ket_qua_so_sanh = ket_qua
if ket_qua.shape[:2] != anh.shape[:2]:
    ket_qua_so_sanh = cv2.resize(
        ket_qua,
        (anh.shape[1], anh.shape[0]),
        interpolation=cv2.INTER_AREA,
    )


so_sanh_the, canh_the_theo_canh = st.tabs(
    ["Thanh trượt trước / sau", "So sánh cạnh nhau"]
)

with so_sanh_the:
    html, chieu_cao_thanh_phan = html_so_sanh(anh, ket_qua_so_sanh)
    st.iframe(html, height=chieu_cao_thanh_phan)

with canh_the_theo_canh:
    trai, phai = st.columns(2)
    with trai:
        st.subheader("Ảnh gốc")
        st.image(sang_rgb(anh), width="stretch")
    with phai:
        st.subheader("Sau xử lý")
        st.image(sang_rgb(ket_qua), width="stretch")

thanh_cong, da_ma_hoa = cv2.imencode(".png", ket_qua)
if thanh_cong:
    st.download_button(
        label="Tải kết quả PNG",
        data=da_ma_hoa.tobytes(),
        file_name="hoi_sinh_ky_uc.png",
        mime="image/png",
    )

st.warning(
    "Ảnh phục chế cần được gia đình và người có trách nhiệm kiểm tra. "
    "Không thêm huy hiệu, quân hàm hoặc chi tiết không có trong ảnh gốc."
)
