import os
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")


class KhongSanCoMoHinh(RuntimeError):
    pass


class BoPhucCheMat:
    def __init__(self, duong_dan_mo_hinh, phong_to=1):
        self.duong_dan_mo_hinh = Path(duong_dan_mo_hinh)
        self.phong_to = int(phong_to)

    def phuc_che(self, bgr_anh, trong_so_do_trung_thuc=0.7):
        if not self.duong_dan_mo_hinh.exists():
            raise KhongSanCoMoHinh(
                f"Khong tim thay model GFPGAN: {self.duong_dan_mo_hinh}"
            )

        try:
            from gfpgan import GFPGANer
        except ImportError as exc:
            raise KhongSanCoMoHinh(
                "Chua cai GFPGAN. Chay: pip install -r requirements-ai.txt"
            ) from exc

        bo_phuc_che = GFPGANer(
            model_path=str(self.duong_dan_mo_hinh),
            upscale=self.phong_to,
            arch="clean",
            channel_multiplier=2,
            bg_upsampler=None,
        )
        _, _, da_phuc_che = bo_phuc_che.enhance(
            bgr_anh,
            has_aligned=False,
            only_center_face=False,
            paste_back=True,
            weight=float(trong_so_do_trung_thuc),
        )
        if da_phuc_che is None:
            raise RuntimeError("GFPGAN khong tim thay khuon mat de phuc hoi")
        return da_phuc_che


class BoPhucCheCodeformer:
    """Phuc hoi khuon mat bang CodeFormer (thay the tuy chon cho GFPGAN)."""

    def __init__(self, duong_dan_mo_hinh, phong_to=1, thiet_bi=None):
        self.duong_dan_mo_hinh = Path(duong_dan_mo_hinh)
        self.phong_to = int(phong_to)
        self.device = thiet_bi

    def _tai_lop_codeformer(self):
        cac_ung_vien = (
            ("codeformer.models.codeformer", "CodeFormer"),
            ("codeformer", "CodeFormer"),
        )
        for ten_mo_dun, thuoc_tinh in cac_ung_vien:
            try:
                mo_dun = __import__(ten_mo_dun, fromlist=[thuoc_tinh])
            except ImportError:
                continue
            cls = getattr(mo_dun, thuoc_tinh, None)
            if cls is not None:
                return cls
        return None

    def phuc_che(self, bgr_anh, trong_so_do_trung_thuc=0.7):
        if not self.duong_dan_mo_hinh.exists():
            raise KhongSanCoMoHinh(
                f"Khong tim thay model CodeFormer: {self.duong_dan_mo_hinh}"
            )

        codeformer_cls = self._tai_lop_codeformer()
        if codeformer_cls is None:
            raise KhongSanCoMoHinh(
                "Chua cai CodeFormer. Cai tu source: "
                "https://github.com/sczhou/CodeFormer"
            )

        try:
            import torch
        except ImportError as exc:
            raise KhongSanCoMoHinh(
                "Chua cai PyTorch. Chay: pip install -r requirements-ai.txt"
            ) from exc

        thiet_bi = self.device
        if thiet_bi is None:
            thiet_bi = "cuda" if torch.cuda.is_available() else "cpu"

        try:
            # Tai model.
            mang_net = codeformer_cls(
                dim_embd=512,
                codebook_size=1024,
                n_head=8,
                n_layers=9,
                connect_list=["32", "64", "128", "256"],
            )
            diem_luu = torch.load(
                str(self.duong_dan_mo_hinh),
                map_location="cpu",
            )
            tu_dien_trang_thai = diem_luu.get("params_ema", diem_luu)
            mang_net.load_state_dict(tu_dien_trang_thai, strict=False)
            mang_net.to(thiet_bi).eval()

            # Tien xu ly anh.
            from basicsr.utils import img2tensor, tensor2img

            hinh_anh = bgr_anh.copy()
            tensor = img2tensor(hinh_anh / 255.0, bgr2rgb=True, float32=True)
            tensor = (tensor - 0.5) / 0.5

            with torch.no_grad():
                dau_ra = mang_net(
                    tensor.unsqueeze(0).to(thiet_bi),
                    w=float(trong_so_do_trung_thuc),
                    adain=True,
                )
                if isinstance(dau_ra, (tuple, list)):
                    dau_ra = dau_ra[0]
            da_phuc_che = tensor2img(
                dau_ra,
                rgb2bgr=True,
                min_max=(-1, 1),
            )
            da_phuc_che = np.clip(da_phuc_che, 0, 255).astype(np.uint8)

            if self.phong_to > 1 and self.phong_to != 1:
                da_phuc_che = cv2.resize(
                    da_phuc_che,
                    None,
                    fx=self.phong_to,
                    fy=self.phong_to,
                    interpolation=cv2.INTER_LANCZOS4,
                )
            return da_phuc_che
        except Exception as exc:
            raise KhongSanCoMoHinh(
                f"Loi khi chay CodeFormer: {exc}"
            ) from exc


class BoPhongToRealesrgan:
    def __init__(self, duong_dan_mo_hinh, ti_le=4, o_luoi=0, nua=False):
        self.duong_dan_mo_hinh = Path(duong_dan_mo_hinh)
        self.scale = int(ti_le)
        self.tile = int(o_luoi)
        self.half = bool(nua)

    def phong_to(self, bgr_anh, ti_le_ra=4):
        if not self.duong_dan_mo_hinh.exists():
            raise KhongSanCoMoHinh(
                f"Khong tim thay model Real-ESRGAN: {self.duong_dan_mo_hinh}"
            )

        try:
            from basicsr.archs.rrdbnet_arch import RRDBNet
            from realesrgan import RealESRGANer
        except ImportError as exc:
            raise KhongSanCoMoHinh(
                "Chua cai Real-ESRGAN. Chay: pip install -r requirements-ai.txt"
            ) from exc

        mo_hinh = RRDBNet(
            num_in_ch=3,
            num_out_ch=3,
            num_feat=64,
            num_block=23,
            num_grow_ch=32,
            scale=self.scale,
        )
        bo_tang_mau = RealESRGANer(
            scale=self.scale,
            model_path=str(self.duong_dan_mo_hinh),
            model=mo_hinh,
            tile=self.tile,
            tile_pad=10,
            pre_pad=0,
            half=self.half,
        )
        dau_ra, _ = bo_tang_mau.enhance(bgr_anh, outscale=int(ti_le_ra))
        return dau_ra


@lru_cache(maxsize=2)
def _tai_bo_to_mau_caffe(duong_dan_prototxt, duong_dan_caffemodel, duong_dan_diem):
    cac_duong_dan = [Path(duong_dan_prototxt), Path(duong_dan_caffemodel), Path(duong_dan_diem)]
    thieu = [str(duong_dan) for duong_dan in cac_duong_dan if not duong_dan.exists()]
    if thieu:
        raise KhongSanCoMoHinh(
            "Chua tai model to mau. Thieu: " + ", ".join(thieu)
        )

    mang_net = cv2.dnn.readNetFromCaffe(str(cac_duong_dan[0]), str(cac_duong_dan[1]))
    diem = np.load(str(cac_duong_dan[2])).transpose().reshape(2, 313, 1, 1)
    lop8 = mang_net.getLayerId("class8_ab")
    tich_chap8 = mang_net.getLayerId("conv8_313_rh")
    mang_net.getLayer(lop8).blobs = [diem.astype("float32")]
    mang_net.getLayer(tich_chap8).blobs = [
        np.full([1, 313], 2.606, dtype="float32")
    ]
    return mang_net


class BoToMauCaffe:
    def __init__(
        self,
        duong_dan_prototxt,
        duong_dan_caffemodel,
        duong_dan_diem,
        cuong_do_mau=0.85,
        do_bao_hoa=1.0,
    ):
        self.duong_dan_prototxt = Path(duong_dan_prototxt)
        self.duong_dan_caffemodel = Path(duong_dan_caffemodel)
        self.duong_dan_diem = Path(duong_dan_diem)
        self.cuong_do_mau = float(np.clip(cuong_do_mau, 0.0, 1.0))
        self.do_bao_hoa = max(0.0, float(do_bao_hoa))

    def to_mau(self, bgr_anh):
        if bgr_anh is None or bgr_anh.size == 0:
            raise ValueError("Anh dau vao rong")

        bgr_anh = np.asarray(bgr_anh)
        if bgr_anh.ndim == 2:
            bgr_anh = cv2.cvtColor(bgr_anh, cv2.COLOR_GRAY2BGR)
        elif bgr_anh.ndim == 3 and bgr_anh.shape[2] == 4:
            bgr_anh = cv2.cvtColor(bgr_anh, cv2.COLOR_BGRA2BGR)
        if bgr_anh.dtype != np.uint8:
            bgr_anh = np.clip(bgr_anh, 0, 255).astype(np.uint8)

        mang_net = _tai_bo_to_mau_caffe(
            str(self.duong_dan_prototxt),
            str(self.duong_dan_caffemodel),
            str(self.duong_dan_diem),
        )

        da_co_gian = bgr_anh.astype("float32") / 255.0
        lab = cv2.cvtColor(da_co_gian, cv2.COLOR_BGR2LAB)

        xam = cv2.cvtColor(bgr_anh, cv2.COLOR_BGR2GRAY)
        bgr_xam = cv2.cvtColor(xam, cv2.COLOR_GRAY2BGR)
        lab_xam = cv2.cvtColor(
            bgr_xam.astype("float32") / 255.0,
            cv2.COLOR_BGR2LAB,
        )
        da_doi_kich_thuoc = cv2.resize(lab_xam, (224, 224))
        do_sang = da_doi_kich_thuoc[:, :, 0] - 50

        mang_net.setInput(cv2.dnn.blobFromImage(do_sang))
        ab = mang_net.forward()[0, :, :, :].transpose((1, 2, 0))
        ab = cv2.resize(ab, (bgr_anh.shape[1], bgr_anh.shape[0]))

        l_goc = lab[:, :, 0]
        a_goc = lab[:, :, 1]
        b_goc = lab[:, :, 2]

        a_moi = a_goc + (ab[:, :, 0] - a_goc) * self.cuong_do_mau
        b_moi = b_goc + (ab[:, :, 1] - b_goc) * self.cuong_do_mau
        a_moi = np.clip(a_moi * self.do_bao_hoa, -127.0, 127.0)
        b_moi = np.clip(b_moi * self.do_bao_hoa, -127.0, 127.0)

        da_gop = np.dstack([l_goc, a_moi, b_moi]).astype("float32")
        ket_qua = cv2.cvtColor(da_gop, cv2.COLOR_LAB2BGR)
        return np.clip(ket_qua * 255.0, 0, 255).astype(np.uint8)


class BoToMauDeoldify:
    def __init__(self, nghe_thuat=True, ve_he_so=35):
        self.nghe_thuat = bool(nghe_thuat)
        self.ve_he_so = int(ve_he_so)

    def to_mau(self, bgr_anh):
        try:
            from deoldify.visualize import get_image_colorizer
            from PIL import Image
        except ImportError as exc:
            raise KhongSanCoMoHinh(
                "Chua cai DeOldify. Xem huong dan cai dat trong README."
            ) from exc

        bo_to_mau = get_image_colorizer(artistic=self.nghe_thuat)
        nguon = Image.fromarray(
            cv2.cvtColor(bgr_anh, cv2.COLOR_BGR2RGB)
        )
        ket_qua = bo_to_mau.get_transformed_image(
            nguon,
            render_factor=self.ve_he_so,
            watermarked=False,
        )
        if ket_qua is None:
            raise RuntimeError("DeOldify khong tao duoc anh mau")

        mang = np.asarray(ket_qua.convert("RGB"))
        return cv2.cvtColor(mang, cv2.COLOR_RGB2BGR)
