import argparse
import sys
import urllib.request
from pathlib import Path

GOC_DU_AN = Path(__file__).resolve().parents[1]
THU_MUC_MO_HINH = GOC_DU_AN / "models"
THU_MUC_TO_MAU = THU_MUC_MO_HINH / "colorization"

CAC_MO_HINH = {
    "gfpgan": (
        "GFPGANv1.4.pth",
        "https://github.com/TencentARC/GFPGAN/releases/download/"
        "v1.3.0/GFPGANv1.4.pth",
    ),
    "realesrgan": (
        "RealESRGAN_x4plus.pth",
        "https://github.com/xinntao/Real-ESRGAN/releases/download/"
        "v0.1.0/RealESRGAN_x4plus.pth",
    ),
    "codeformer": (
        "codeformer.pth",
        "https://github.com/sczhou/CodeFormer/releases/download/"
        "v0.1.0/codeformer.pth",
    ),
}

CAC_MO_HINH_TO_MAU = [
    (
        "colorization_deploy_v2.prototxt",
        "https://raw.githubusercontent.com/richzhang/colorization/"
        "caffe/colorization/models/colorization_deploy_v2.prototxt",
    ),
    (
        "colorization_release_v2.caffemodel",
        "https://github.com/spmallick/learnopencv/releases/download/"
        "Colorization/colorization_release_v2.caffemodel",
    ),
    (
        "pts_in_hull.npy",
        "https://raw.githubusercontent.com/richzhang/colorization/"
        "caffe/colorization/resources/pts_in_hull.npy",
    ),
]


def tai_ve(url, dich, ep=False):
    dich = Path(dich)
    if dich.exists() and not ep:
        print(f"Bo qua (da co): {dich}")
        return

    dich.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "hoi-sinh-ky-uc/1.0"},
    )

    print(f"Dang tai: {url}")
    print(f" -> {dich}")
    with urllib.request.urlopen(request) as dap_ung:
        tong = int(dap_ung.headers.get("Content-Length", 0))
        da_tai = 0
        with open(dich, "wb") as dau_ra:
            while True:
                manh = dap_ung.read(1024 * 1024)
                if not manh:
                    break
                dau_ra.write(manh)
                da_tai += len(manh)
                if tong > 0:
                    phan_tram = da_tai * 100 / tong
                    print(
                        f"\r  {da_tai / 1048576:.1f} MB / "
                        f"{tong / 1048576:.1f} MB ({phan_tram:.1f}%)",
                        end="",
                        flush=True,
                    )
    print()
    print(f"Xong: {dich}")


def dung_bo_phan_tich():
    bo_phan_tich = argparse.ArgumentParser(description="Tai model AI cho du an")
    bo_phan_tich.add_argument("--all", action="store_true", help="Tai tat ca model")
    bo_phan_tich.add_argument("--gfpgan", action="store_true", help="Tai GFPGAN")
    bo_phan_tich.add_argument(
        "--realesrgan",
        action="store_true",
        help="Tai Real-ESRGAN",
    )
    bo_phan_tich.add_argument(
        "--colorization",
        action="store_true",
        help="Tai model to mau Caffe", dest="ket_qua_to_mau",
    )
    bo_phan_tich.add_argument(
        "--codeformer",
        action="store_true",
        help="Tai CodeFormer",
    )
    bo_phan_tich.add_argument(
        "--force",
        action="store_true",
        help="Tai lai du file da ton tai", dest="ep",
    )
    return bo_phan_tich


def chinh(doi_so=None):
    tham_so = dung_bo_phan_tich().parse_args(doi_so)
    da_chon = []
    if tham_so.all:
        da_chon = list(CAC_MO_HINH) + ["colorization"]
    else:
        if tham_so.gfpgan:
            da_chon.append("gfpgan")
        if tham_so.realesrgan:
            da_chon.append("realesrgan")
        if tham_so.ket_qua_to_mau:
            da_chon.append("colorization")
        if tham_so.codeformer:
            da_chon.append("codeformer")
        if not da_chon:
            da_chon = list(CAC_MO_HINH) + ["colorization"]

    for ten in da_chon:
        try:
            if ten == "colorization":
                for ten_tep, url in CAC_MO_HINH_TO_MAU:
                    tai_ve(
                        url,
                        THU_MUC_TO_MAU / ten_tep,
                        ep=tham_so.ep,
                    )
            else:
                ten_tep, url = CAC_MO_HINH[ten]
                tai_ve(url, THU_MUC_MO_HINH / ten_tep, ep=tham_so.ep)
        except Exception as exc:
            print(f"Loi khi tai {ten}: {exc}", file=sys.stderr)
            return 1

    print("Hoan tat. Kiem tra thu muc models/.")
    return 0


if __name__ == "__main__":
    raise SystemExit(chinh())
