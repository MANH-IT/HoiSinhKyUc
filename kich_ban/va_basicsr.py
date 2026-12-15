import importlib.util
from pathlib import Path

NHAP_CU = (
    "from torchvision.transforms.functional_tensor import rgb_to_grayscale"
)
NHAP_MOI = "from torchvision.transforms.functional import rgb_to_grayscale"
MO_DUN_CU = "torchvision.transforms.functional_tensor"
MO_DUN_MOI = "torchvision.transforms.functional"


def chinh():
    dac_ta = importlib.util.find_spec("basicsr")
    if dac_ta is None or not dac_ta.submodule_search_locations:
        print("Khong tim thay basicsr trong moi truong hien tai.")
        return 1

    goc_goi = Path(list(dac_ta.submodule_search_locations)[0])
    da_doi = 0

    for duong_dan in goc_goi.rglob("*.py"):
        van_ban = duong_dan.read_text(encoding="utf-8")
        if MO_DUN_CU not in van_ban:
            continue

        da_cap_nhat = van_ban.replace(NHAP_CU, NHAP_MOI)
        da_cap_nhat = da_cap_nhat.replace(MO_DUN_CU, MO_DUN_MOI)
        if da_cap_nhat != van_ban:
            duong_dan.write_text(da_cap_nhat, encoding="utf-8")
            da_doi += 1
            print(f"Da va: {duong_dan}")

    print(f"Hoan tat. Da sua {da_doi} file trong {goc_goi}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(chinh())
