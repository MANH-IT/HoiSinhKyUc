# Vi sao giu ca research/dip va src/filters_manual

Hai module cung cai dat bilateral, gamma, unsharp mask va chuyen mau xam,
nhung phuc vu hai muc dich khac nhau va khong the gop ma khong doi hanh vi.

## Khac biet ve hop dong API

| Ham | `ma_nguon/bo_loc_thu_cong.py` | `nghien_cuu/dip/` |
| --- | --- | --- |
| Thu tu kenh | BGR, giong OpenCV | RGB hoac BGR tuy tham so |
| Mien gia tri float | Gia tri tuy y (thuong 0..255) | Bat buoc 0..1, tra ve 0..1 |
| Bilateral | Anh mau hoac xam, cua so tron, `diameter`, `sigma_color` | Chi anh xam 2D, cua so vuong, `radius`, `sigma_range`, `row_chunk` |
| Gamma | `O = 255 * (I/255)^(1/gamma)`, chi uint8 | `O = (I/255)^gamma`, ho tro float va `output_dtype` |
| Unsharp | Nguong cung tren do lon chi tiet, `amount` | Nguong mem qua blur cua do lon, `strength`, `padding` |
| Kiem tra dau vao | Toi thieu | Kiem tra chat: NaN/inf, mien float, so kenh, kieu du lieu |

## Ly do khong gop

- `ma_nguon/bo_loc_thu_cong.py` la duong production, uu tien toc do va tuong thich
  BGR uint8 voi phan con lai cua pipeline.
- `nghien_cuu/dip/` la cai dat doc lap phuc vu tai lap thi nghiem: mien float
  0..1, kiem tra bien chat va cac tham so khac. Gop se doi ket qua so va lam
  sai cac benchmark da cong bo trong `docs/research/phase*_benchmark.json`.
- Doi huong gamma hoac doi cua so bilateral se lam lech ket qua so sanh voi
  tai lieu tham chieu va lam hong bo test research hien co.

## Quy uoc

- Code production chi import tu `ma_nguon/`.
- `nghien_cuu/dip/` khong duoc import boi `ma_nguon/` hay `giao_dien/`.
- Khi sua mot cong thuc, phai sua ca hai neu muon giu ket qua tuong duong;
  nguoc lai phai ghi ro trong commit va cap nhat tai lieu nay.
