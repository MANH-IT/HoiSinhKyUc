import numpy as np


def _nhu_tensor(gia_tri):
    return gia_tri if isinstance(gia_tri, Tensor) else Tensor(gia_tri)


def _thu_hep(gradient, hinh_dang):
    gradient = np.asarray(gradient, dtype=np.float32)
    if gradient.shape == hinh_dang:
        return gradient
    if len(gradient.shape) < len(hinh_dang):
        raise ValueError("gradient khong khop de gop nguoc")
    cac_truc = list(range(len(gradient.shape) - len(hinh_dang)))
    for truc, kich_thuoc in enumerate(hinh_dang):
        truc_dao_ham = truc + len(gradient.shape) - len(hinh_dang)
        if kich_thuoc == 1 and gradient.shape[truc_dao_ham] != 1:
            cac_truc.append(truc_dao_ham)
    if cac_truc:
        gradient = np.sum(gradient, axis=tuple(cac_truc), keepdims=True)
    return gradient.reshape(hinh_dang)


class Tensor:
    def __init__(self, du_lieu, *, dao_ham_yeu_cau=False, cac_cha=(), ham_lan_truyen_nguoc=None):
        self.data = np.asarray(du_lieu, dtype=np.float32)
        self.requires_grad = bool(dao_ham_yeu_cau)
        self.grad = np.zeros_like(self.data, dtype=np.float32) if self.requires_grad else None
        self._cac_cha = tuple(cac_cha)
        self._ham_lan_truyen_nguoc = ham_lan_truyen_nguoc

    @property
    def shape(self):
        return self.data.shape

    @property
    def dtype(self):
        return self.data.dtype

    def zero_grad(self):
        if self.grad is not None:
            self.grad.fill(0.0)

    def backward(self, gradient=None):
        if not self.requires_grad:
            raise ValueError("tensor khong yeu cau gradient")
        if gradient is None:
            gradient = np.ones_like(self.data, dtype=np.float32)
        gradient = np.asarray(gradient, dtype=np.float32)
        if gradient.shape != self.shape:
            raise ValueError("gradient phai co cung shape voi tensor")
        thu_tu = []
        da_thay = set()

        def tham(tensor):
            if id(tensor) in da_thay:
                return
            da_thay.add(id(tensor))
            for cha in tensor._cac_cha:
                if cha.requires_grad:
                    tham(cha)
            thu_tu.append(tensor)

        tham(self)
        self.grad = self.grad + gradient
        for tensor in reversed(thu_tu):
            if tensor._ham_lan_truyen_nguoc is None:
                continue
            cac_dao_ham_cha = tensor._ham_lan_truyen_nguoc(tensor.grad)
            for cha, dao_ham_cha in zip(tensor._cac_cha, cac_dao_ham_cha):
                if not cha.requires_grad or dao_ham_cha is None:
                    continue
                cha.grad = cha.grad + _thu_hep(dao_ham_cha, cha.shape)

    def __add__(self, khac):
        khac = _nhu_tensor(khac)
        ket_qua = Tensor(
            self.data + khac.data,
            dao_ham_yeu_cau=self.requires_grad or khac.requires_grad,
            cac_cha=(self, khac),
            ham_lan_truyen_nguoc=lambda dao_ham: (dao_ham, dao_ham),
        )
        return ket_qua

    def __radd__(self, khac):
        return _nhu_tensor(khac) + self

    def __sub__(self, khac):
        return self + (-_nhu_tensor(khac))

    def __rsub__(self, khac):
        return _nhu_tensor(khac) + (-self)

    def __neg__(self):
        return Tensor(
            -self.data,
            dao_ham_yeu_cau=self.requires_grad,
            cac_cha=(self,),
            ham_lan_truyen_nguoc=lambda dao_ham: (-dao_ham,),
        )

    def __mul__(self, khac):
        khac = _nhu_tensor(khac)
        ket_qua = Tensor(
            self.data * khac.data,
            dao_ham_yeu_cau=self.requires_grad or khac.requires_grad,
            cac_cha=(self, khac),
            ham_lan_truyen_nguoc=lambda dao_ham: (dao_ham * khac.data, dao_ham * self.data),
        )
        return ket_qua

    def __rmul__(self, khac):
        return _nhu_tensor(khac) * self

    def relu(self):
        return relu(self)

    def sigmoid(self):
        return sigmoid(self)

    def clip(self, thap, cao):
        return clip(self, thap, cao)

    def sum(self):
        return giam_tong(self)

    def mean(self):
        return giam_trung_binh(self)


class ThamSo(Tensor):
    def __init__(self, du_lieu):
        super().__init__(du_lieu, dao_ham_yeu_cau=True)


class MoDun:
    def parameters(self):
        tim_thay = []

        def thu_thap(gia_tri):
            if isinstance(gia_tri, ThamSo):
                tim_thay.append(gia_tri)
            elif isinstance(gia_tri, MoDun):
                tim_thay.extend(gia_tri.parameters())
            elif isinstance(gia_tri, (list, tuple)):
                for phan_tu in gia_tri:
                    thu_thap(phan_tu)
            elif isinstance(gia_tri, dict):
                for phan_tu in gia_tri.values():
                    thu_thap(phan_tu)

        for gia_tri in self.__dict__.values():
            thu_thap(gia_tri)
        return tim_thay

    def zero_grad(self):
        for tham_so_don in self.parameters():
            tham_so_don.zero_grad()


def so_luong_cac_tham_so(mo_dun):
    return sum(tham_so_don.data.size for tham_so_don in mo_dun.parameters())


def relu(tensor):
    return Tensor(
        np.maximum(tensor.data, 0.0),
        dao_ham_yeu_cau=tensor.requires_grad,
        cac_cha=(tensor,),
        ham_lan_truyen_nguoc=lambda dao_ham: (dao_ham * (tensor.data > 0.0),),
    )


def sigmoid(tensor):
    cac_gia_tri = 1.0 / (1.0 + np.exp(-tensor.data))
    return Tensor(
        cac_gia_tri,
        dao_ham_yeu_cau=tensor.requires_grad,
        cac_cha=(tensor,),
        ham_lan_truyen_nguoc=lambda dao_ham: (dao_ham * cac_gia_tri * (1.0 - cac_gia_tri),),
    )


def clip(tensor, thap, cao):
    if float(thap) >= float(cao):
        raise ValueError("low phai nho hon high")
    return Tensor(
        np.clip(tensor.data, thap, cao),
        dao_ham_yeu_cau=tensor.requires_grad,
        cac_cha=(tensor,),
        ham_lan_truyen_nguoc=lambda dao_ham: (dao_ham * ((tensor.data > thap) & (tensor.data < cao)),),
    )


def noi(tensors, truc=1):
    tensors = tuple(tensors)
    if not tensors:
        raise ValueError("danh sach tensor khong duoc rong")
    du_lieu = np.concatenate([tensor.data for tensor in tensors], axis=truc)
    cac_cha = tuple(tensor for tensor in tensors if tensor.requires_grad)
    cac_kich_thuoc_cha = [tensor.shape[truc] for tensor in cac_cha]

    def chia_dao_ham(dao_ham):
        lat_cat = []
        do_doi = 0
        for kich_thuoc in cac_kich_thuoc_cha:
            chi_so = [slice(None)] * len(dao_ham.shape)
            chi_so[truc] = slice(do_doi, do_doi + kich_thuoc)
            lat_cat.append(dao_ham[tuple(chi_so)])
            do_doi += kich_thuoc
        return tuple(lat_cat)

    return Tensor(
        du_lieu,
        dao_ham_yeu_cau=any(tensor.requires_grad for tensor in tensors),
        cac_cha=cac_cha,
        ham_lan_truyen_nguoc=chia_dao_ham,
    )


def giam_tong(tensor):
    return Tensor(
        np.array(np.sum(tensor.data), dtype=np.float32),
        dao_ham_yeu_cau=tensor.requires_grad,
        cac_cha=(tensor,),
        ham_lan_truyen_nguoc=lambda dao_ham: (np.full(tensor.shape, float(dao_ham), dtype=np.float32),),
    )


def giam_trung_binh(tensor):
    return Tensor(
        np.array(np.mean(tensor.data), dtype=np.float32),
        dao_ham_yeu_cau=tensor.requires_grad,
        cac_cha=(tensor,),
        ham_lan_truyen_nguoc=lambda dao_ham: (np.full(tensor.shape, float(dao_ham) / tensor.data.size, dtype=np.float32),),
    )


def _chieu_dau_ra_tich_chap(kich_thuoc, nhan, buoc_truot, phan_dem):
    ket_qua = (kich_thuoc + 2 * phan_dem - nhan) // buoc_truot + 1
    if ket_qua <= 0:
        raise ValueError("input qua nho cho kernel/stride/padding da cho")
    return ket_qua


def _ol_anh2c(du_lieu, h_nhan, w_nhan, buoc_truot, phan_dem):
    lo, cac_kenh, chieu_cao, chieu_rong = du_lieu.shape
    h_ra = _chieu_dau_ra_tich_chap(chieu_cao, h_nhan, buoc_truot, phan_dem)
    w_ra = _chieu_dau_ra_tich_chap(chieu_rong, w_nhan, buoc_truot, phan_dem)
    da_dem = np.pad(
        du_lieu,
        ((0, 0), (0, 0), (phan_dem, phan_dem), (phan_dem, phan_dem)),
        mode="constant",
    )
    cac_cot_luoi = np.empty((lo, cac_kenh, h_nhan, w_nhan, h_ra, w_ra), dtype=du_lieu.dtype)
    for hang in range(h_nhan):
        for cot in range(w_nhan):
            cac_cot_luoi[:, :, hang, cot, :, :] = da_dem[
                :,
                :,
                hang : hang + buoc_truot * h_ra : buoc_truot,
                cot : cot + buoc_truot * w_ra : buoc_truot,
            ]
    return cac_cot_luoi, da_dem


def _m_cot2i(cac_cot_luoi, da_dem, buoc_truot):
    lo, cac_kenh, h_nhan, w_nhan, h_ra, w_ra = cac_cot_luoi.shape
    ket_qua = np.zeros_like(da_dem)
    for hang in range(h_nhan):
        for cot in range(w_nhan):
            for hang_ra in range(h_ra):
                for cot_ra in range(w_ra):
                    ket_qua[
                        :,
                        :,
                        hang_ra * buoc_truot + hang,
                        cot_ra * buoc_truot + cot,
                    ] += cac_cot_luoi[:, :, hang, cot, hang_ra, cot_ra]
    return ket_qua


def tich_chap2d(tensor_dau_vao, trong_so, do_lech=None, *, buoc_truot=1, phan_dem=1):
    if tensor_dau_vao.data.ndim != 4:
        raise ValueError("conv2d can input NCHW")
    if trong_so.data.ndim != 4:
        raise ValueError("weight phai co dang OIHW")
    lo, cac_kenh, chieu_cao, chieu_rong = tensor_dau_vao.shape
    cac_kenh_ra, trong_cac_kenh, h_nhan, w_nhan = trong_so.shape
    if cac_kenh != trong_cac_kenh:
        raise ValueError("so kenh input khong khop weight")
    h_ra = _chieu_dau_ra_tich_chap(chieu_cao, h_nhan, buoc_truot, phan_dem)
    w_ra = _chieu_dau_ra_tich_chap(chieu_rong, w_nhan, buoc_truot, phan_dem)
    cac_cot_luoi, da_dem = _ol_anh2c(tensor_dau_vao.data, h_nhan, w_nhan, buoc_truot, phan_dem)
    cac_cot_phang = cac_cot_luoi.reshape(lo, cac_kenh * h_nhan * w_nhan, h_ra * w_ra)
    trong_so_phang = trong_so.data.reshape(cac_kenh_ra, cac_kenh * h_nhan * w_nhan)
    dau_ra = np.einsum("ci,nim->ncm", trong_so_phang, cac_cot_phang).reshape(lo, cac_kenh_ra, h_ra, w_ra)
    if do_lech is not None:
        dau_ra = dau_ra + do_lech.data.reshape(1, cac_kenh_ra, 1, 1)
    cac_cha = [tensor_dau_vao, trong_so] if do_lech is None else [tensor_dau_vao, trong_so, do_lech]

    def lan_truyen_nguoc(dao_ham):
        phang_cot_dao_ham = None
        dao_ham_phang = dao_ham.reshape(lo, cac_kenh_ra, h_ra * w_ra)
        if trong_so.requires_grad:
            dao_ham_trong_so_phang = np.einsum("ncm,nim->ci", dao_ham_phang, cac_cot_phang)
            dao_ham_trong_so = dao_ham_trong_so_phang.reshape(trong_so.shape)
        else:
            dao_ham_trong_so = None
        if tensor_dau_vao.requires_grad:
            phang_cot_dao_ham = np.einsum("ncm,ci->nim", dao_ham_phang, trong_so_phang)
            cac_cot_dao_ham = phang_cot_dao_ham.reshape(cac_cot_luoi.shape)
            da_dem_dao_ham = _m_cot2i(cac_cot_dao_ham, da_dem, buoc_truot)
            y_dem = slice(phan_dem, phan_dem + chieu_cao)
            x_dem = slice(phan_dem, phan_dem + chieu_rong)
            dao_ham_dau_vao = da_dem_dao_ham[:, :, y_dem, x_dem]
        else:
            dao_ham_dau_vao = None
        if do_lech is not None and do_lech.requires_grad:
            dao_ham_do_lech = np.sum(dao_ham, axis=(0, 2, 3))
        else:
            dao_ham_do_lech = None
        return dao_ham_dau_vao, dao_ham_trong_so, dao_ham_do_lech

    return Tensor(
        dau_ra,
        dao_ham_yeu_cau=any(cha.requires_grad for cha in cac_cha),
        cac_cha=tuple(cac_cha),
        ham_lan_truyen_nguoc=lan_truyen_nguoc,
    )


def noi_suy_gan_nhat(tensor_dau_vao, kich_thuoc):
    if tensor_dau_vao.data.ndim != 4:
        raise ValueError("interpolate can input NCHW")
    h_muc_tieu, w_muc_tieu = int(kich_thuoc[0]), int(kich_thuoc[1])
    if h_muc_tieu <= 0 or w_muc_tieu <= 0:
        raise ValueError("size phai lon hon 0")
    h_nguon, w_nguon = tensor_dau_vao.shape[2], tensor_dau_vao.shape[3]
    chi_so_hang = np.clip(np.floor((np.arange(h_muc_tieu) + 0.5) * h_nguon / h_muc_tieu).astype(int), 0, h_nguon - 1)
    chi_so_cot = np.clip(np.floor((np.arange(w_muc_tieu) + 0.5) * w_nguon / w_muc_tieu).astype(int), 0, w_nguon - 1)
    dau_ra = np.take(np.take(tensor_dau_vao.data, chi_so_hang, axis=2), chi_so_cot, axis=3)

    def lan_truyen_nguoc(dao_ham):
        dao_ham_dau_vao = np.zeros_like(tensor_dau_vao.data)
        for hang_muc_tieu, hang_nguon in enumerate(chi_so_hang):
            for cot_muc_tieu, cot_nguon in enumerate(chi_so_cot):
                dao_ham_dau_vao[:, :, hang_nguon, cot_nguon] += dao_ham[:, :, hang_muc_tieu, cot_muc_tieu]
        return (dao_ham_dau_vao,)

    return Tensor(
        dau_ra,
        dao_ham_yeu_cau=tensor_dau_vao.requires_grad,
        cac_cha=(tensor_dau_vao,),
        ham_lan_truyen_nguoc=lan_truyen_nguoc,
    )
