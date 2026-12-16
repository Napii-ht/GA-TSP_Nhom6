import math
import random
import time
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

@dataclass
class WOAConfig:
    pop_size: int = 100           # số cá voi trong đàn
    max_iter: int = 500           # số vòng lặp
    b: float = 1.0                # hằng số hình xoắn ốc
    seed: Optional[int] = None    # cố định để chạy lại ra cùng kết quả


@dataclass
class WOAResult:
    best_tour: np.ndarray                                   # lộ trình tốt nhất (hoán vị 0..n-1)
    best_cost: float                                        # độ dài lộ trình tốt nhất
    history: List[float] = field(default_factory=list)      # chi phí tốt nhất sau mỗi vòng
    runtime: float = 0.0                                    # giây



def khoa_thanh_lo_trinh(khoa):
    return np.argsort(khoa)


def tinh_do_dai(lo_trinh, ma_tran_khoang_cach):
    thanh_pho_ke_tiep = np.roll(lo_trinh, -1)
    return float(ma_tran_khoang_cach[lo_trinh, thanh_pho_ke_tiep].sum())


def chuan_hoa_khoa(khoa):
    thu_hang = np.argsort(np.argsort(khoa))
    return thu_hang / len(khoa)



def bao_vay(vi_tri_hien_tai, vi_tri_muc_tieu, he_so_A, he_so_C):
    khoang_cach = np.abs(he_so_C * vi_tri_muc_tieu - vi_tri_hien_tai)
    return vi_tri_muc_tieu - he_so_A * khoang_cach


def tan_cong_xoan_oc(vi_tri_hien_tai, vi_tri_tot_nhat, b):
    l = random.uniform(-1, 1)
    khoang_cach = np.abs(vi_tri_tot_nhat - vi_tri_hien_tai)
    he_so_xoan_oc = math.exp(b * l) * math.cos(2 * math.pi * l)
    return khoang_cach * he_so_xoan_oc + vi_tri_tot_nhat


def cap_nhat_mot_ca_voi(vi_tri_hien_tai, vi_tri_tot_nhat, ca_the_ca_voi, a, b):
    he_so_A = 2 * a * random.random() - a
    he_so_C = 2 * random.random()

    if random.random() < 0.5:
        if abs(he_so_A) < 1:
            vi_tri_moi = bao_vay(vi_tri_hien_tai, vi_tri_tot_nhat, he_so_A, he_so_C)
        else:
            ca_voi_ngau_nhien = random.choice(ca_the_ca_voi)
            vi_tri_moi = bao_vay(vi_tri_hien_tai, ca_voi_ngau_nhien, he_so_A, he_so_C)
    else:
        vi_tri_moi = tan_cong_xoan_oc(vi_tri_hien_tai, vi_tri_tot_nhat, b)

    return chuan_hoa_khoa(vi_tri_moi)



def solve(dist, config=None, callback=None):
    cau_hinh = config or WOAConfig()
    ma_tran_khoang_cach = np.asarray(dist, dtype=float)
    so_thanh_pho = len(ma_tran_khoang_cach)

    if (ma_tran_khoang_cach.ndim != 2
            or ma_tran_khoang_cach.shape[0] != ma_tran_khoang_cach.shape[1]
            or so_thanh_pho < 3):
        raise ValueError("dist phải là ma trận vuông, kích thước >= 3")
    if cau_hinh.pop_size < 2 or cau_hinh.max_iter < 1:
        raise ValueError("pop_size phải >= 2 và max_iter phải >= 1")

    random.seed(cau_hinh.seed)
    np.random.seed(cau_hinh.seed)
    thoi_diem_bat_dau = time.perf_counter()

    ca_the_ca_voi = [np.random.random(so_thanh_pho) for _ in range(cau_hinh.pop_size)]

    vi_tri_tot_nhat = ca_the_ca_voi[0].copy()
    chi_phi_tot_nhat = tinh_do_dai(khoa_thanh_lo_trinh(vi_tri_tot_nhat), ma_tran_khoang_cach)

    for ca_voi in ca_the_ca_voi:
        chi_phi = tinh_do_dai(khoa_thanh_lo_trinh(ca_voi), ma_tran_khoang_cach)
        if chi_phi < chi_phi_tot_nhat:
            vi_tri_tot_nhat = ca_voi.copy()
            chi_phi_tot_nhat = chi_phi

    lich_su = []

    for vong_lap in range(cau_hinh.max_iter):
        a = 2 * (1 - vong_lap / cau_hinh.max_iter)    # giảm từ 2 về 0

        for i in range(cau_hinh.pop_size):
            ca_the_ca_voi[i] = cap_nhat_mot_ca_voi(
                ca_the_ca_voi[i], vi_tri_tot_nhat, ca_the_ca_voi, a, cau_hinh.b
            )

            chi_phi = tinh_do_dai(khoa_thanh_lo_trinh(ca_the_ca_voi[i]), ma_tran_khoang_cach)
            if chi_phi < chi_phi_tot_nhat:
                vi_tri_tot_nhat = ca_the_ca_voi[i].copy()
                chi_phi_tot_nhat = chi_phi

        lich_su.append(chi_phi_tot_nhat)
        if callback:
            danh_sach_mau = [khoa_thanh_lo_trinh(ca_voi) for ca_voi in ca_the_ca_voi[:6]]
            try:
                callback(vong_lap, khoa_thanh_lo_trinh(vi_tri_tot_nhat), chi_phi_tot_nhat, danh_sach_mau)
            except TypeError:
                callback(vong_lap, khoa_thanh_lo_trinh(vi_tri_tot_nhat), chi_phi_tot_nhat)

    lo_trinh_tot_nhat = khoa_thanh_lo_trinh(vi_tri_tot_nhat)
    thoi_gian_chay = time.perf_counter() - thoi_diem_bat_dau
    return WOAResult(lo_trinh_tot_nhat, float(chi_phi_tot_nhat), lich_su, thoi_gian_chay)
