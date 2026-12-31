import csv
import time
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from config import RANDOM_STATE, C_FW, GAMMA_FW, WG_DS, SJ_DS
from data_utils import DF, x_train, x_test, y_test, y_train


def ceshi_pingfen(C, gamma):  # 测试集评分
    guanxian = Pipeline(
        [
            ("scaler", StandardScaler()),  # 把每个特征变成均值 0、标准差 1
            ("svm", SVC(C=float(C), gamma=float(gamma), kernel="rbf")),
        ]
    )
    guanxian.fit(x_train, y_train)
    return float(guanxian.score(x_test, y_test))


def bc_quxian(lujing, jilu):  # 保存收敛曲线 csv
    with open(lujing, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["eval_index", "cv_score", "best_so_far", "elapsed_time"])
        writer.writerows(jilu)


def wangge_sousuo():  # 网格搜索
    C_wangge = np.logspace(
        np.log10(C_FW[0]), np.log10(C_FW[1]), WG_DS
    )  # C_FW = (0.1, 100.0)，取对数后范围是 [-1, 2]
    gamma_wangge = np.logspace(np.log10(GAMMA_FW[0]), np.log10(GAMMA_FW[1]), WG_DS)

    jilu = []  # 存每次评估的 [评估序号, 当次分数, 历史最优, 累计耗时]
    kaishi = time.perf_counter()  # 记录耗时
    zuijia_fenshu = -1.0
    zuijia_C = None
    zuijia_gamma = None
    cishu = 0
    for C in C_wangge:
        for gamma in gamma_wangge:
            cishu += 1
            fenshu = DF([C, gamma])

            if fenshu > zuijia_fenshu:
                zuijia_fenshu = fenshu
                zuijia_C = C
                zuijia_gamma = gamma
            haoshi = time.perf_counter() - kaishi
            jilu.append([cishu, fenshu, zuijia_fenshu, haoshi])
    zong_haoshi = time.perf_counter() - kaishi
    bc_quxian("results/curve_grid.csv", jilu)
    ceshi_jingdu = ceshi_pingfen(zuijia_C, zuijia_gamma)
    return {
        "method": "grid",
        "best_C": zuijia_C,
        "best_gamma": zuijia_gamma,
        "cv_score": zuijia_fenshu,
        "test_acc": ceshi_jingdu,
        "n_evals": cishu,
        "elapsed_sec": zong_haoshi,
    }


def suiji_sousuo():  # 随机搜索
    suiji = np.random.default_rng(RANDOM_STATE)
    logC_xia, logC_shang = np.log10(C_FW[0]), np.log10(C_FW[1])
    logg_xia, logg_shang = np.log10(GAMMA_FW[0]), np.log10(GAMMA_FW[1])
    jilu = []  # 存每次评估的 [评估序号, 当次分数, 历史最优, 累计耗时]
    kaishi = time.perf_counter()  # 记录耗时
    zuijia_fenshu = -1.0
    zuijia_C = None
    zuijia_gamma = None
    cishu = 0
    for _ in range(SJ_DS):
        cishu += 1
        C = 10 ** suiji.uniform(logC_xia, logC_shang)
        gamma = 10 ** suiji.uniform(logg_xia, logg_shang)
        fenshu = DF([C, gamma])
        if fenshu > zuijia_fenshu:
            zuijia_fenshu = fenshu
            zuijia_C = C
            zuijia_gamma = gamma
        haoshi = time.perf_counter() - kaishi
        jilu.append([cishu, fenshu, zuijia_fenshu, haoshi])

    zong_haoshi = time.perf_counter() - kaishi
    bc_quxian("results/curve_random.csv", jilu)
    ceshi_jingdu = ceshi_pingfen(zuijia_C, zuijia_gamma)
    return {
        "method": "random",
        "best_C": zuijia_C,
        "best_gamma": zuijia_gamma,
        "cv_score": zuijia_fenshu,
        "test_acc": ceshi_jingdu,
        "n_evals": cishu,
        "elapsed_sec": zong_haoshi,
    }


if __name__ == "__main__":
    jieguo = [wangge_sousuo(), suiji_sousuo()]
    with open("results/summary_baseline.csv", "w", newline="", encoding="utf-8") as f:
        lie = [
            "method",
            "best_C",
            "best_gamma",
            "cv_score",
            "test_acc",
            "n_evals",
            "elapsed_sec",
        ]
        writer = csv.DictWriter(f, fieldnames=lie)
        writer.writeheader()
        writer.writerows(jieguo)
    print("\n================ 基线搜索汇总 ================")
    print(
        f"{'方法':<8}{'最优C':>10}{'最优gamma':>12}{'CV精度':>10}{'测试精度':>10}{'评估次数':>10}{'耗时(s)':>10}"
    )
    print("-" * 72)
    for r in jieguo:
        print(
            f"{r['method']:<8}"
            f"{float(r['best_C']):>10.4f}"
            f"{float(r['best_gamma']):>12.4f}"
            f"{float(r['cv_score']):>10.4f}"
            f"{float(r['test_acc']):>10.4f}"
            f"{int(r['n_evals']):>10d}"
            f"{float(r['elapsed_sec']):>10.2f}"
        )
    print("=============================================")
