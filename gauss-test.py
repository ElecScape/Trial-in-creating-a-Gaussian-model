# -*- coding: utf-8 -*-
# 使い方:
# 1) 同じフォルダに x,y の2列CSVを置く（ヘッダ名: x, y）
# 2) CSV_IN をそのファイル名にする
# 3) python このファイル名.py

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

# ====== 入出力 ======
CSV_IN  = "toy_gauss.csv"            # 入力: x,y の2列CSV（無ければ自動生成）
CSV_OUT = "toy_gauss_fit.csv"        # 出力: x, y, y_fit
PNG_OUT = "toy_gauss_fit.png"        # 出力: 図

# （お試し）CSVが無ければ超簡単なディップデータを自動生成
if not os.path.exists(CSV_IN):
    rng = np.random.default_rng(0)
    x = np.arange(-100, 101, 10)  # 21点
    C_true, A_true, mu_true, sigma_true = 0.48, -0.06, -20.0, 35.0
    y_true = C_true + A_true * np.exp(-0.5 * ((x - mu_true) / sigma_true) ** 2)
    y = y_true + rng.normal(0, 0.004, size=x.size)
    pd.DataFrame({"x": x, "y": y}).to_csv(CSV_IN, index=False)

# ====== 読み込み（NaN除去＆x昇順）======
df = pd.read_csv(CSV_IN)
x = df["x"].to_numpy()
y = df["y"].to_numpy()
m = np.isfinite(x) & np.isfinite(y)
x, y = x[m], y[m]
o = np.argsort(x)
x, y = x[o], y[o]

# ====== モデル（定数Cつきガウス：ディップ想定）======
def gauss(x, A, mu, sigma, C):
    return C + A * np.exp(-0.5 * ((x - mu) / sigma) ** 2)  # Aは負（凹み）になる想定

# ====== 初期値づくり（読みやすい手順）======
# C0: xの上下20% (tails) のyの中央値 → ピークの影響を避ける
q20, q80 = np.quantile(x, [0.2, 0.8])
tails = (x <= q20) | (x >= q80)
C0 = np.median(y[tails]) if tails.any() else np.median(y)

# mu0, A0: 最小点（ディップの底）から
i0  = int(np.argmin(y))
mu0 = x[i0]
A0  = y[i0] - C0
if A0 > 0:  # 念のため負にそろえる
    A0 = -abs(A0)

# sigma0: 半値レベル h = C0 + A0/2 の左右交点から FWHM→σ
h = C0 + A0 / 2.0
s = y - h

# 交差区間の検出（ループで分かりやすく）
idx = []
for j in range(len(s) - 1):
    if (s[j] == 0) or (s[j + 1] == 0) or (s[j] < 0 and s[j + 1] > 0) or (s[j] > 0 and s[j + 1] < 0):
        idx.append(j)

# 交点xを線形補間で計算（ループ）
cross = []
for j in idx:
    x0, x1, y0, y1 = x[j], x[j + 1], y[j], y[j + 1]
    if y1 == y0:
        cx = x0
    else:
        cx = x0 + (h - y0) * (x1 - x0) / (y1 - y0)
    cross.append(cx)
cross = np.array(cross)

# mu0より左と右の交点を1つずつ
xl = cross[cross <  mu0].max() if np.any(cross < mu0) else np.nan
xr = cross[cross >= mu0].min() if np.any(cross >= mu0) else np.nan

if np.isfinite(xl) and np.isfinite(xr):
    sigma0 = max((xr - xl) / 2.354820045, 1e-3)  # 2*sqrt(2*ln2)
    init_used = "FWHM"
else:
    # 半値が取れない時の簡単フォールバック（レンジの1/5）
    sigma0 = max((x.max() - x.min()) / 5.0, 1e-3)
    init_used = "range/5"

p0 = [A0, mu0, sigma0, C0]

# ====== 一発フィット（拘束付き最小二乗）======
# ディップ確定 → A<=0、σ>0 に拘束（Cは自由）
bounds = ([-np.inf, x.min() - 1e3, 1e-3, -np.inf],
          [0.0,     x.max() + 1e3, (x.max() - x.min()), np.inf])
popt, pcov = curve_fit(gauss, x, y, p0=p0, bounds=bounds, maxfev=20000)
A, mu, sigma, C = popt

# ====== 出力 ======
FWHM = 2.0 * np.sqrt(2.0 * np.log(2.0)) * abs(sigma)
Area = A * sigma * np.sqrt(2.0 * np.pi)

# y_fit CSV
y_fit = gauss(x, *popt)
pd.DataFrame({"x": x, "y": y, "y_fit": y_fit}).to_csv(CSV_OUT, index=False)

# 図（数式・半値ライン・中心・交点を可視化）
plt.figure(figsize=(9, 6))
plt.scatter(x, y, label="data")
xx = np.linspace(x.min(), x.max(), 400)
plt.plot(xx, gauss(xx, *popt), label="gaussian dip fit")
plt.axhline(h, linestyle="--", label="half level (h)")
plt.axvline(mu, linestyle="-.", label="mu (center)")
if np.isfinite(xl): plt.axvline(xl, linestyle=":")
if np.isfinite(xr): plt.axvline(xr, linestyle=":")
txt = (
    r"$y(x)=C + A\,\exp\!\left(-\frac{(x-\mu)^2}{2\sigma^2}\right)$" "\n"
    rf"$C={C:.4f},\ A={A:.4f},\ \mu={mu:.2f},\ \sigma={sigma:.2f}$" "\n"
    rf"$\mathrm{{FWHM}}=2\sqrt{{2\ln 2}}\,\sigma \approx 2.35482\,\sigma = {FWHM:.2f}$"
)
plt.text(0.02, 0.98, txt, transform=plt.gca().transAxes, va="top", ha="left")
plt.xlabel("x"); plt.ylabel("y"); plt.legend(); plt.tight_layout()
plt.savefig(PNG_OUT, dpi=220, bbox_inches="tight")
plt.show()

# コンソールにサマリ
print("[init] p0 =", p0, "(sigma by:", init_used, ")")
print("[fit ] A={:.6g}, mu={:.3f}, sigma={:.3f}, C={:.6g}".format(A, mu, sigma, C))
print("       FWHM={:.3f}, Area={:.6g}".format(FWHM, Area))
print("Saved:", CSV_OUT, "and", PNG_OUT)
