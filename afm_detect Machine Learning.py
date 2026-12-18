#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
AFM フォースカーブ 接触点・貫通点 自動検出プログラム (v3: 低品質カーブ対応・局所揺らぎ基準・接触距離上限)

使い方:
    python afm_detect.py                    -> ファイル選択ダイアログ(不可ならパス入力)
    python afm_detect.py a.txt b.txt        -> 指定ファイルを解析
    オプション: --no-show(画像ウィンドウを開かない) --no-plot(画像を作らない)
               --min-rise, --min-drop-snr, --substrate-margin など(-h 参照)
入力: タブ区切りテキスト
    ・'... - ForceCurve' 列があればそれを使用(FittingCurve 列があれば教師ラベルとして図に重ねる)
    ・それ以外は 最後の2列 を Z [nm], Force [N] とみなす(Shift-JIS ヘッダでも可)
出力: 画面表示(値+画像ウィンドウ), <入力名>_detect.png, <入力名>_detect.csv
"""
import sys, os, argparse
import numpy as np
from scipy.signal import savgol_filter

# ---------------- パラメータ(長さは nm 単位 → サンプリング間隔が違っても同じ物理スケール) ----------------
DEFAULT = dict(
    smooth_nm=60.0,         # Savitzky-Golay 平滑化窓 [nm]
    sg_order=2,
    trend_nm=600.0,         # 局所トレンド(ゆっくりした変化)を取る窓 [nm] → 残差=細かい揺らぎ
    rough_win_nm=1500.0,    # 局所揺らぎ(roughness)を評価する範囲 ±[nm]
    peak_half_nm=50.0,      # 局所最大判定の半窓 [nm]
    drop_nm=150.0,          # 貫通直後の力低下を調べる範囲 [nm]
    max_contact_dist_nm=1000.0,  # 接触点〜貫通点の最大距離 [nm](これを超える接触点は採用しない)
    min_contact_dist_nm=50.0,    # 接触点〜貫通点の最小距離 [nm]
    min_drop_nN=0.03,       # 貫通直後の最小力低下 [nN]
    min_drop_snr=5.0,       # 力低下 ≥ この値 × 測定ノイズ(非接触部の σ と量子化幅/2 の大きい方)
    min_drop_rough=5.5,     # 力低下 ≥ この値 × 局所揺らぎ(ノイズ由来の凹凸を除外する主条件)
    high_drop_rough=8.0,    # これ以上なら信頼度「高」
    min_rise_nN=0.25,       # 接触→貫通の最小力上昇 [nN]
    min_slope_after=0.5,    # 接触後の勾配の下限 [pN/nm]
    min_slope_gain=0.3,     # 接触前後の勾配増加の下限 [pN/nm](折れ曲がりが無いものは除外)
    pen_tol_frac=0.05,      # 貫通点: ピーク − この割合×上昇量 以上に初めて達する点
    substrate_margin_nm=250.0,   # カーブ末端(基板)からの除外幅 [nm]
    min_rel_drop=0.2,       # 力低下がカーブ内最大低下のこの割合未満なら除外
)

# ---------------------------------------------------------------- 入力
def _read_lines(path):
    raw = open(path, 'rb').read()
    for enc in ('utf-8', 'cp932', 'latin1'):
        try:
            return raw.decode(enc).splitlines()
        except UnicodeDecodeError:
            continue

def load_curve(path):
    lines = _read_lines(path)
    header = lines[0].split('\t')
    iz = iF = None
    for k, h in enumerate(header):
        if 'ForceCurve' in h and 'Z' in h: iz = k
        if 'ForceCurve' in h and 'Force' in h: iF = k
    start = 1
    if iz is None or iF is None:
        try:
            [float(x) for x in header if x.strip()]; start = 0
        except ValueError:
            pass
        ncol = len(header); iz, iF = ncol - 2, ncol - 1
    Z, F = [], []
    for l in lines[start:]:
        p = l.split('\t')
        if len(p) <= max(iz, iF): continue
        try:
            Z.append(float(p[iz])); F.append(float(p[iF]))
        except ValueError:
            continue
    return np.array(Z), np.array(F)

def load_labels(path):
    """FittingCurve 列 (空行区切り): 始点=接触点, 終点=貫通点。無ければ []"""
    lines = _read_lines(path)
    if 'FittingCurve' not in lines[0]: return []
    segs, cur = [], []
    for l in lines[1:]:
        p = l.split('\t')
        if not p[0].strip():
            if cur: segs.append(cur); cur = []
        else:
            cur.append(float(p[0]))
    if cur: segs.append(cur)
    return [(s[0], s[-1]) for s in segs]

# ---------------------------------------------------------------- 検出
def _odd(n): n = int(round(n)); return n if n % 2 else n + 1

def preprocess(Z, F, prm):
    f = F * 1e9 if np.nanmax(np.abs(F)) < 1e-3 else F.astype(float).copy()   # → nN
    dz = float(np.median(np.abs(np.diff(Z))))
    w = max(5, _odd(prm['smooth_nm'] / dz))
    fs = savgol_filter(f, w, prm['sg_order'])
    d = np.abs(np.diff(f)); d = d[d > 1e-9]
    q = float(d.min()) if len(d) else 0.0                 # 力の量子化幅(分解能)
    n = max(30, len(f) // 4)
    sig = float(np.std((f - fs)[:n]))                       # 非接触領域の平滑化残差
    noise = max(sig, q / 2)
    return f, fs, dz, sig, q, noise

def _hinge_contact(z, f, kmin, kmax):
    """折れ線(ベースライン直線 + 接触後に勾配が増える直線)を当てはめ、残差最小の折れ点を返す。
    z は減少順(アプローチ方向)。戻り値: (index, 接触前勾配, 接触後勾配) 勾配は pN/nm(押込み方向を正)"""
    n = len(z); best = (np.inf, kmin, 0.0, 0.0)
    for k in range(kmin, kmax + 1):
        zc = z[k]; d = np.clip(zc - z, 0, None)
        A = np.vstack([np.ones(n), zc - z, d]).T
        co, *_ = np.linalg.lstsq(A, f, rcond=None)
        r = f - A @ co; sse = r @ r
        if sse < best[0]:
            best = (sse, k, co[1] * 1e3, (co[1] + co[2]) * 1e3)
    return best[1], best[2], best[3]

def detect(Z, F, prm=None):
    prm = {**DEFAULT, **(prm or {})}
    Z = np.asarray(Z, float); F = np.asarray(F, float)
    flip = Z[0] < Z[-1]                       # アプローチ = Z 減少方向に統一
    if flip: Z, F = Z[::-1], F[::-1]
    f, fs, dz, sig, q, noise = preprocess(Z, F, prm)
    N = len(fs)
    h = max(2, int(prm['peak_half_nm'] / dz))
    W = max(4, int(prm['drop_nm'] / dz))
    Dmax = int(prm['max_contact_dist_nm'] / dz)
    Dmin = max(3, int(prm['min_contact_dist_nm'] / dz))
    min_drop = max(prm['min_drop_nN'], prm['min_drop_snr'] * noise)
    zmin_valid = Z.min() + prm['substrate_margin_nm']

    # (1) 候補: 局所最大 + 直後の急な力低下
    cand = []
    for p in range(h, N - W):
        if Z[p] < zmin_valid or fs[p] < fs[p - h:p + h + 1].max(): continue
        drop = fs[p] - fs[p:p + W + 1].min()
        if drop >= min_drop: cand.append((p, drop))
    if not cand:
        return [], dict(sigma_nN=sig, quant_nN=q, noise_nN=noise, min_drop_nN=min_drop, dz=dz,
                        fs=(fs[::-1] if flip else fs))
    # (2) 局所揺らぎ: 600 nm トレンドからの残差の MAD(大きな候補ピーク近傍は除外)
    trend = savgol_filter(f, max(7, _odd(prm['trend_nm'] / dz)), 1)
    res = fs - trend
    mx = max(d for _, d in cand)
    excl = np.zeros(N, bool)
    for p, d in cand:
        if d >= 0.3 * mx: excl |= (Z < Z[p] + 300) & (Z > Z[p] - 250)

    def rough_at(p):
        m = (np.abs(Z - Z[p]) < prm['rough_win_nm']) & ~excl
        if m.sum() < 10: m = np.abs(Z - Z[p]) < prm['rough_win_nm']
        r = res[m]
        return max(1.4826 * np.median(np.abs(r - np.median(r))), noise / 2, 1e-6)

    events, prev_end = [], 0
    for p, drop in cand:
        if p < prev_end or drop < prm['min_rel_drop'] * mx: continue
        rough = rough_at(p)
        if drop < prm['min_drop_rough'] * rough: continue           # ノイズ的な凹凸を除外
        lo = max(prev_end, p - Dmax - int(300 / dz))
        if p - lo < Dmin + 4: continue
        zz, ff = Z[lo:p + 1], fs[lo:p + 1]
        kmin = max(2, len(zz) - 1 - Dmax); kmax = len(zz) - 1 - Dmin
        if kmax <= kmin: continue
        k, s_before, s_after = _hinge_contact(zz, ff, kmin, kmax)
        c = lo + k
        rise = fs[p] - fs[c]
        if rise < prm['min_rise_nN']: continue
        if s_after < prm['min_slope_after'] or s_after - s_before < prm['min_slope_gain']: continue
        pk = c + int(np.nonzero(fs[c:p + 1] >= fs[p] - prm['pen_tol_frac'] * rise)[0][0])
        capped = (k == kmin and kmin > 2)
        conf = '高' if (drop >= prm['high_drop_rough'] * rough and not capped) else '中'
        events.append(dict(contact_idx=c, pen_idx=pk, contact_z=Z[c], pen_z=Z[pk],
                           contact_F=F[c], pen_F=F[pk], rise_nN=rise, drop_nN=drop,
                           rough_nN=rough, drop_rough=drop / rough, slope_before=s_before,
                           slope_after=s_after, dist_nm=Z[c] - Z[pk], confidence=conf))
        prev_end = p + int(np.argmin(fs[p:p + W + 1]))             # 力低下の底から次を探索
    if flip:
        for e in events:
            e['contact_idx'] = N - 1 - e['contact_idx']; e['pen_idx'] = N - 1 - e['pen_idx']
    info = dict(sigma_nN=sig, quant_nN=q, noise_nN=noise, min_drop_nN=min_drop, dz=dz,
                fs=(fs[::-1] if flip else fs))
    return events, info

# ---------------------------------------------------------------- 図
def plot(path, Z, F, events, info, labels=None, out=None, show=True):
    import matplotlib
    if not show: matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fs = info['fs'] * (1e-9 if np.nanmax(np.abs(F)) < 1e-3 else 1)
    fig, axs = plt.subplots(2, 1, figsize=(10, 8.5), gridspec_kw=dict(height_ratios=[1, 1.15]))
    name = os.path.basename(path).encode('ascii', 'ignore').decode() or 'force curve'
    for k, ax in enumerate(axs):
        ax.plot(Z, F, color='0.6', lw=0.7, label='raw')
        ax.plot(Z, fs, 'k-', lw=1.1, label='smoothed')
        for i, e in enumerate(events, 1):
            ls = '-' if e['confidence'] == '高' else '--'
            ax.axvline(e['contact_z'], color='tab:blue', lw=1.6, ls=ls,
                       label='contact (detected)' if i == 1 else None)
            ax.axvline(e['pen_z'], color='gold', lw=1.8, ls=ls,
                       label='penetration (detected)' if i == 1 else None)
            ax.plot(e['contact_z'], e['contact_F'], 'o', color='tab:blue', ms=7, mec='k')
            ax.plot(e['pen_z'], e['pen_F'], 'o', color='gold', ms=7, mec='k')
            if k == 1:
                ax.annotate(f'C{i}\n{e["contact_z"]:.0f} nm', (e['contact_z'], e['contact_F']),
                            xytext=(8, -28), textcoords='offset points', color='tab:blue', fontsize=9)
                ax.annotate(f'P{i}\n{e["pen_z"]:.0f} nm', (e['pen_z'], e['pen_F']),
                            xytext=(-20, 12), textcoords='offset points', color='darkgoldenrod', fontsize=9)
        for i, (c, p) in enumerate(labels or []):
            ax.axvline(c, color='tab:blue', ls=':', lw=2, label='contact (label)' if i == 0 else None)
            ax.axvline(p, color='orange', ls=':', lw=2, label='penetration (label)' if i == 0 else None)
        ax.set_xlabel('Z Position [nm]'); ax.set_ylabel('Force [N]'); ax.grid(alpha=0.3)
    axs[0].set_title(f'{name}  (full curve)'); axs[0].legend(fontsize=8, loc='upper right')
    if events:
        zs = [e['contact_z'] for e in events] + [e['pen_z'] for e in events]
        a, b = min(zs), max(zs); pad = max(300, 0.25 * (b - a))
        m = (Z >= a - pad) & (Z <= b + pad)
        axs[1].set_xlim(a - pad, b + pad)
        yr = F[m]; dy = 0.1 * (yr.max() - yr.min() + 1e-30)
        axs[1].set_ylim(yr.min() - dy, yr.max() + 2 * dy)
        txt = '\n'.join(f'#{i} [{"high" if e["confidence"]=="高" else "mid"}] contact {e["contact_z"]:.1f} nm,'
                        f' penetration {e["pen_z"]:.1f} nm, dist {e["dist_nm"]:.0f} nm, drop {e["drop_nN"]:.2f} nN ({e["drop_rough"]:.1f}x rough)'
                        for i, e in enumerate(events, 1))
        axs[1].set_title('zoom around detected events (solid: high confidence / dashed: mid)')
    else:
        txt = 'no contact / penetration detected'
        axs[1].set_title('zoom (no event)')
    axs[1].text(0.01, 0.98, txt, transform=axs[1].transAxes, va='top', fontsize=8.5, family='monospace',
                bbox=dict(fc='white', alpha=0.85, ec='0.7'))
    fig.tight_layout()
    if out: fig.savefig(out, dpi=110)
    if show:
        try:
            plt.show()
        except Exception:
            pass
    plt.close(fig)

# ---------------------------------------------------------------- 実行
def run(path, make_plot=True, show=True, prm=None):
    Z, F = load_curve(path)
    if len(Z) < 30:
        print(f'{path}: データを読み込めませんでした'); return []
    events, info = detect(Z, F, prm)
    print(f'\n=== {path} ===')
    print(f'  点数 {len(Z)}, Z間隔 {info["dz"]:.2f} nm, ノイズσ {info["sigma_nN"]*1e3:.1f} pN, '
          f'力の分解能 {info["quant_nN"]*1e3:.1f} pN, 低下閾値 {info["min_drop_nN"]*1e3:.0f} pN')
    if not events: print('  接触点・貫通点は検出されませんでした')
    for i, e in enumerate(events, 1):
        print(f'  イベント{i} [信頼度:{e["confidence"]}] 接触点 Z={e["contact_z"]:.2f} nm (F={e["contact_F"]:.3e} N)'
              f' | 貫通点 Z={e["pen_z"]:.2f} nm (F={e["pen_F"]:.3e} N)'
              f' | 距離 {e["dist_nm"]:.0f} nm, 上昇 {e["rise_nN"]:.3f} nN, 低下 {e["drop_nN"]:.3f} nN'
              f' (局所揺らぎの {e["drop_rough"]:.1f} 倍)')
    base = os.path.splitext(path)[0]
    with open(base + '_detect.csv', 'w', encoding='utf-8-sig') as fh:
        fh.write('event,confidence,contact_Z_nm,contact_F_N,penetration_Z_nm,penetration_F_N,distance_nm,rise_nN,drop_nN,drop_per_roughness\n')
        for i, e in enumerate(events, 1):
            fh.write(f'{i},{e["confidence"]},{e["contact_z"]},{e["contact_F"]},{e["pen_z"]},{e["pen_F"]},'
                     f'{e["dist_nm"]:.1f},{e["rise_nN"]:.4f},{e["drop_nN"]:.4f},{e["drop_rough"]:.2f}\n')
    if make_plot:
        plot(path, Z, F, events, info, load_labels(path), base + '_detect.png', show)
        print(f'  画像: {base}_detect.png   CSV: {base}_detect.csv')
    return events

def main():
    ap = argparse.ArgumentParser(description='AFM フォースカーブ 接触点・貫通点検出')
    ap.add_argument('files', nargs='*')
    ap.add_argument('--no-plot', action='store_true', help='画像を作成しない')
    ap.add_argument('--no-show', action='store_true', help='画像ウィンドウを表示しない(保存のみ)')
    ap.add_argument('--min-rise', type=float, help='最小力上昇 [nN]')
    ap.add_argument('--min-drop-snr', type=float, help='力低下の最小 SNR')
    ap.add_argument('--min-drop-rough', type=float, help='力低下 / 局所揺らぎ の下限')
    ap.add_argument('--max-dist', type=float, help='接触点〜貫通点の最大距離 [nm]')
    ap.add_argument('--min-slope', type=float, help='最小立ち上がり勾配 [pN/nm]')
    ap.add_argument('--substrate-margin', type=float, help='基板近傍の除外幅 [nm]')
    a = ap.parse_args()
    prm = {}
    for k, v in [('min_rise_nN', a.min_rise), ('min_drop_snr', a.min_drop_snr),
                 ('min_drop_rough', a.min_drop_rough), ('max_contact_dist_nm', a.max_dist),
                 ('min_slope_after', a.min_slope), ('substrate_margin_nm', a.substrate_margin)]:
        if v is not None: prm[k] = v
    files = a.files
    if not files:
        try:
            import tkinter as tk; from tkinter import filedialog
            root = tk.Tk(); root.withdraw()
            files = list(filedialog.askopenfilenames(title='フォースカーブのテキストファイルを選択',
                                                     filetypes=[('Text', '*.txt'), ('All', '*.*')]))
            root.destroy()
        except Exception:
            files = []
        if not files:
            files = [input('フォースカーブのファイルパスを入力してください: ').strip().strip('"')]
    for f in files:
        run(f, not a.no_plot, not a.no_show, prm)

if __name__ == '__main__':
    main()
