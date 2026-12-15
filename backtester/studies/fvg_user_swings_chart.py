"""Draw one day of NQ 15m candles with the swing points and the A / B swings as the code sees them (SVG).

Run: python -m backtester.studies.fvg_user_swings_chart 2026-12-03 -> results/first_presented_fvg/user_swings/
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from backtester.studies import first_presented_fvg as base
from backtester.studies.fvg_user_swings import OUT, legs_a, legs_b, pivots


def draw(day: str, sym: str = "NQ"):
    M = base.Market(sym)
    s, e, hi, lo, _, pos = M.tf[15]
    t0 = pd.Timestamp(day + " 07:00", tz="America/New_York")
    t1 = pd.Timestamp(day + " 17:00", tz="America/New_York")
    ks = [k for k in range(len(s)) if t0 <= M.ny[s[k]] < t1]
    k0, k1 = ks[0], ks[-1]
    O = M.O[s[k0:k1 + 1]]
    C = M.C[e[k0:k1 + 1]]
    Hh, Ll = hi[k0:k1 + 1], lo[k0:k1 + 1]
    top, bot = Hh.max(), Ll.min()
    W, Ht, pad, cw = 1100, 560, 60, (1100 - 120) / len(ks)

    def X(k):
        return pad + (k - k0 + 0.5) * cw

    def Y(p):
        return 30 + (top - p) / (top - bot) * (Ht - 80)

    off = M.off[s[k0]]
    g = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {Ht}" font-family="Segoe UI, Arial" font-size="11">',
         f'<rect width="{W}" height="{Ht}" fill="#f4f4f4"/>',
         f'<text x="{pad}" y="18" font-size="14" font-weight="bold">{sym} 15m, {day} (New York time): swings as the code sees them</text>']
    for p in np.linspace(bot, top, 6):
        g.append(f'<text x="{W - 55}" y="{Y(p) + 4:.1f}" fill="#666">{p - off:,.0f}</text>')
    for k in range(k0, k1 + 1):
        i = k - k0
        up = C[i] >= O[i]
        g.append(f'<line x1="{X(k):.1f}" x2="{X(k):.1f}" y1="{Y(Hh[i]):.1f}" y2="{Y(Ll[i]):.1f}" stroke="#222"/>')
        y0, y1 = sorted((Y(O[i]), Y(C[i])))
        g.append(f'<rect x="{X(k) - cw * .35:.1f}" y="{y0:.1f}" width="{cw * .7:.1f}" height="{max(y1 - y0, 1):.1f}" '
                 f'fill="{"#fff" if up else "#222"}" stroke="#222"/>')
        if M.ny[s[k]].minute == 0:
            h = M.ny[s[k]].hour
            g.append(f'<text x="{X(k):.1f}" y="{Ht - 30}" text-anchor="middle" fill="#666">'
                     f'{h % 12 or 12} {"AM" if h < 12 else "PM"}</text>')
    piv = pivots(M)
    for c, j, v, typ in piv:
        k = pos[j]
        if k0 <= k <= k1:
            y = Y(v) + (-8 if typ == 1 else 16)
            g.append(f'<text x="{X(k):.1f}" y="{y:.1f}" text-anchor="middle" fill="{"#1565c0" if typ == 1 else "#c62828"}">'
                     f'{"high" if typ == 1 else "low"}</text>')
    for legs, col, w, dash in ((legs_a(M, piv), "#1565c0", 2, "6 4"), (legs_b(M, piv), "#8e0000", 4, "")):
        for d, i0, p0, known, iend in legs:
            # end of the swing = its extreme before the next swing starts
            seg = (M.L if d == -1 else M.H)[i0:iend]
            if not seg.size:
                continue
            j = i0 + int(seg.argmin() if d == -1 else seg.argmax())
            ka, kb = pos[i0], pos[j]
            if kb < k0 or ka > k1:
                continue
            g.append(f'<line x1="{X(max(ka, k0)):.1f}" y1="{Y(p0) if ka >= k0 else Y(M.C[s[k0]]):.1f}" x2="{X(min(kb, k1)):.1f}" '
                     f'y2="{Y(seg.min() if d == -1 else seg.max()):.1f}" stroke="{col}" stroke-width="{w}" '
                     f'stroke-dasharray="{dash}" opacity="0.75"/>')
    g += [f'<line x1="{pad}" x2="{pad + 30}" y1="{Ht - 12}" y2="{Ht - 12}" stroke="#8e0000" stroke-width="4"/>',
          f'<text x="{pad + 36}" y="{Ht - 8}">B: structure swing</text>',
          f'<line x1="{pad + 180}" x2="{pad + 210}" y1="{Ht - 12}" y2="{Ht - 12}" stroke="#1565c0" stroke-width="2" stroke-dasharray="6 4"/>',
          f'<text x="{pad + 216}" y="{Ht - 8}">A / C: swing point to swing point</text>', "</svg>"]
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / f"swings_{sym}_{day}.svg"
    f.write_text("\n".join(g), encoding="utf8")
    return f


if __name__ == "__main__":
    print(draw(sys.argv[1] if len(sys.argv) > 1 else "2026-12-03"))
