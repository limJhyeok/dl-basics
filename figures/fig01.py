"""01_intro_to_deep_learning 노트북 그림. 실행: python3 figures/fig01.py && figures/render.sh figures/svg/<name>.svg"""
import math
import os

from svg import (ACCENT, GRID, HIDDEN, INK, INPUT, LINE, MUTED, NEUTRAL, OUTPUT, WEIGHT, Fig)

OUT = os.path.join(os.path.dirname(__file__), "svg")
os.makedirs(OUT, exist_ok=True)

HEAD_FILL = "#f1f3f5"
MISS_FILL = "#fff0f0"


def table(f, x, y, colw, rowh, header, rows, row_fill=None, cell_fill=None, cell_color=None, size=14):
    """row_fill: {row: fill}, cell_fill/cell_color: {(row, col): 값}. row -1 = header"""
    row_fill = row_fill or {}
    cell_fill = cell_fill or {}
    cell_color = cell_color or {}
    W = sum(colw)
    H = rowh * (len(rows) + 1)
    f.rect(x, y, W, H, stroke="#ced4da", fill="#ffffff", r=6, sw=1.3)
    f.rect(x + 1, y + 1, W - 2, rowh - 1, stroke="none", fill=HEAD_FILL, r=5, sw=0)
    for r, fill in row_fill.items():
        f.rect(x + 2, y + rowh * (r + 1) + 2, W - 4, rowh - 4, stroke="none", fill=fill, r=4, sw=0)
    for (r, c), fill in cell_fill.items():
        cx = x + sum(colw[:c])
        f.rect(cx + 3, y + rowh * (r + 1) + 3, colw[c] - 6, rowh - 6, stroke="none", fill=fill, r=4, sw=0)
    for i in range(1, len(rows) + 1):
        f.line(x, y + rowh * i, x + W, y + rowh * i, color="#e9ecef", sw=1)
    cx = x
    for c, h in enumerate(header):
        f.text(cx + colw[c] / 2, y + rowh / 2, h, size=size - 1, color=INK, weight=700)
        for r, row in enumerate(rows):
            f.text(cx + colw[c] / 2, y + rowh * (r + 1.5), str(row[c]), size=size,
                   color=cell_color.get((r, c), INK))
        cx += colw[c]
    return W, H


# 1. 과거 기록 표 ------------------------------------------------------------
def weather_records():
    f = Fig(620, 290)
    f.text(310, 24, "김OO씨의 20년 기록: 오늘의 날씨와 다음 날 강수량", size=16, weight=700)
    rows = [("25", "높음", "0"), ("37", "보통", "0"), ("25", "높음", "50"), ("-13", "보통", "10"),
            ("⋮", "⋮", "⋮")]
    table(f, 70, 52, [160, 160, 160], 38, ["기온(°C)", "습도", "다음 날 강수량(mm)"], rows,
          cell_color={(r, 2): OUTPUT[2] for r in range(4)})
    f.save(f"{OUT}/weather_records.svg")


# 2. 같은 날 찾기 흐름 --------------------------------------------------------
def exact_match_lookup():
    f = Fig(860, 170)
    f.text(430, 24, "가장 단순한 데이터 주도 접근: 과거에서 오늘과 똑같은 날 찾기", size=16, weight=700)
    y = 95
    f.box(120, y, 190, 56, "오늘의 기온, 습도", INPUT, size=15)
    f.arrow(218, y, 300, y)
    f.box(430, y, 250, 56, "과거 기록에서 똑같은 날 찾기", NEUTRAL, size=15)
    f.arrow(558, y, 640, y)
    f.box(745, y, 200, 56, "그날의 다음 날 강수량", OUTPUT, size=15)
    f.text(745, y + 44, "= 내일 강수량 예측", size=13, color=MUTED)
    f.save(f"{OUT}/exact_match_lookup.svg")


# 3. 변수가 적을 때 ------------------------------------------------------------
def too_few_features():
    f = Fig(900, 350)
    f.text(450, 24, "변수가 적으면: 오늘과 같은 날이 여러 개이고, 강수량이 제각각", size=16, weight=700)
    f.text(140, 68, "오늘", size=14, color=INPUT[2], weight=700)
    table(f, 40, 84, [100, 100], 38, ["기온(°C)", "습도"], [("25", "높음")],
          row_fill={0: INPUT[1]})
    f.arrow(250, 122, 330, 122, color=INPUT[0])
    f.text(580, 68, "과거 기록", size=14, color=INK, weight=700)
    rows = [("25", "높음", "0"), ("37", "보통", "0"), ("25", "높음", "50"), ("-13", "보통", "10"),
            ("⋮", "⋮", "⋮")]
    table(f, 340, 84, [130, 130, 180], 38, ["기온(°C)", "습도", "다음 날 강수량(mm)"], rows,
          row_fill={0: INPUT[1], 2: INPUT[1]},
          cell_color={(1, 0): MUTED, (1, 1): MUTED, (1, 2): MUTED, (3, 0): MUTED, (3, 1): MUTED, (3, 2): MUTED,
                      (0, 2): ACCENT, (2, 2): ACCENT})
    f.path("M 805,141 C 850,141 850,217 805,217", color=ACCENT, sw=1.5, arrow=False)
    f.text(855, 179, "0? 50?", size=14, color=ACCENT, anchor="start", weight=700)
    f.text(450, 334, "두 변수가 같은 날이 많을수록, 그중 어느 날의 강수량을 골라야 할지 알 수 없습니다",
           size=13, color=MUTED)
    f.save(f"{OUT}/too_few_features.svg")


# 4. 변수를 늘린 벡터 ----------------------------------------------------------
def more_features():
    f = Fig(860, 150)
    f.text(430, 24, "변수를 늘려 하루를 더 자세히 기록하기", size=16, weight=700)
    names = ["기온", "습도", "일조 시간", "오늘 비 여부", "⋯"]
    w = [100, 100, 120, 130, 60]
    x, y = 40, 70
    for n, ww in zip(names, w):
        f.rect(x, y, ww, 44, stroke=INPUT[0], fill=INPUT[1], r=0, sw=1.4)
        f.text(x + ww / 2, y + 22, n, size=15, color=INPUT[2])
        x += ww
    f.arrow(x + 20, y + 22, x + 110, y + 22)
    f.box(x + 190, y + 22, 140, 44, "강수량(mm)", OUTPUT, size=15)
    f.save(f"{OUT}/more_features.svg")


# 5. 똑같은 날이 없음 ----------------------------------------------------------
def no_exact_match():
    f = Fig(900, 360)
    f.text(450, 24, "변수가 많으면: 모든 변수가 오늘과 똑같은 날은 하나도 없다", size=16, weight=700)
    header = ["기온(°C)", "습도", "일조 시간", "오늘 비", "⋯"]
    colw = [110, 100, 110, 100, 60]
    f.text(60, 77, "오늘", size=14, color=INPUT[2], weight=700, anchor="start")
    table(f, 150, 58, colw, 38, header, [("25", "높음", "7.5h", "예", "⋯")], row_fill={0: INPUT[1]})
    rows = [("25", "높음", "8h", "아니오", "⋯"), ("27", "낮음", "7.5h", "예", "⋯"),
            ("38", "높음", "8.5h", "아니오", "⋯"), ("13", "높음", "9h", "아니오", "⋯")]
    today = ("25", "높음", "7.5h", "예")
    miss = {(r, c): MISS_FILL for r, row in enumerate(rows) for c in range(4) if row[c] != today[c]}
    col = {k: ACCENT for k in miss}
    f.text(60, 200, "과거 기록", size=14, weight=700, anchor="start")
    table(f, 150, 150, colw, 34, header, rows, cell_fill=miss, cell_color=col)
    f.text(450, 342, "빨간 칸: 오늘과 다른 값. 변수가 늘수록 모든 칸이 일치할 확률은 급격히 줄어듭니다",
           size=13, color=MUTED)
    f.save(f"{OUT}/no_exact_match.svg")


# 6. nearest neighbor -----------------------------------------------------------
def nearest_neighbor_distance():
    f = Fig(900, 380)
    f.text(450, 24, "Nearest Neighbor: 변수별 차이의 합이 가장 작은 날을 찾는다", size=16, weight=700)
    header = ["기온", "습도", "일조 시간", "오늘 비", "차이의 합", "다음 날 강수량"]
    colw = [90, 90, 100, 90, 210, 140]
    x0 = 70
    f.text(x0 - 12, 79, "오늘", size=14, color=INPUT[2], weight=700, anchor="end")
    table(f, x0, 60, colw[:4], 38, header[:4], [("25", "2 (높음)", "7.5", "1 (예)")], row_fill={0: INPUT[1]})
    today = [25, 2, 7.5, 1]
    past = [(25, 2, 8, 0, 0), (27, 0, 7.5, 1, 10), (38, 2, 8.5, 0, 0), (13, 2, 9, 0, 50)]
    rows = []
    for p in past:
        diffs = [abs(a - b) for a, b in zip(today, p[:4])]
        expr = " + ".join(f"{d:g}" for d in diffs) + f" = {sum(diffs):g}"
        rows.append((f"{p[0]}", f"{p[1]}", f"{p[2]:g}", f"{p[3]}", expr, f"{p[4]}"))
    f.text(x0 - 12, 170, "과거", size=14, weight=700, anchor="end")
    table(f, x0, 150, colw, 38, header, rows, row_fill={0: OUTPUT[1]},
          cell_color={(0, 4): OUTPUT[2], (0, 5): OUTPUT[2]})
    f.text(x0 + sum(colw) + 10, 207, "← 가장 가까움", size=13, color=OUTPUT[2], anchor="start", weight=700)
    f.text(450, 352, "습도(낮음 0 · 보통 1 · 높음 2), 오늘 비(예 1 · 아니오 0)처럼 범주를 숫자로 바꿔 계산",
           size=13, color=MUTED)
    f.text(450, 372, "→ 내일 강수량 예측 = 0mm", size=13, color=OUTPUT[2])
    f.save(f"{OUT}/nearest_neighbor_distance.svg")


# 7. 벡터 × 가중치 = 실수 --------------------------------------------------------
def vector_times_weights():
    f = Fig(900, 330)
    f.text(450, 24, "(1, d) 벡터 × (d, 1) 가중치 벡터 = (1, 1): 숫자 하나", size=16, weight=700)
    names = ["25", "2", "7.5", "1", "⋯"]
    sub = ["기온", "습도", "일조 시간", "오늘 비", ""]
    x, y = 40, 140
    for n, s in zip(names, sub):
        f.rect(x, y, 80, 44, stroke=INPUT[0], fill=INPUT[1], r=0, sw=1.4)
        f.text(x + 40, y + 22, n, size=16, color=INPUT[2])
        f.text(x + 40, y + 62, s, size=12, color=MUTED)
        x += 80
    f.text(240, y - 22, "오늘의 정보 $x$:  (1, d)", size=14, color=INPUT[2])
    f.text(x + 30, y + 22, "×", size=22, color=MUTED)
    wx, wy = x + 60, 62
    for i, n in enumerate(["w_1", "w_2", "w_3", "w_4", "⋮"]):
        f.rect(wx, wy + 40 * i, 60, 40, stroke=WEIGHT[0], fill=WEIGHT[1], r=0, sw=1.4)
        f.text(wx + 30, wy + 40 * i + 20, f"${n}$" if n != "⋮" else n, size=16, color=WEIGHT[2])
    f.text(wx + 30, wy + 220, "가중치 $W$: (d, 1)", size=14, color=WEIGHT[2])
    f.text(wx + 100, y + 22, "=", size=22, color=MUTED)
    f.box(wx + 190, y + 22, 110, 54, "강수량", OUTPUT, size=16)
    f.text(wx + 190, y + 66, "(1, 1)", size=13, color=MUTED)
    f.save(f"{OUT}/vector_times_weights.svg")


# 8. 미분으로 최솟값 후보 찾기 ----------------------------------------------------
def critical_points():
    f = Fig(760, 380)
    f.text(380, 24, "최솟값·최댓값의 후보: $f'(x) = 0$인 점과 구간의 양 끝", size=16, weight=700)
    fn = lambda x: x ** 4 / 4 + x ** 3 / 3 - x ** 2
    x0, x1 = -3, 2
    ox, oy, sx, sy = 400, 220, 120, 38   # 원점 화면 좌표, 단위당 픽셀
    P = lambda x, y: (ox + x * sx, oy - y * sy)
    f.line(P(-3.3, 0)[0], oy, P(2.4, 0)[0], oy, color=LINE, sw=1.2)
    f.line(ox, P(0, -3.0)[1], ox, P(0, 3.6)[1], color=LINE, sw=1.2)
    f.text(P(2.4, 0)[0] + 10, oy, "$x$", size=14, anchor="start")
    f.text(ox + 10, P(0, 3.6)[1], "$y$", size=14, anchor="start")
    pts = [P(x0 + (x1 - x0) * k / 200, fn(x0 + (x1 - x0) * k / 200)) for k in range(201)]
    f.path("M" + " L".join(f"{a:.1f},{b:.1f}" for a, b in pts), color=INK, sw=2.2, arrow=False)
    for x, lab, col in ((-2, "최솟값", OUTPUT[0]), (0, "극댓값", MUTED), (1, "극솟값", MUTED)):
        px, py = P(x, fn(x))
        f.line(px - 34, py, px + 34, py, color=HIDDEN[0], sw=1.8)
        f.raw(f'<circle cx="{px}" cy="{py}" r="5" fill="{HIDDEN[0]}"/>')
        f.text(px, py + (22 if x != 0 else -20), lab, size=13, color=col, weight=700 if col != MUTED else 400)
    for x in (x0, x1):
        px, py = P(x, fn(x))
        f.raw(f'<circle cx="{px}" cy="{py}" r="5" fill="#ffffff" stroke="{INPUT[0]}" stroke-width="2"/>')
        f.text(px, py - 18, "구간 끝", size=13, color=INPUT[2])
    f.text(380, 362, "파란 점: 접선의 기울기가 0인 점 ($f'(x)=0$),  주황 원: 구간 [−3, 2]의 양 끝", size=13,
           color=MUTED)
    f.text(130, 70, "$f(x) = x^4/4 + x^3/3 - x^2$", size=14, color=MUTED, anchor="start")
    f.save(f"{OUT}/critical_points.svg")


# 9. 행렬 shape ---------------------------------------------------------------
def normal_eq_shapes():
    f = Fig(860, 270)
    f.text(430, 24, "모든 데이터를 한 번에: $e = Xw - y$  ($N$: 데이터 수, $M$: 변수 수)", size=16, weight=700)
    y0 = 60
    def M(x, w, h, label, role, top, left):
        f.rect(x, y0 + (170 - h) / 2, w, h, stroke=role[0], fill=role[1], r=4)
        f.text(x + w / 2, y0 + 85, label, size=18, color=role[2])
        f.text(x + w / 2, y0 + (170 - h) / 2 - 12, top, size=12, color=MUTED)
        f.text(x - 8, y0 + 85, left, size=12, color=MUTED, anchor="end")
    M(80, 170, 160, "$X$", INPUT, "$M$", "$N$")
    f.text(275, y0 + 85, "×", size=22, color=MUTED)
    M(320, 40, 170, "$w$", WEIGHT, "1", "$M$")
    f.text(390, y0 + 85, "−", size=22, color=MUTED)
    M(440, 40, 160, "$y$", OUTPUT, "1", "$N$")
    f.text(510, y0 + 85, "=", size=22, color=MUTED)
    M(560, 40, 160, "$e$", NEUTRAL, "1", "$N$")
    f.text(620, y0 + 60, "$e_i$ = $i$번째 데이터의 오차", size=13, color=MUTED, anchor="start")
    f.text(620, y0 + 100, "$L = \u2009e^T e / N$", size=15, color=INK, anchor="start")
    f.text(620, y0 + 126, "(오차 제곱의 평균, MSE)", size=13, color=MUTED, anchor="start")
    f.save(f"{OUT}/normal_eq_shapes.svg")


# 10. 가중치 하나씩 흔들어 보기 --------------------------------------------------
def colvec(f, x, y, items, hl=None, w=78, rh=34):
    h = rh * len(items)
    f.path(f"M{x + 8},{y} H{x} V{y + h} H{x + 8}", color=INK, sw=1.6, arrow=False)
    f.path(f"M{x + w - 8},{y} H{x + w} V{y + h} H{x + w - 8}", color=INK, sw=1.6, arrow=False)
    for i, it in enumerate(items):
        if i == hl:
            f.rect(x + 5, y + rh * i + 3, w - 10, rh - 6, stroke="none", fill=INPUT[1], r=4, sw=0)
        f.text(x + w / 2, y + rh * i + rh / 2, it, size=15, color=INPUT[2] if i == hl else INK)


def perturb_weights():
    f = Fig(900, 330)
    f.text(450, 24, "가중치를 하나씩 조금($h$) 바꿔 보며 loss가 어떻게 변하는지 확인하기", size=16, weight=700)
    base = ["$w_1$", "$w_2$", "$w_3$", "⋮", "$w_M$"]
    y = 90
    f.text(90, y - 22, "현재 $w$", size=14, weight=700)
    colvec(f, 50, y, base)
    for k, (x, hl) in enumerate(((270, 0), (500, 1))):
        items = list(base)
        items[hl] = f"$w_{hl + 1}$ + $h$"
        f.text(x + 45, y - 22, f"$w_{hl + 1}$만 + $h$", size=14, weight=700)
        colvec(f, x, y, items, hl=hl, w=92)
        f.text(x + 112, y + 70, "loss ↑ ?", size=14, color=ACCENT, anchor="start")
        f.text(x + 112, y + 96, "loss ↓ ?", size=14, color=OUTPUT[2], anchor="start")
    f.text(760, y + 85, "⋯", size=24, color=MUTED)
    f.text(820, y + 85, "$M$번", size=14, color=MUTED)
    f.text(450, 300, "$h$ = 0.00001처럼 아주 작게 바꾸고, 가중치 $M$개마다 loss를 다시 계산해야 합니다",
           size=13, color=MUTED)
    f.save(f"{OUT}/perturb_weights.svg")


# 11. 접선의 기울기 -------------------------------------------------------------
def tangent_slope():
    f = Fig(760, 360)
    f.text(380, 24, "$x = 2$에서 $y = x^2$의 접선 기울기는 4", size=16, weight=700)
    ox, oy, sx, sy = 200, 300, 70, 32
    P = lambda x, y: (ox + x * sx, oy - y * sy)
    f.line(P(-2.5, 0)[0], oy, P(3.1, 0)[0], oy, color=LINE, sw=1.2)
    f.line(ox, oy + 10, ox, P(0, 8.2)[1], color=LINE, sw=1.2)
    pts = [P(-2.6 + 5.4 * k / 200, (-2.6 + 5.4 * k / 200) ** 2) for k in range(201)
           if (-2.6 + 5.4 * k / 200) ** 2 <= 8]
    f.path("M" + " L".join(f"{a:.1f},{b:.1f}" for a, b in pts), color=INK, sw=2.2, arrow=False)
    a, b = P(1.0, 0), P(3.0, 8)
    f.line(*a, *b, color=ACCENT, sw=2)
    px, py = P(2, 4)
    f.line(px, oy, px, py, color=MUTED, dash="4 3", sw=1.2)
    f.raw(f'<circle cx="{px}" cy="{py}" r="5" fill="{ACCENT}"/>')
    f.text(px, oy + 16, "2", size=13)
    # 기울기 삼각형
    q = P(2.5, 4)
    r = P(2.5, 6)
    f.line(px, py, q[0], q[1], color=HIDDEN[0], sw=1.5)
    f.line(q[0], q[1], r[0], r[1], color=HIDDEN[0], sw=1.5)
    f.text((px + q[0]) / 2, py + 14, "0.5", size=12, color=HIDDEN[2])
    f.text(q[0] + 8, (q[1] + r[1]) / 2, "2", size=12, color=HIDDEN[2], anchor="start")
    f.text(P(-2, 7)[0], P(-2, 7)[1], "$y = x^2$", size=15)
    f.text(P(3, 8)[0] + 10, P(3, 8)[1] + 10, "접선 $y = 4x - 4$", size=14, color=ACCENT, anchor="start")
    f.text(560, 170, "((2 + $h$)² − 2²) / $h$ = 4 + $h$", size=15, anchor="middle")
    f.text(560, 200, "$h$ → 0 이면  4", size=15, anchor="middle")
    f.text(560, 240, "$x$가 아주 조금 늘면, $y$는 그 4배만큼 늘어난다", size=13, color=MUTED)
    f.save(f"{OUT}/tangent_slope.svg")


# 12. 단위벡터 분해 -------------------------------------------------------------
def unit_vector_decomposition():
    f = Fig(760, 320)
    f.text(380, 24, "벡터는 각 축의 단위벡터에 성분을 곱해 더한 것", size=16, weight=700)
    ox, oy, s = 110, 270, 60
    P = lambda x, y: (ox + x * s, oy - y * s)
    f.line(ox - 20, oy, P(3.4, 0)[0], oy, color=LINE, sw=1.2)
    f.line(ox, oy + 20, ox, P(0, 3.6)[1], color=LINE, sw=1.2)
    for i in range(1, 4):
        f.text(P(i, 0)[0], oy + 16, str(i), size=12, color=MUTED)
        f.text(ox - 14, P(0, i)[1], str(i), size=12, color=MUTED)
    f.line(*P(2, 0), *P(2, 3), color=GRID, dash="4 3")
    f.line(*P(0, 3), *P(2, 3), color=GRID, dash="4 3")
    f.arrow(*P(0, 0), *P(2, 0), color=INPUT[0], sw=3)
    f.arrow(*P(0, 0), *P(0, 3), color=HIDDEN[0], sw=3)
    f.arrow(*P(0, 0), *P(2, 3), color=OUTPUT[0], sw=3)
    f.text(P(1, 0)[0], oy - 14, "2·[1, 0]", size=13, color=INPUT[2])
    f.text(ox - 30, P(0, 1.5)[1], "3·[0, 1]", size=13, color=HIDDEN[2], anchor="end")
    f.text(P(2, 3)[0] + 12, P(2, 3)[1], "[2, 3]", size=14, color=OUTPUT[2], anchor="start", weight=700)
    tx = 560
    f.text(tx, 130, "[2, 3] = 2·[1, 0] + 3·[0, 1]", size=17)
    f.text(tx, 170, "[1, 0], [0, 1]: 각 축의 단위벡터", size=13, color=MUTED)
    f.text(tx, 210, "gradient도 같은 방식으로 읽습니다:", size=13, color=MUTED)
    f.text(tx, 236, "각 축 방향의 변화율을 성분으로 가진 벡터", size=13, color=MUTED)
    f.save(f"{OUT}/unit_vector_decomposition.svg")


# 13~14. 3D 곡면 -------------------------------------------------------------------
def surf(x, y):
    return 0.6 + 0.12 * x + 0.5 * y - 0.05 * (y - 2.5) ** 2 + 0.12 * math.sin(1.4 * x)


def proj(x, y, z):
    # x축은 왼쪽 아래(보는 사람 쪽), y축은 오른쪽, z축은 위
    return 330 + 75 * y - 60 * x, 300 - 55 * z + 45 * x


def draw_surface(f):
    o = proj(0, 0, 0)
    f.arrow(*o, *proj(4.2, 0, 0), color=LINE, sw=1.3)
    f.arrow(*o, *proj(0, 5.0, 0), color=LINE, sw=1.3)
    f.arrow(*o, *proj(0, 0, 3.2), color=LINE, sw=1.3)
    f.text(*(a + b for a, b in zip(proj(4.35, 0, 0), (-6, 6))), "$x$", size=15)
    f.text(*(a + b for a, b in zip(proj(0, 5.15, 0), (8, 0))), "$y$", size=15)
    f.text(*(a + b for a, b in zip(proj(0, 0, 3.35), (0, -4))), "$z$", size=15)
    n = 16
    xs = [0.5 + 3.0 * i / n for i in range(n + 1)]
    ys = [0.5 + 3.8 * j / n for j in range(n + 1)]
    edge = ([(xs[0], y) for y in ys] + [(x, ys[-1]) for x in xs] + [(xs[-1], y) for y in reversed(ys)]
            + [(x, ys[0]) for x in reversed(xs)])
    pts = [proj(x, y, surf(x, y)) for x, y in edge]
    f.raw('<path d="M' + " L".join(f"{a:.1f},{b:.1f}" for a, b in pts)
          + f' Z" fill="{HIDDEN[1]}" fill-opacity="0.85" stroke="{HIDDEN[0]}" stroke-width="1.6"/>')
    for x in xs[::4]:
        line = [proj(x, y, surf(x, y)) for y in ys]
        f.path("M" + " L".join(f"{a:.1f},{b:.1f}" for a, b in line), color="#a5d8ff", sw=1, arrow=False)
    for y in ys[::4]:
        line = [proj(x, y, surf(x, y)) for x in xs]
        f.path("M" + " L".join(f"{a:.1f},{b:.1f}" for a, b in line), color="#a5d8ff", sw=1, arrow=False)
    lab = proj(0.5, 4.3, surf(0.5, 4.3))
    f.text(lab[0] + 14, lab[1] - 18, "$z = f(x, y)$", size=15, anchor="start", color=HIDDEN[2])


def surface_point_p():
    f = Fig(760, 520)
    f.text(380, 24, "점 $p$ 근처에서 함숫값 $z$를 가장 많이 늘리는 방향은?", size=16, weight=700)
    draw_surface(f)
    px, py = 2.2, 2.0
    sp = proj(px, py, surf(px, py))
    f.raw(f'<circle cx="{sp[0]:.1f}" cy="{sp[1]:.1f}" r="5.5" fill="{ACCENT}"/>')
    f.text(sp[0] - 10, sp[1] - 14, "$p$", size=16, color=ACCENT, anchor="end")
    f.save(f"{OUT}/surface_point_p.svg")


def surface_directions():
    f = Fig(760, 520)
    f.text(380, 24, "$p'$에서 같은 거리만 움직일 때, $Q'$ 방향이 $R'$ 방향보다 함숫값을 더 올린다", size=15,
           weight=700)
    draw_surface(f)
    px, py, r = 2.2, 2.0, 1.1
    # 바닥 원
    circ = [proj(px + r * math.cos(t * math.pi / 30), py + r * math.sin(t * math.pi / 30), 0) for t in range(61)]
    f.path("M" + " L".join(f"{a:.1f},{b:.1f}" for a, b in circ), color=MUTED, sw=1.2, dash="4 3", arrow=False)
    eps = 1e-4
    gx = (surf(px + eps, py) - surf(px - eps, py)) / (2 * eps)
    gy = (surf(px, py + eps) - surf(px, py - eps)) / (2 * eps)
    gn = math.hypot(gx, gy)
    ang_g = math.atan2(gy, gx)
    pts = {"Q": (px + r * math.cos(ang_g), py + r * math.sin(ang_g), OUTPUT),
           "R": (px + r * math.cos(ang_g - 1.5), py + r * math.sin(ang_g - 1.5), INPUT)}
    p0 = proj(px, py, 0)
    ps = proj(px, py, surf(px, py))
    f.line(*p0, *ps, color=ACCENT, dash="4 3", sw=1.3)
    f.raw(f'<circle cx="{ps[0]:.1f}" cy="{ps[1]:.1f}" r="5" fill="{ACCENT}"/>')
    f.raw(f'<circle cx="{p0[0]:.1f}" cy="{p0[1]:.1f}" r="4" fill="{ACCENT}"/>')
    f.text(ps[0] - 10, ps[1] - 10, "$p$", size=15, color=ACCENT, anchor="end")
    f.text(p0[0] - 10, p0[1] + 4, "$p'$", size=15, color=ACCENT, anchor="end")
    for name, (x, y, role) in pts.items():
        b = proj(x, y, 0)
        t = proj(x, y, surf(x, y))
        f.arrow(*p0, *b, color=role[0], sw=2.2)
        f.line(*b, *t, color=role[0], dash="4 3", sw=1.3)
        f.raw(f'<circle cx="{t[0]:.1f}" cy="{t[1]:.1f}" r="5" fill="{role[0]}"/>')
        f.text(t[0] + 10, t[1] - 10, f"${name}$", size=15, color=role[2], anchor="start")
        f.text(b[0] + 10, b[1] + 12, f"${name}'$", size=15, color=role[2], anchor="start")
    f.text(30, 70, "바닥: $(x, y)$ 평면", size=13, color=MUTED, anchor="start")
    f.text(30, 94, "점선 원: $p'$에서 같은 거리", size=13, color=MUTED, anchor="start")
    f.text(30, 118, "$Q$가 $R$보다 높다", size=13, color=OUTPUT[2], anchor="start")
    f.save(f"{OUT}/surface_directions.svg")


# 15. 단위원과 접하는 직선 ---------------------------------------------------------
def tangent_line_circle():
    f = Fig(760, 410)
    f.text(380, 24, "단위원 위에서 $3x + 2y$가 가장 커지는 점: 직선이 원에 접하는 곳", size=16, weight=700)
    ox, oy, s = 250, 225, 120
    P = lambda x, y: (ox + x * s, oy - y * s)
    f.line(P(-1.6, 0)[0], oy, P(1.9, 0)[0], oy, color=LINE, sw=1.2)
    f.line(ox, P(0, -1.4)[1], ox, P(0, 1.5)[1], color=LINE, sw=1.2)
    f.raw(f'<circle cx="{ox}" cy="{oy}" r="{s}" fill="none" stroke="{INK}" stroke-width="2"/>')
    k_max = math.sqrt(13)
    for k, col, dash in ((2.0, MUTED, "5 4"), (k_max, ACCENT, None)):
        # 3x + 2y = k 를 y 범위로 클리핑
        ya, yb = 1.45, -1.0
        f.line(*P((k - 2 * ya) / 3, ya), *P((k - 2 * yb) / 3, yb), color=col, sw=2 if dash is None else 1.5, dash=dash)
    t = (3 / k_max, 2 / k_max)
    f.line(*P(0, 0), *P(*t), color=HIDDEN[0], sw=2.2)
    tp = P(*t)
    f.raw(f'<circle cx="{tp[0]:.1f}" cy="{tp[1]:.1f}" r="5" fill="{ACCENT}"/>')
    # 직각 표시
    d = 0.09
    u = (t[0], t[1])
    v = (-t[1], t[0])
    c1 = P(t[0] - d * u[0], t[1] - d * u[1])
    c2 = P(t[0] - d * u[0] + d * v[0], t[1] - d * u[1] + d * v[1])
    c3 = P(t[0] + d * v[0], t[1] + d * v[1])
    f.path(f"M{c1[0]:.1f},{c1[1]:.1f} L{c2[0]:.1f},{c2[1]:.1f} L{c3[0]:.1f},{c3[1]:.1f}", color=INK, sw=1.2,
           arrow=False)
    th = math.atan2(t[1], t[0])
    arc_r = 32
    f.path(f"M{ox + arc_r},{oy} A{arc_r},{arc_r} 0 0 0 {ox + arc_r * math.cos(th):.1f},{oy - arc_r * math.sin(th):.1f}",
           color=INK, sw=1.2, arrow=False)
    f.text(ox + 46, oy - 12, "$θ$", size=15)
    f.text(P(-1.05, 0.95)[0], P(-1.05, 0.95)[1], "$x^2 + y^2 = 1$", size=14)
    f.text(P(4 / 3, -1.0)[0] - 8, P(4 / 3, -1.0)[1] + 4, "$3x + 2y = 2$", size=13, color=MUTED, anchor="end")
    lab = P((k_max + 2.0) / 3, -1.0)
    f.text(lab[0] + 8, lab[1], "$3x + 2y$ = √13", size=14, color=ACCENT, anchor="start")
    f.text(lab[0] + 8, lab[1] + 22, "(최대, 원에 접함)", size=12, color=ACCENT, anchor="start")
    f.text(tp[0] + 14, tp[1] - 16, "접점 $(3, 2)$ / √13", size=13, color=ACCENT, anchor="start")
    f.text(380, 394, "접점을 지나는 반지름은 접선과 직교하므로, 반지름의 방향은 $(3, 2)$:  tan $θ$ = 2/3",
           size=13, color=MUTED)
    f.save(f"{OUT}/tangent_line_circle.svg")


# 16. learning rate -----------------------------------------------------------------
def lr_panel(f, x0, title, w0, lr, n, color, note):
    ox, oy, sx, sy = x0 + 190, 290, 62, 32
    P = lambda w, l: (ox + w * sx, oy - l * sy)
    f.text(ox, 62, title, size=14, weight=700)
    f.line(P(-2.9, 0)[0], oy, P(2.9, 0)[0], oy, color=LINE, sw=1.2)
    pts = [P(-2.7 + 5.4 * k / 120, (-2.7 + 5.4 * k / 120) ** 2) for k in range(121)]
    f.path("M" + " L".join(f"{a:.1f},{b:.1f}" for a, b in pts), color=INK, sw=2, arrow=False)
    f.text(P(2.9, 0)[0] + 8, oy, "$w$", size=13, anchor="start")
    w = w0
    seq = [w]
    for _ in range(n):
        w = w - lr * 2 * w
        seq.append(w)
    for i, w in enumerate(seq):
        p = P(w, w * w)
        if i:
            q = P(seq[i - 1], seq[i - 1] ** 2)
            f.arrow(q[0], q[1], p[0], p[1], color=color, sw=1.6)
        f.raw(f'<circle cx="{p[0]:.1f}" cy="{p[1]:.1f}" r="4.5" fill="{color}"/>')
    s = P(seq[0], seq[0] ** 2)
    f.text(s[0] + (14 if seq[0] > 0 else -14), s[1] + 2, "시작", size=12, color=color,
           anchor="start" if seq[0] > 0 else "end")
    f.raw(f'<circle cx="{ox}" cy="{oy}" r="4" fill="#ffffff" stroke="{OUTPUT[0]}" stroke-width="2"/>')
    f.text(ox, oy + 18, "최솟값", size=12, color=OUTPUT[2])
    f.text(ox, 330, note, size=13, color=MUTED)


def learning_rate_overshoot():
    f = Fig(860, 350)
    f.text(430, 24, "learning rate가 너무 크면 최솟값을 지나쳐 오히려 발산한다  ($L(w) = w^2$)", size=16,
           weight=700)
    lr_panel(f, 20, "적당한 learning rate ($η$ = 0.2)", 2.3, 0.2, 6, OUTPUT[0], "한 걸음마다 최솟값에 가까워짐")
    lr_panel(f, 440, "너무 큰 learning rate ($η$ = 1.1)", 1.0, 1.1, 4, ACCENT, "최솟값을 건너뛰며 점점 멀어짐")
    f.line(430, 60, 430, 330, color=GRID, sw=1)
    f.save(f"{OUT}/learning_rate_overshoot.svg")


ALL = [weather_records, exact_match_lookup, too_few_features, more_features, no_exact_match,
       nearest_neighbor_distance, vector_times_weights, critical_points, normal_eq_shapes, perturb_weights,
       tangent_slope, unit_vector_decomposition, surface_point_p, surface_directions, tangent_line_circle,
       learning_rate_overshoot]

if __name__ == "__main__":
    for fn in ALL:
        fn()
    print(" ".join(f"{OUT}/{fn.__name__}.svg" for fn in ALL))
