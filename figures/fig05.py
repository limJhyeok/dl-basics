"""05_mlp_backprop_residual 노트북 그림. 실행: python3 figures/fig05.py && figures/render.sh figures/svg/<name>.svg"""
import math
import os

from svg import (ACCENT, GRID, HIDDEN, INK, INPUT, LINE, MATH, MUTED, NEUTRAL, OUTPUT, WEIGHT, Fig)

OUT = os.path.join(os.path.dirname(__file__), "svg")
os.makedirs(OUT, exist_ok=True)

RED = ACCENT
FAINT = "#ced4da"


# ---------- helpers ----------
def circle(f, cx, cy, r, label, role=NEUTRAL, size=20):
    f.raw(f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="{role[1]}" stroke="{role[0]}" stroke-width="1.8"/>')
    if label:
        f.text(cx, cy, label, size=size, color=role[2])


def _unit(x1, y1, x2, y2):
    d = math.hypot(x2 - x1, y2 - y1)
    return (x2 - x1) / d, (y2 - y1) / d


def edge(f, p, q, rp=0, rq=0, color=LINE, sw=1.6, off=0, dash=None, reverse=False):
    """p -> q 화살표. rp, rq: 양 끝 노드 반지름만큼 줄임. off: 진행방향 기준 오른쪽으로 평행 이동.
    reverse=True면 q -> p 방향으로 그림(역전파용). 화살표 중점을 반환."""
    ux, uy = _unit(*p, *q)
    nx, ny = -uy, ux
    a = (p[0] + ux * rp + nx * off, p[1] + uy * rp + ny * off)
    b = (q[0] - ux * rq + nx * off, q[1] - uy * rq + ny * off)
    if reverse:
        a, b = b, a
    f.arrow(round(a[0], 1), round(a[1], 1), round(b[0], 1), round(b[1], 1), color=color, sw=sw, dash=dash)
    return (a[0] + b[0]) / 2, (a[1] + b[1]) / 2


def plot(f, X, Y, W, H, xr, yr, curves, xticks=(), yticks=(), tick_fmt="{:g}"):
    sx = lambda v: X + (v - xr[0]) / (xr[1] - xr[0]) * W
    sy = lambda v: Y + H - (v - yr[0]) / (yr[1] - yr[0]) * H
    for t in xticks:
        f.line(sx(t), Y, sx(t), Y + H, color="#f1f3f5", sw=1)
        f.text(sx(t), Y + H + 14, tick_fmt.format(t), size=11, color=MUTED)
    for t in yticks:
        f.line(X, sy(t), X + W, sy(t), color="#f1f3f5", sw=1)
        f.text(X - 8, sy(t), tick_fmt.format(t), size=11, color=MUTED, anchor="end")
    f.rect(X, Y, W, H, stroke=GRID, fill="none", r=0, sw=1)
    if yr[0] < 0 < yr[1]:
        f.line(X, sy(0), X + W, sy(0), color="#adb5bd", sw=1.2)
    if xr[0] < 0 < xr[1]:
        f.line(sx(0), Y, sx(0), Y + H, color="#adb5bd", sw=1.2)
    for fn, color, sw, dash in curves:
        segs, cur = [], []
        for k in range(401):
            x = xr[0] + (xr[1] - xr[0]) * k / 400
            y = fn(x)
            if y is None:
                if cur:
                    segs.append(cur)
                cur = []
                continue
            y = max(yr[0], min(yr[1], y))
            cur.append((sx(x), sy(y)))
        if cur:
            segs.append(cur)
        for s in segs:
            f.path("M" + " L".join(f"{a:.1f},{b:.1f}" for a, b in s), color=color, sw=sw, arrow=False, dash=dash)
    return sx, sy


def sigmoid(x):
    return 1 / (1 + math.exp(-x))


# ---------- 1, 2. computation graph ----------
NODES = dict(x=(70, 90), W=(70, 220), mul=(240, 155), plus=(430, 155), b=(430, 275),
             mse=(630, 155), y=(630, 275), loss=(810, 155))


def _graph_nodes(f, faded=False):
    role = NEUTRAL
    circle(f, *NODES["mul"], 30, "×", role, size=22)
    circle(f, *NODES["plus"], 30, "+", role, size=22)
    circle(f, *NODES["mse"], 36, "MSE", role, size=15)
    f.box(*NODES["x"], 50, 36, "$x$", INPUT, size=18)
    f.box(*NODES["W"], 50, 36, "$W$", WEIGHT, size=18)
    f.box(*NODES["b"], 50, 36, "$b$", WEIGHT, size=18)
    f.box(*NODES["y"], 50, 36, "$y$", OUTPUT, size=18)
    f.box(*NODES["loss"], 70, 36, "loss", NEUTRAL, size=16)


def compgraph_forward():
    f = Fig(880, 345)
    f.text(440, 24, "computation graph: $\u0177 = Wx + b$,  loss = MSE($\u0177$, $y$)", size=16, weight=700)
    N = NODES
    edge(f, N["x"], N["mul"], 26, 31)
    edge(f, N["W"], N["mul"], 26, 31)
    mid = edge(f, N["mul"], N["plus"], 31, 31)
    f.text(mid[0], mid[1] - 16, "$Wx$", size=15)
    edge(f, N["b"], N["plus"], 19, 31)
    mid = edge(f, N["plus"], N["mse"], 31, 37)
    f.text(mid[0], mid[1] - 16, "$\u0177$", size=16)
    edge(f, N["y"], N["mse"], 19, 37)
    edge(f, N["mse"], N["loss"], 37, 36)
    _graph_nodes(f)
    f.text(440, 328, "왼쪽에서 오른쪽으로 계산해 loss를 구합니다 (forward propagation)", size=13, color=MUTED)
    f.save(f"{OUT}/compgraph_forward.svg")


def compgraph_backward():
    f = Fig(880, 425)
    f.text(440, 24, "역전파: 오른쪽에서 왼쪽으로, upstream gradient × local gradient", size=16, weight=700)
    N = NODES
    # 흐린 forward 간선
    for a, b, ra, rb in (("x", "mul", 26, 31), ("W", "mul", 26, 31), ("mul", "plus", 31, 31),
                         ("b", "plus", 19, 31), ("plus", "mse", 31, 37), ("y", "mse", 19, 37),
                         ("mse", "loss", 37, 36)):
        edge(f, N[a], N[b], ra, rb, color=FAINT, sw=1.3)
    # 역전파 간선 (빨강), 진행방향 오른쪽(아래)으로 평행 이동
    m = edge(f, N["mse"], N["loss"], 37, 36, color=RED, sw=2, off=14, reverse=True)
    f.text(m[0], m[1] + 20, "① 1", size=14, color=RED)
    m = edge(f, N["plus"], N["mse"], 31, 37, color=RED, sw=2, off=14, reverse=True)
    f.text(m[0], m[1] + 22, "② $2(\u0177 \u2212 y) / N$", size=14, color=RED)
    m = edge(f, N["mul"], N["plus"], 31, 31, color=RED, sw=2, off=14, reverse=True)
    f.text(m[0], m[1] + 22, "③ = ② × 1", size=14, color=RED)
    m = edge(f, N["b"], N["plus"], 19, 31, color=RED, sw=2, off=-14, reverse=True)
    f.text(m[0] - 18, m[1] + 4, "② × 1", size=14, color=RED, anchor="end")
    m = edge(f, N["W"], N["mul"], 26, 31, color=RED, sw=2, off=14, reverse=True)
    f.text(m[0] - 2, m[1] + 30, "③ × $x$", size=14, color=RED)
    _graph_nodes(f)
    f.text(70, 52, "데이터라 gradient 불필요", size=12, color=MUTED)
    f.text(630, 310, "정답이라 gradient 불필요", size=12, color=MUTED)

    y0 = 345
    f.text(440, y0, "$d$loss$/dW$ = ① × ② × 1 × $x$ = $2(\u0177 \u2212 y)x / N$", size=15, color=INK)
    f.text(440, y0 + 28, "$d$loss$/db$ = ① × ② × 1 = $2(\u0177 \u2212 y) / N$", size=15, color=INK)
    f.text(440, y0 + 56, "(데이터가 여러 개면 각 데이터의 값을 더합니다)", size=12, color=MUTED)
    f.save(f"{OUT}/compgraph_backward.svg")


# ---------- 3. fully connected ----------
def fc_layer_edges():
    f = Fig(880, 470)
    f.text(440, 24, "입력 2개, 출력 3개인 선형 변환 $xW$: 모든 입력이 모든 출력에 연결된다", size=16, weight=700)
    # 위: 행렬 곱
    cw, ch, y = 64, 36, 80
    x0 = 70
    for k, lab in enumerate(["$i_1$", "$i_2$"]):
        f.rect(x0 + k * cw, y + ch / 2, cw, ch, stroke=INPUT[0], fill=INPUT[1], r=0)
        f.text(x0 + k * cw + cw / 2, y + ch, lab, size=17, color=INPUT[2])
    f.text(x0 + cw, y + 2 * ch + 22, "input (1×2)", size=12, color=MUTED)
    f.text(x0 + 2 * cw + 24, y + ch, "·", size=26, color=MUTED)
    wx = x0 + 2 * cw + 50
    for r in range(2):
        for c in range(3):
            f.rect(wx + c * cw, y + r * ch, cw, ch, stroke=WEIGHT[0], fill=WEIGHT[1], r=0)
            f.text(wx + c * cw + cw / 2, y + r * ch + ch / 2, f"$W_{{{r + 1}{c + 1}}}$", size=16,
                   color=HIDDEN[0] if r == 0 else INPUT[0])
    f.text(wx + 1.5 * cw, y + 2 * ch + 22, "W (2×3)", size=12, color=MUTED)
    f.text(wx + 3 * cw + 24, y + ch, "=", size=22, color=MUTED)
    ox = wx + 3 * cw + 50
    for k in range(3):
        f.rect(ox + k * cw, y + ch / 2, cw, ch, stroke=OUTPUT[0], fill=OUTPUT[1], r=0)
        f.text(ox + k * cw + cw / 2, y + ch, f"$o_{k + 1}$", size=17, color=OUTPUT[2])
    f.text(ox + 1.5 * cw, y + 2 * ch + 22, "out (1×3)", size=12, color=MUTED)

    # 아래: 그래프
    ins = {1: (160, 270), 2: (160, 390)}
    outs = {1: (420, 230), 2: (420, 330), 3: (420, 430)}
    colors = {1: HIDDEN[0], 2: INPUT[0]}
    for i, p in ins.items():
        for o, q in outs.items():
            ux, uy = _unit(*p, *q)
            edge(f, p, q, 24, 26, color=colors[i], sw=1.6)
            lx, ly = q[0] - ux * 78, q[1] - uy * 78
            f.text(lx, ly - 11, f"$W_{{{i}{o}}}$", size=13, color=colors[i])
    for i, p in ins.items():
        circle(f, *p, 24, f"$i_{i}$", INPUT, size=18)
    for o, q in outs.items():
        circle(f, *q, 26, f"$o_{o}$", OUTPUT, size=18)
    for k in range(3):
        f.text(530, 270 + k * 60, f"$o_{k + 1} = W_{{1{k + 1}}} i_1 + W_{{2{k + 1}}} i_2$", size=17,
               anchor="start")
    f.text(530, 450, "간선 하나 = 가중치 하나 (bias는 생략)", size=13, color=MUTED, anchor="start")
    f.save(f"{OUT}/fc_layer_edges.svg")


# ---------- 4. perceptron ----------
def perceptron_neuron():
    f = Fig(880, 330)
    f.text(440, 24, "퍼셉트론: 신경세포를 흉내 낸 계산 단위", size=16, weight=700)
    ins = [(90, 90), (90, 165), (90, 240)]
    body = (330, 165)
    for k, p in enumerate(ins):
        f.box(*p, 54, 36, f"$x_{k + 1}$", INPUT, size=17)
        m = edge(f, (p[0] + 27, p[1]), body, 0, 46, color=LINE)
        f.text(m[0] - 6, m[1] - 14, f"$w_{k + 1}$", size=15, color=WEIGHT[2])
    circle(f, *body, 46, "Σ", HIDDEN, size=26)
    f.text(body[0], body[1] + 62, "+ $b$", size=15, color=WEIGHT[2])
    f.arrow(body[0] + 47, body[1], 486, body[1])
    f.box(540, body[1], 104, 52, "", NEUTRAL)
    # 작은 sigmoid 아이콘
    pts = [(540 - 38 + 76 * k / 40, body[1] + 16 - 32 * sigmoid((k - 20) / 3.5)) for k in range(41)]
    f.path("M" + " L".join(f"{a:.1f},{b:.1f}" for a, b in pts), color=HIDDEN[0], sw=2.2, arrow=False)
    f.arrow(593, body[1], 690, body[1])
    f.box(740, body[1], 90, 40, "$y$", OUTPUT, size=18)

    labels = [(90, "수상돌기", "여러 입력 신호"), (330, "세포체", "가중치를 곱해 더함"),
              (540, "발화 여부", "활성화 함수"), (740, "축삭", "출력 신호")]
    for x, a, b in labels:
        f.text(x, 280, a, size=14, weight=700, color=INK)
        f.text(x, 302, b, size=12, color=MUTED)
    f.text(560, 80, "$y = f(w_1 x_1 + w_2 x_2 + w_3 x_3 + b)$", size=17)
    f.save(f"{OUT}/perceptron_neuron.svg")


# ---------- 5. step vs sigmoid ----------
def step_vs_sigmoid():
    f = Fig(760, 330)
    f.text(380, 24, "계단 함수를 부드럽게 만든 sigmoid", size=16, weight=700)
    X, Y, W, H = 70, 60, 420, 220
    plot(f, X, Y, W, H, (-6, 6), (-0.1, 1.1),
         [(lambda x: None if abs(x) < 1e-9 else (1.0 if x > 0 else 0.0), INPUT[0], 2.4, None),
          (sigmoid, HIDDEN[0], 2.6, None)],
         xticks=(-6, -4, -2, 0, 2, 4, 6), yticks=(0, 0.5, 1))
    f.line(530, 100, 560, 100, color=INPUT[0], sw=2.6)
    f.text(570, 100, "계단 함수 (Rosenblatt, 1958)", size=13, anchor="start")
    f.text(570, 122, "기울기가 거의 모든 곳에서 0", size=12, color=MUTED, anchor="start")
    f.text(570, 140, "→ 경사 하강으로 학습할 수 없음", size=12, color=MUTED, anchor="start")
    f.line(530, 190, 560, 190, color=HIDDEN[0], sw=2.6)
    f.text(570, 190, "sigmoid  $1 / (1 + e^{\u2212x})$", size=13, anchor="start")
    f.text(570, 212, "모든 곳에서 미분 가능", size=12, color=MUTED, anchor="start")
    f.text(570, 230, "출력은 0과 1 사이", size=12, color=MUTED, anchor="start")
    f.save(f"{OUT}/step_vs_sigmoid.svg")


# ---------- 6. activation functions + derivatives ----------
def activation_curves():
    f = Fig(900, 330)
    f.text(450, 24, "활성화 함수(실선)와 그 미분(점선)", size=16, weight=700)
    W, H, Y = 230, 200, 80
    panels = [
        ("sigmoid", 50, (-5, 5), (-0.2, 1.2), sigmoid, lambda x: sigmoid(x) * (1 - sigmoid(x)),
         (-4, -2, 0, 2, 4), (0, 0.25, 1), "미분의 최댓값 0.25"),
        ("tanh", 340, (-5, 5), (-1.2, 1.2), math.tanh, lambda x: 1 - math.tanh(x) ** 2,
         (-4, -2, 0, 2, 4), (-1, 0, 1), "미분의 최댓값 1"),
        ("ReLU", 630, (-3, 3), (-0.6, 3.2), lambda x: max(0.0, x),
         lambda x: None if abs(x) < 1e-9 else (1.0 if x > 0 else 0.0),
         (-2, 0, 2), (0, 1, 2, 3), "x > 0이면 미분이 항상 1"),
    ]
    for name, X, xr, yr, fn, dfn, xt, yt, note in panels:
        f.text(X + W / 2, 56, name, size=15, weight=700, color=HIDDEN[2])
        plot(f, X, Y, W, H, xr, yr, [(dfn, MUTED, 2, "5 4"), (fn, HIDDEN[0], 2.6, None)],
             xticks=xt, yticks=yt)
        f.text(X + W / 2, Y + H + 38, note, size=12, color=MUTED)
    f.save(f"{OUT}/activation_curves.svg")


# ---------- 7. VGG depth vs error ----------
def vgg_depth_error():
    f = Fig(780, 360)
    f.text(390, 24, "VGG: 층을 쌓을수록 error가 줄다가 19층에서 멈춤", size=16, weight=700)
    data = [("A", 11, 29.6), ("B", 13, 28.7), ("C", 16, 28.1), ("D", 16, 27.0), ("E", 19, 27.3)]
    X, Y, W, H = 110, 70, 440, 210
    yr = (26.5, 30.0)
    sx = lambda i: X + W * (i + 0.5) / len(data)
    sy = lambda v: Y + H - (v - yr[0]) / (yr[1] - yr[0]) * H
    for t in (27, 28, 29, 30):
        f.line(X, sy(t), X + W, sy(t), color="#f1f3f5", sw=1)
        f.text(X - 8, sy(t), f"{t}%", size=11, color=MUTED, anchor="end")
    f.rect(X, Y, W, H, stroke=GRID, fill="none", r=0, sw=1)
    pts = [(sx(i), sy(v)) for i, (_, _, v) in enumerate(data)]
    f.path("M" + " L".join(f"{a:.1f},{b:.1f}" for a, b in pts), color=HIDDEN[0], sw=2.2, arrow=False)
    for i, ((cfg, depth, v), (px, py)) in enumerate(zip(data, pts)):
        c = ACCENT if cfg == "E" else HIDDEN[0]
        f.raw(f'<circle cx="{px}" cy="{py}" r="5" fill="{c}"/>')
        f.text(px, py - 16, f"{v}", size=13, color=c)
        f.text(px, Y + H + 16, f"{cfg}", size=13, weight=700)
        f.text(px, Y + H + 34, f"{depth}층", size=12, color=MUTED)
    f.text(X - 66, Y + H / 2, "top-1 error", size=12, color=MUTED)
    f.text(590, 120, "깊이 11층 → 16층:", size=13, anchor="start")
    f.text(590, 140, "error 29.6% → 27.0%", size=13, anchor="start", color=HIDDEN[2])
    f.text(590, 180, "19층(E)은 16층(D)보다", size=13, anchor="start")
    f.text(590, 200, "오히려 조금 나쁨", size=13, anchor="start", color=ACCENT)
    f.text(390, 340, "Simonyan & Zisserman (2015) Table 3의 단일 scale 학습(S = 256) 결과로 다시 그림 · ImageNet val",
           size=12, color=MUTED)
    f.save(f"{OUT}/vgg_depth_error.svg")


# ---------- 8. deep chain backward ----------
def deep_chain_backward():
    f = Fig(900, 330)
    f.text(450, 24, "$n$층 MLP(활성화 함수 생략)에서 첫 층까지 내려가는 gradient", size=16, weight=700)
    y = 110
    items = [("$x$", INPUT, 50, 46), ("$W_1$", WEIGHT, 150, 64), ("$out_1$", HIDDEN, 250, 64),
             ("$W_2$", WEIGHT, 350, 64), ("$out_2$", HIDDEN, 450, 64), ("⋯", None, 530, 30),
             ("$W_n$", WEIGHT, 610, 64), ("$out_n$", HIDDEN, 710, 64), ("loss", NEUTRAL, 820, 66)]
    for k, (lab, role, x, w) in enumerate(items):
        if role is None:
            f.text(x, y, lab, size=22, color=MUTED)
        else:
            f.box(x, y, w, 40, lab, role, size=16)
        if k:
            px, pw = items[k - 1][2], items[k - 1][3]
            left = px + (pw / 2 if items[k - 1][1] else 14)
            right = x - (w / 2 if role else 14)
            f.arrow(left + 2, y, right - 3, y, color=FAINT)
    # 역전파 (빨강)
    yb = 170
    back = [(820, 710, "$d$loss$/d out_n$"), (710, 450, "× $W_n$ ⋯ × $W_3$"), (450, 250, "× $W_2$"),
            (250, 150, "× $x$")]
    for a, b, lab in back:
        f.arrow(a - 20, yb, b + 20, yb, color=RED, sw=2)
        f.text((a + b) / 2, yb + 20, lab, size=15, color=RED)
    f.text(150, yb + 52, "$d$loss$/dW_1$", size=15, color=RED, weight=700)
    f.text(450, 262, "$d$loss$/dW_1$ = $d$loss$/d out_n$ · $W_n W_{n-1} \u22ef W_2$ · $x$", size=17)
    f.text(450, 294, "곱해지는 값이 대체로 1보다 작으면 0으로 사라지고(vanishing), 크면 폭발합니다(exploding)",
           size=13, color=MUTED)
    f.text(450, 314, "(스칼라로 생각한 식입니다. 행렬이면 전치와 곱하는 순서가 바뀌지만 '길게 곱해진다'는 점은 같습니다)",
           size=12, color=MUTED)
    f.save(f"{OUT}/deep_chain_backward.svg")


# ---------- 9. residual block ----------
def residual_block_skip():
    f = Fig(700, 430)
    f.text(350, 24, "residual connection: $y = F(x) + x$", size=16, weight=700)
    cx = 280
    f.box(cx, 70, 60, 36, "$x$", INPUT, size=18)
    f.arrow(cx, 88, cx, 122)
    f.box(cx, 145, 170, 42, "Linear", WEIGHT, size=15)
    f.arrow(cx, 166, cx, 196)
    f.box(cx, 215, 170, 34, "ReLU", NEUTRAL, size=14)
    f.arrow(cx, 232, cx, 262)
    f.box(cx, 285, 170, 42, "Linear", WEIGHT, size=15)
    f.arrow(cx, 306, cx, 332)
    circle(f, cx, 350, 16, "+", NEUTRAL, size=20)
    f.arrow(cx, 366, cx, 392)
    f.text(cx, 408, "$F(x) + x$", size=16)
    f.vbrace(cx - 100, 124, 306, left=True)
    f.text(cx - 122, 215, "$F(x)$", size=18, anchor="end", color=WEIGHT[2])
    f.path(f"M{cx},100 H{cx + 130} Q{cx + 150},100 {cx + 150},120 V330 Q{cx + 150},350 {cx + 130},350 H{cx + 18}",
           color=HIDDEN[0], sw=2.2)
    tx = cx + 166
    f.text(tx, 150, "$x$ (identity)", size=15, color=HIDDEN[2], anchor="start")
    f.text(tx, 200, "역전파 때 이 길로", size=12, color=MUTED, anchor="start")
    f.text(tx, 218, "gradient가 그대로 전달", size=12, color=MUTED, anchor="start")
    f.text(tx, 252, "$dy / dx = 1 + dF / dx$", size=15, color=RED, anchor="start")
    f.text(690, 408, "He et al. (2016) Figure 2를 바탕으로 다시 그림", size=11, color=MUTED, anchor="end")
    f.save(f"{OUT}/residual_block_skip.svg")


if __name__ == "__main__":
    compgraph_forward()
    compgraph_backward()
    fc_layer_edges()
    perceptron_neuron()
    step_vs_sigmoid()
    activation_curves()
    vgg_depth_error()
    deep_chain_backward()
    residual_block_skip()
    print("ok")
