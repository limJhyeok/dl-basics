"""03_rnn_language_model 노트북 그림. 실행: python3 figures/fig03.py && figures/render.sh"""
import math
import os

from svg import (ACCENT, GRID, HIDDEN, INK, INPUT, LINE, MUTED, NEUTRAL, OUTPUT, WEIGHT, Fig)

OUT = os.path.join(os.path.dirname(__file__), "svg")
os.makedirs(OUT, exist_ok=True)


def bars(f, x0, y0, w, h, labels, values, colors=None, highlight=None, ymax=1.0,
         label_size=13, value_fmt="{:.2f}", show_values=True, axis_label=None):
    """간단한 막대 그래프. (x0, y0)는 축의 왼쪽 아래."""
    n = len(values)
    slot = w / n
    bw = slot * 0.56
    f.line(x0, y0, x0 + w + 6, y0, color=LINE, sw=1.3)
    for i, v in enumerate(values):
        cx = x0 + slot * (i + 0.5)
        bh = h * v / ymax
        c = colors[i] if colors else (OUTPUT[0] if i == highlight else "#ced4da")
        if v > 0:
            f.rect(cx - bw / 2, y0 - bh, bw, bh, stroke=c, fill=c, r=2, sw=1)
        if show_values and v > 0:
            f.text(cx, y0 - bh - 11, value_fmt.format(v), size=12,
                   color=OUTPUT[0] if i == highlight else MUTED)
        if labels[i]:
            f.text(cx, y0 + 15, labels[i], size=label_size, color=INK if i == highlight else MUTED)
    if axis_label:
        f.text(x0 + w / 2, y0 + 38, axis_label, size=12, color=MUTED)


# 1. embedding lookup -------------------------------------------------------
def embedding_lookup():
    f = Fig(900, 330)
    f.text(450, 26, "Embedding: 단어 → 정수 index → embedding matrix의 한 행", size=17, weight=700)

    f.box(70, 165, 80, 40, "dog", INPUT, size=18)
    f.arrow(112, 165, 172, 165)
    f.text(142, 148, "word2idx", size=12, color=MUTED)
    f.box(205, 165, 56, 40, "57", NEUTRAL, size=18)
    f.arrow(235, 165, 300, 165)
    f.text(267, 148, "lookup", size=12, color=MUTED)

    # matrix
    rows = [("0", "<pad>"), ("1", "<sos>"), ("", "⋮"), ("57", "dog"), ("", "⋮"), ("9241", "tutu")]
    vals = [["0.00", "0.00", "0.00", "0.00"], ["0.41", "-1.20", "0.07", "0.93"], ["", "⋮", "", ""],
            ["0.23", "0.10", "-0.55", "1.31"], ["", "⋮", "", ""], ["-0.62", "0.88", "0.15", "-0.04"]]
    mx, my, cw, rh = 400, 80, 70, 34
    f.rect(mx, my, cw * 4 + 40, rh * len(rows), stroke=WEIGHT[0], fill="#ffffff", r=6)
    for r, ((idx, word), vs) in enumerate(zip(rows, vals)):
        y = my + rh * r + rh / 2
        if word == "dog":
            f.rect(mx + 2, my + rh * r + 2, cw * 4 + 36, rh - 4, stroke=HIDDEN[0], fill=HIDDEN[1], r=5)
        f.text(mx - 48, y, idx, size=13, color=MUTED, anchor="end")
        f.text(mx - 40, y, word, size=13, color=INK if word == "dog" else MUTED, anchor="start")
        for c, v in enumerate(vs):
            f.text(mx + 20 + cw * c + cw / 2, y, v, size=14,
                   color=HIDDEN[2] if word == "dog" else INK)
        f.text(mx + 20 + cw * 4 + 4, y, "…" if word != "⋮" else "", size=14, color=MUTED)
    bottom = my + rh * len(rows)
    f.brace(mx + 6, mx + cw * 4 + 34, bottom + 8, up=False)
    f.text(mx + (cw * 4 + 40) / 2, bottom + 32, "emb_dim (이 노트북은 128)", size=13, color=MUTED)
    f.text(mx + (cw * 4 + 40) / 2, my - 18, "embedding matrix  (vocab_size × emb_dim)", size=13,
           color=WEIGHT[2])

    # output vector
    oy = my + rh * 3 + rh / 2
    f.arrow(mx + cw * 4 + 46, oy, 760, oy, color=HIDDEN[0])
    f.box(815, oy, 100, 40, "dog 벡터", HIDDEN, size=15)
    f.text(815, oy + 38, "학습되는 파라미터", size=12, color=MUTED)
    f.text(815, 90, "처음엔 무작위 값,", size=13, color=MUTED)
    f.text(815, 110, "학습하며 갱신", size=13, color=MUTED)
    f.save(f"{OUT}/embedding_lookup.svg")


# 2. dependency (재구성) ----------------------------------------------------
def dependency():
    f = Fig(760, 260)
    f.text(380, 24, "멀리 떨어진 단어끼리도 문법적으로 연결된다 (의존 구문 분석)", size=16, weight=700)
    words = ["백설공주는", "말을", "타고", "성에", "갔다."]
    tags = ["NP_SBJ", "NP_OBJ", "VP", "NP_AJT", "VP"]
    xs = [90, 240, 380, 520, 670]
    y = 200
    f.text(380, 246, "임준호 외(2015)의 예시를 다시 그림 · 화살표: 지배하는 말 → 의존하는 말", size=12, color=MUTED)
    for x, w, t in zip(xs, words, tags):
        f.rect(x - 62, y - 20, 124, 40, stroke=GRID, fill="#f8f9fa", r=6)
        f.text(x, y, w, size=17)
        f.text(x, y - 38, t, size=12, color=MUTED)
    # 타고 -> 백설공주는, 말을 (파랑) / 갔다 -> 성에, 타고 (초록)
    def arc(a, b, hgt, color):
        x1, x2 = xs[a], xs[b]
        f.path(f"M{x1},{y - 52} C{x1},{y - 52 - hgt} {x2},{y - 52 - hgt} {x2},{y - 54}",
               color=color, sw=2)
    arc(2, 0, 80, HIDDEN[0])
    arc(2, 1, 40, HIDDEN[0])
    arc(4, 3, 40, OUTPUT[0])
    arc(4, 2, 80, OUTPUT[0])
    f.save(f"{OUT}/dependency_example.svg")


# 3. unrolled RNN ------------------------------------------------------------
def rnn_unroll(with_outputs=False, name="rnn_unroll"):
    H = 330 if with_outputs else 280
    f = Fig(860, H)
    cols = [("h_0", None), ("h_1", "x_1"), ("h_2", "x_2"), ("⋯", None), ("h_t", "x_t"), ("⋯", None),
            ("h_T", "x_T")]
    xs = [70, 190, 310, 405, 500, 595, 690]
    hy = 170 if with_outputs else 130
    bw, bh = 76, 50
    for (h, x), cx in zip(cols, xs):
        if h == "⋯":
            f.text(cx, hy, "⋯", size=22, color=MUTED)
            continue
        f.box(cx, hy, bw, bh, f"${h}$", HIDDEN, size=19)
        if x:
            f.box(cx, hy + 100, 60, 38, f"${x}$", INPUT, size=18)
            f.arrow(cx, hy + 80, cx, hy + bh / 2 + 3)
            if x == "x_1":
                f.text(cx + 30, hy + 55, "$W_{ih}$", size=14, color=WEIGHT[2], anchor="start")
        if with_outputs and x:
            f.box(cx, hy - 105, 76, 38, f"$out_{{{x[2:]}}}$", OUTPUT, size=17)
            f.arrow(cx, hy - bh / 2 - 3, cx, hy - 86)
            if x == "x_1":
                f.text(cx + 30, hy - 57, "$W_{ho}$", size=14, color=WEIGHT[2], anchor="start")
    # 가로 화살표
    for i in range(len(xs) - 1):
        a, b = xs[i], xs[i + 1]
        left = a + (bw / 2 if cols[i][0] != "⋯" else 14)
        right = b - (bw / 2 if cols[i + 1][0] != "⋯" else 14)
        f.arrow(left + 2, hy, right - 3, hy)
    f.text((xs[0] + xs[1]) / 2 + 2, hy - 22, "$W_{hh}$", size=14, color=WEIGHT[2])
    f.text(xs[0], hy + 45, "0 벡터", size=12, color=MUTED)

    if with_outputs:
        f.text(800, hy - 105, "다음 단어 분포", size=13, color=OUTPUT[2])
        f.text(800, hy, "hidden", size=13, color=HIDDEN[2])
        f.text(800, hy + 100, "input", size=13, color=INPUT[2])
        f.text(430, 22, "모든 시점에서 다음 단어의 분포를 출력  ·  가중치는 모든 시점이 공유", size=15,
               color=INK, weight=700)
    else:
        f.brace(xs[1] - bw / 2, xs[-1] + bw / 2, hy - bh / 2 - 10, up=True)
        f.text((xs[1] + xs[-1]) / 2, hy - 62, "output: 모든 시점의 hidden vector  (seq_len, batch, hidden)",
               size=14, color=HIDDEN[2])
        f.text(xs[-1] + 52, hy, "= $h_n$", size=15, color=HIDDEN[2], anchor="start")
        f.text(430, 22, "같은 $W_{ih}$, $W_{hh}$를 모든 시점이 공유", size=15, weight=700)
        f.text(800, hy + 100, "input", size=13, color=INPUT[2])
    f.save(f"{OUT}/{name}.svg")


# 4. shapes of one RNN step --------------------------------------------------
def mat(f, x, y, w, h, label, role, top=None, left=None):
    f.rect(x, y, w, h, stroke=role[0], fill=role[1], r=4)
    f.text(x + w / 2, y + h / 2, label, size=17, color=role[2])
    if top:
        f.text(x + w / 2, y - 12, top, size=12, color=MUTED)
    if left:
        f.text(x - 8, y + h / 2, left, size=12, color=MUTED, anchor="end")


def eq_row(f, x, cy, items):
    """items: ("op", 기호) 또는 (w, h, label, role, top, left). 세로 중앙 cy에 왼→오 배치"""
    for it in items:
        if it[0] == "op":
            f.text(x + 16, cy, it[1], size=20, color=MUTED)
            x += 32
            continue
        w, h, label, role, top, left = it
        if left:
            x += 22
        mat(f, x, cy - h / 2, w, h, label, role, top=top, left=left)
        x += w + 8
    return x


def rnn_step_shapes():
    f = Fig(900, 440)
    f.text(450, 26, "한 시점의 계산과 shape  ($B$: batch, $E$: emb_dim, $H$: hidden)", size=16, weight=700)
    B, E, Hh = 44, 64, 110
    for cy, xn, xw, role, wn, wh, dim, bn, note in (
            (115, "x_t", E, INPUT, "W_{ih}", E, "E", "b_{ih}", "input → hidden"),
            (250, "h_{t-1}", Hh, HIDDEN, "W_{hh}", Hh, "H", "b_{hh}", "hidden → hidden")):
        x = eq_row(f, 40, cy, [
            (xw, B, f"${xn}$", role, f"${dim}$", "$B$"), ("op", "×"),
            (Hh, wh, f"${wn}$", WEIGHT, "$H$", f"${dim}$"), ("op", "+"),
            (Hh, 16, "", WEIGHT, "$H$", None), ("op", "="),
            (Hh, B, "", NEUTRAL, "$H$", "$B$")])
        f.text(x - Hh / 2 - 8, cy, note, size=12, color=MUTED)
        f.text(x - 3 * Hh / 2 - 70, cy + 22, f"${bn}$", size=14, color=WEIGHT[2])
    cy = 395
    f.line(40, cy - 50, 860, cy - 48, color=GRID, sw=1.2)
    f.text(40, cy, "tanh(", size=20, color=INK, anchor="start")
    x = eq_row(f, 92, cy, [(Hh, B, "", NEUTRAL, None, None), ("op", "+"), (Hh, B, "", NEUTRAL, None, None)])
    f.text(92 + Hh / 2, cy, "input → hidden", size=12, color=MUTED)
    f.text(x - Hh / 2 - 8, cy, "hidden → hidden", size=12, color=MUTED)
    f.text(x, cy, ")", size=20, color=INK, anchor="start")
    x = eq_row(f, x + 10, cy, [("op", "="), (Hh, B, "$h_t$", HIDDEN, None, "$B$")])
    f.text(x + 8, cy, "다음 시점으로 전달", size=14, color=MUTED, anchor="start")
    f.save(f"{OUT}/rnn_step_shapes.svg")


# 5. hidden -> next word distribution ----------------------------------------
def rnn_next_word():
    f = Fig(900, 330)
    f.text(450, 24, "마지막 hidden vector로 다음 단어의 확률분포 만들기", size=16, weight=700)
    words = ["my", "wife", "really"]
    xs = [80, 200, 320]
    hy = 120
    for i, (w, x) in enumerate(zip(words, xs)):
        f.box(x, hy, 66, 44, f"$h_{i + 1}$", HIDDEN, size=18)
        f.box(x, hy + 86, 76, 34, w, INPUT, size=15)
        f.arrow(x, hy + 68, x, hy + 25)
        if i:
            f.arrow(xs[i - 1] + 35, hy, x - 36, hy)
    # h3 -> linear -> logits -> softmax -> bars
    f.arrow(355, hy, 405, hy)
    f.box(470, hy, 116, 44, "Linear", WEIGHT, size=15)
    f.text(470, hy + 38, "hidden → vocab_size", size=12, color=MUTED)
    f.arrow(530, hy, 578, hy)
    f.box(632, hy, 100, 44, "softmax", NEUTRAL, size=15)
    f.text(632, hy + 38, "합이 1인 확률로", size=12, color=MUTED)
    f.arrow(684, hy, 712, hy)
    labels = ["likes", "loves", "is", "said", "…"]
    vals = [0.46, 0.21, 0.12, 0.05, 0.16]
    bars(f, 720, 262, 160, 130, labels, vals, highlight=0, ymax=0.5, label_size=12, show_values=True)
    f.text(800, 96, "$p(x_4 \u2223 my, wife, really)$", size=14, color=OUTPUT[2])
    f.text(450, 310, "실제 막대는 vocabulary 전체(이 노트북은 9,242개)만큼 있습니다", size=13, color=MUTED)
    f.save(f"{OUT}/rnn_next_word.svg")


# 6. output shapes -----------------------------------------------------------
def rnn_output_shapes():
    f = Fig(900, 205)
    f.text(450, 26, "$out_t = h_t W_{ho} + b_o$ 의 shape  ($V$: vocab_size)", size=16, weight=700)
    B, Hh, V = 44, 90, 280
    cy = 130
    x = eq_row(f, 40, cy, [
        (Hh, B, "$h_t$", HIDDEN, "$H$", "$B$"), ("op", "×"),
        (V, Hh, "$W_{ho}$", WEIGHT, "$V$", "$H$"), ("op", "+"),
        (70, 16, "", WEIGHT, "$V$", None), ("op", "="),
        (160, B, "$out_t$", OUTPUT, "$V$", "$B$")])
    f.text(40 + 22 + Hh + 8 + 32 + 22 + V + 8 + 32 + 35, cy + 22, "$b_o$", size=14, color=WEIGHT[2])
    f.text(x - 88, cy + 44, "softmax → 각 행이 다음 단어의 분포", size=12, color=MUTED)
    f.save(f"{OUT}/rnn_output_shapes.svg")


# 7. deep RNN ------------------------------------------------------------------
def deep_rnn():
    f = Fig(820, 560)
    f.text(410, 24, "여러 층을 쌓은 RNN: 아래 층의 hidden이 위 층의 input", size=16, weight=700)
    layers = [("1", 430), ("2", 330), ("L", 170)]
    xs = [290, 450, 680]
    ts = ["t-1", "t", "T"]
    for name, y in layers:
        f.text(90, y, f"{name}층" if name != "L" else "$L$층", size=15, color=HIDDEN[2])
        f.arrow(170, y, xs[0] - 46, y, dash="4 4")
        for i, (x, t) in enumerate(zip(xs, ts)):
            f.box(x, y, 88, 48, f"$h_{{{t}}}$", HIDDEN, size=18)
            if i == 0:
                f.arrow(x + 45, y, xs[1] - 46, y)
            elif i == 1:
                f.arrow(x + 45, y, x + 92, y)
                f.text(x + 115, y, "⋯", size=20, color=MUTED)
                f.arrow(x + 138, y, xs[2] - 46, y)
    for x, t in zip(xs, ts):
        f.box(x, 515, 64, 36, f"$x_{{{t}}}$", INPUT, size=17)
        f.arrow(x, 497, x, 456)
        f.arrow(x, 405, x, 356)
        f.text(x, 250, "⋮", size=20, color=MUTED)
        f.line(x, 304, x, 268, color=LINE, dash="4 4")
        f.arrow(x, 232, x, 196, dash="4 4")
        f.box(x, 72, 80, 36, f"$out_{{{t}}}$", OUTPUT, size=16)
        f.arrow(x, 146, x, 92)
    f.text(90, 250, "⋮", size=20, color=MUTED)
    f.text(90, 515, "input", size=14, color=INPUT[2])
    f.text(90, 72, "output", size=14, color=OUTPUT[2])
    f.save(f"{OUT}/deep_rnn.svg")


# 8. teacher forcing ----------------------------------------------------------
def teacher_forcing():
    f = Fig(900, 345)
    f.text(450, 24, "학습: teacher forcing — 예측이 틀려도 다음 입력은 정답 단어", size=16, weight=700)
    inputs = ["<sos>", "my", "wife", "really", "likes"]
    preds = [("i", False), ("wife", True), ("is", False), ("likes", True), ("this", True)]
    targets = ["my", "wife", "really", "likes", "this"]
    xs = [110, 270, 430, 590, 750]
    hy = 180
    f.text(26, 290, "input", size=13, color=INPUT[2], anchor="start")
    f.text(26, hy, "hidden", size=13, color=HIDDEN[2], anchor="start")
    f.text(26, 108, "예측", size=13, color=MUTED, anchor="start")
    f.text(26, 62, "정답", size=13, color=OUTPUT[2], anchor="start")
    for i, x in enumerate(xs):
        f.box(x, 290, 84, 36, inputs[i], INPUT, size=15)
        f.arrow(x, 271, x, hy + 24)
        f.box(x, hy, 64, 44, f"$h_{i + 1}$", HIDDEN, size=18)
        if i:
            f.arrow(xs[i - 1] + 33, hy, x - 34, hy)
        f.arrow(x, hy - 23, x, 126)
        w, ok = preds[i]
        f.box(x - 18, 108, 70, 30, w, NEUTRAL, size=14)
        f.text(x + 30, 108, "✓" if ok else "✗", size=16, color=OUTPUT[0] if ok else ACCENT)
        f.box(x, 62, 76, 32, targets[i], OUTPUT, size=15)
        if i < len(xs) - 1:
            # 정답 단어가 그대로 다음 시점의 input
            f.path(f"M{x + 39},62 H{(x + xs[i + 1]) / 2 - 10} Q{(x + xs[i + 1]) / 2},62 {(x + xs[i + 1]) / 2},72 "
                   f"V280 Q{(x + xs[i + 1]) / 2},290 {(x + xs[i + 1]) / 2 + 10},290 H{xs[i + 1] - 45}",
                   color=OUTPUT[0], sw=1.3, dash="5 4")
    f.text(450, 330, "정답 문장을 이미 알고 있으므로 input / target을 한 칸 밀어 만들고, 모든 시점의 loss를 한 번에 계산",
           size=13, color=MUTED)
    f.save(f"{OUT}/teacher_forcing.svg")


# 9. auto regressive -----------------------------------------------------------
def autoregressive(prompt=None, name="autoregressive"):
    f = Fig(900, 335)
    if prompt:
        title = "생성: prompt를 한 번에 넣은 뒤, 뽑은 단어를 다음 입력으로"
        inputs = ["<sos>", "i", "like", "this", "dress"]
        outs = [None, None, "this", "dress", "."]
    else:
        title = "생성: auto regressive — 모델이 뽑은 단어를 다음 입력으로"
        inputs = ["<sos>", "i", "like", "this", "dress"]
        outs = ["i", "like", "this", "dress", "."]
    f.text(450, 24, title, size=16, weight=700)
    xs = [110, 270, 430, 590, 750]
    hy = 160
    for i, x in enumerate(xs):
        is_prompt = prompt and i < 3
        role = INPUT
        f.box(x, 262, 84, 36, inputs[i], role, size=15)
        f.arrow(x, 243, x, hy + 24)
        f.box(x, hy, 64, 44, f"$h_{i + 1}$", HIDDEN, size=18)
        if i:
            f.arrow(xs[i - 1] + 33, hy, x - 34, hy)
        if outs[i] is not None:
            f.arrow(x, hy - 23, x, 86)
            f.box(x, 68, 76, 32, outs[i], OUTPUT, size=15)
            if i < len(xs) - 1:
                m = (x + xs[i + 1]) / 2
                f.path(f"M{x + 39},68 H{m - 10} Q{m},68 {m},78 V252 Q{m},262 {m + 10},262 H{xs[i + 1] - 45}",
                       color=ACCENT, sw=1.6)
    if prompt:
        f.rect(xs[0] - 52, 238, xs[2] - xs[0] + 104, 48, stroke=INPUT[0], fill="none", r=10, dash="5 4")
        f.text(xs[0] - 50, 300, "prompt: 'i like'", size=13, color=INPUT[2], anchor="start")
        f.text(xs[1], 90, "prompt 구간은 출력을 쓰지 않음", size=13, color=MUTED)
    f.text(450, 324, "출력 단어는 argmax(greedy) 또는 확률분포에서 sampling으로 고릅니다", size=13, color=MUTED)
    f.save(f"{OUT}/{name}.svg")


# 10. cross entropy loss ------------------------------------------------------
def rnn_loss():
    f = Fig(900, 360)
    f.text(450, 24, "정답이 'my'일 때 한 시점의 loss = −log(모델이 정답에 준 확률)", size=16, weight=700)
    labels = ["my", "am", "dress", "…"]
    bars(f, 50, 250, 220, 150, labels, [0.70, 0.05, 0.15, 0.10], highlight=0, ymax=1.0)
    f.text(160, 64, "모델이 예측한 분포", size=14, color=INK, weight=700)
    bars(f, 330, 250, 220, 150, labels, [1.0, 0, 0, 0], highlight=0, ymax=1.0)
    f.text(440, 64, "정답 분포 (one-hot)", size=14, color=INK, weight=700)

    # -log x 곡선
    gx, gy, gw, gh = 640, 250, 220, 160   # 원점 (gx, gy), x: 0~1, y: 0~3
    def P(px, py):
        return gx + px * gw, gy - py / 3.0 * gh
    f.line(gx, gy, gx + gw + 10, gy, color=LINE, sw=1.3)
    f.line(gx, gy, gx, gy - gh - 10, color=LINE, sw=1.3)
    pts = []
    for k in range(1, 101):
        x = 0.05 + 0.95 * k / 100
        pts.append(P(x, -math.log(x)))
    f.path("M" + " L".join(f"{a:.1f},{b:.1f}" for a, b in pts), color=INK, sw=2, arrow=False)
    f.text(gx + gw / 2, 64, "$y$ = −log $x$", size=14, weight=700)
    for p, c in ((0.7, OUTPUT[0]), (0.1, ACCENT)):
        x, y = P(p, -math.log(p))
        f.line(x, gy, x, y, color=c, dash="4 3", sw=1.2)
        f.line(gx, y, x, y, color=c, dash="4 3", sw=1.2)
        f.raw(f'<circle cx="{x}" cy="{y}" r="4.5" fill="{c}"/>')
        f.text(x, gy + 15, f"{p}", size=12, color=c)
        f.text(gx - 8, y, f"{-math.log(p):.2f}", size=12, color=c, anchor="end")
    f.text(gx + gw + 14, gy, "$x$", size=13, anchor="start")
    f.text(gx + gw / 2, gy + 38, "정답에 준 확률", size=12, color=MUTED)

    f.text(450, 316, "loss = −log 0.7 ≈ 0.36   (정답에 0.1만 줬다면 −log 0.1 ≈ 2.30)", size=16,
           color=INK)
    f.text(450, 342, "모든 시점의 loss를 평균내어 gradient descent로 가중치를 갱신합니다 (<pad> 위치 제외)",
           size=13, color=MUTED)
    f.save(f"{OUT}/rnn_loss.svg")


# 11. sanity check: random guess -------------------------------------------------
def random_guess():
    f = Fig(900, 300)
    f.text(450, 24, "학습 전 모델은 '찍기'와 같아야 한다: 초기 loss ≈ log(보기의 수)", size=16, weight=700)
    bars(f, 70, 220, 300, 130, ["①", "②", "③", "④", "⑤"], [0.2] * 5,
         colors=["#ced4da"] * 5, ymax=0.3)
    f.text(220, 64, "5지선다를 찍을 때", size=14, weight=700)
    f.text(220, 266, "loss = −log(1/5) = log 5 ≈ 1.61", size=14, color=INK)

    n = 60
    bars(f, 520, 220, 320, 130, [""] * n, [0.004] * n, colors=["#ced4da"] * n, ymax=0.012,
         show_values=False)
    f.text(680, 64, "학습 전 Language Model", size=14, weight=700)
    f.text(680, 92, "9,242개 단어에 모두 1/9,242", size=13, color=MUTED)
    f.text(680, 266, "loss = log 9,242 ≈ 9.13", size=14, color=INK)
    f.save(f"{OUT}/random_guess.svg")


# 12. greedy decoding vs best sequence --------------------------------------------
def greedy_vs_best():
    f = Fig(860, 390)
    f.text(430, 24, "greedy decoding은 문장 전체의 확률이 가장 높은 답을 놓칠 수 있다", size=16, weight=700)
    G, B = "#e8590c", OUTPUT[0]
    root = (90, 220)
    a, b = (300, 140), (300, 300)
    leaves = {"aa": ((560, 100), 0.9, 0.36, B), "ab": ((560, 180), 0.1, 0.04, None),
              "ba": ((560, 260), 0.48, 0.288, None), "bb": ((560, 340), 0.52, 0.312, G)}
    f.box(*root, 70, 40, "start", NEUTRAL, size=14)
    for node, p, col in ((a, 0.4, B), (b, 0.6, G)):
        f.arrow(root[0] + 36, root[1], node[0] - 30, node[1], color=col, sw=2.4)
        f.text((root[0] + node[0]) / 2 + 4, (root[1] + node[1]) / 2 - 14, f"{p}", size=14, color=col)
    f.box(*a, 54, 40, "a", NEUTRAL, size=18)
    f.box(*b, 54, 40, "b", NEUTRAL, size=18)
    f.text(300, 94, "t = 1", size=13, color=MUTED)
    f.text(560, 64, "t = 2", size=13, color=MUTED)
    for key, (pos, p, joint, col) in leaves.items():
        parent = a if key[0] == "a" else b
        c = col or "#adb5bd"
        f.arrow(parent[0] + 28, parent[1], pos[0] - 30, pos[1], color=c, sw=2.4 if col else 1.5)
        f.text((parent[0] + pos[0]) / 2 + 6, (parent[1] + pos[1]) / 2 - 12, f"{p}", size=13, color=c if col else MUTED)
        f.box(*pos, 54, 38, key, NEUTRAL, size=17)
        f.text(600, pos[1], f"p = {joint}", size=15, color=col or MUTED, anchor="start",
               weight=700 if col else 400)
    f.text(770, 100, "실제 최선", size=14, color=B, weight=700)
    f.text(770, 340, "greedy의 선택", size=14, color=G, weight=700)
    f.text(430, 376, "매 시점 가장 큰 확률(b: 0.6)을 고르면 bb(0.312)에 도달하지만, aa(0.36)가 더 그럴듯한 문장입니다",
           size=13, color=MUTED)
    f.save(f"{OUT}/greedy_vs_best.svg")


if __name__ == "__main__":
    embedding_lookup()
    dependency()
    rnn_unroll()
    rnn_unroll(with_outputs=True, name="rnn_unroll_outputs")
    rnn_step_shapes()
    rnn_next_word()
    rnn_output_shapes()
    deep_rnn()
    teacher_forcing()
    autoregressive()
    autoregressive(prompt=True, name="generation_prompt")
    rnn_loss()
    random_guess()
    greedy_vs_best()
    print("ok")
