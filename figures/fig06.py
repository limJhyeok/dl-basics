"""06_transformer 노트북 그림. 실행: python3 figures/fig06.py && figures/render.sh figures/svg/<name>.svg ..."""
import math
import os
import random

from svg import (ACCENT, GRID, HIDDEN, INK, INPUT, LINE, MUTED, NEUTRAL, OUTPUT, WEIGHT, Fig)
from fig03 import bars, eq_row, mat

OUT = os.path.join(os.path.dirname(__file__), "svg")
os.makedirs(OUT, exist_ok=True)

# Transformer 블록 색 (원 논문 그림의 색 구분을 따름)
ATTN = INPUT                                   # attention: 주황
FFN = HIDDEN                                   # feed forward: 파랑
NORM = ("#d4a72c", "#fff9db", "#7c5e10")       # add & norm: 노랑
EMB = ("#d6336c", "#fff0f6", "#a61e4d")        # embedding: 분홍
HEADS = [HIDDEN, INPUT, OUTPUT, WEIGHT]        # head별 색


def save(f, name):
    f.save(f"{OUT}/{name}.svg")


def label2(f, cx, cy, l1, l2, color, size=13):
    f.text(cx, cy - 9, l1, size=size, color=color)
    f.text(cx, cy + 9, l2, size=size, color=color)


# ---------------------------------------------------------------------------
# Transformer 구조
# ---------------------------------------------------------------------------
BW = 160        # 블록 안 상자 폭
RX = 100        # residual 선의 x 오프셋


def stack(f, cx, b, layers, side=-1):
    """layers(아래→위): ("self", 이름1, 이름2) / ("cross",) / ("ffn",)
    b: 첫 sublayer의 분기점 y. 반환: (마지막 흐름 y, cross attention K/V 입구 좌표)"""
    kv_entry = None
    for kind in layers:
        k = kind[0]
        h = 50
        gap = 30 if k == "cross" else (26 if k == "self" else 16)
        top = b - gap - h
        cy = top + h / 2
        # sublayer 상자
        if k == "ffn":
            f.box(cx, cy, BW, h, "Feed Forward", FFN, size=14)
            f.arrow(cx, b, cx, b - gap + 2)
        else:
            role = ATTN
            f.rect(cx - BW / 2, top, BW, h, stroke=role[0], fill=role[1], r=8, sw=1.8)
            if k == "self":
                label2(f, cx, cy, kind[1], kind[2], role[2])
                f.line(cx - 45, b, cx + 45, b)
                for dx, q in ((-45, "Q"), (0, "K"), (45, "V")):
                    f.arrow(cx + dx, b, cx + dx, b - gap + 2)
                    f.text(cx + dx + 10, b - 7, q, size=11, color=MUTED)
            else:
                label2(f, cx, cy, "Multi-Head", "Attention", role[2])
                f.line(cx, b, cx + 40, b)
                f.arrow(cx + 40, b, cx + 40, b - gap + 2)
                f.text(cx + 50, b - 8, "Q", size=11, color=MUTED)
                kv_entry = (cx - 40, b - 10)
                f.arrow(cx - 40, b - 10, cx - 40, b - gap + 2)
                f.text(cx - 56, b - 22, "K, V", size=11, color=MUTED, anchor="end")
        # add & norm
        ntop = top - 16 - 26
        ncy = ntop + 13
        f.arrow(cx, top, cx, ntop + 26 + 2)
        f.box(cx, ncy, BW, 26, "Add & Norm", NORM, size=13)
        # residual: cross attention은 K,V 선과 겹치지 않게 오른쪽으로
        s = 1 if k == "cross" else -1
        rx = cx + s * RX
        f.path(f"M{cx},{b} H{rx} V{ncy} H{cx + s * BW / 2 + 2}", sw=1.4)
        b = ntop - 18
        f.line(cx, ntop, cx, b)
    return b, kv_entry


def pe_join(f, cx, y, side):
    """임베딩 위의 ⊕ 와 positional encoding 기호. side=-1이면 왼쪽에 라벨"""
    f.raw(f'<circle cx="{cx}" cy="{y}" r="11" fill="#fff" stroke="{LINE}" stroke-width="1.6"/>')
    f.line(cx - 6, y, cx + 6, y)
    f.line(cx, y - 6, cx, y + 6)
    sx = cx + side * 42
    f.raw(f'<circle cx="{sx}" cy="{y}" r="14" fill="#fff" stroke="{LINE}" stroke-width="1.4"/>')
    pts = " ".join(f"{sx - 9 + 18 * t / 20:.1f},{y - 6 * math.sin(2 * math.pi * t / 20):.1f}" for t in range(21))
    f.raw(f'<polyline points="{pts}" fill="none" stroke="{LINE}" stroke-width="1.4"/>')
    f.line(sx - side * 14, y, cx + side * 11, y)
    f.text(sx + side * 22, y - 9, "Positional", size=12, color=MUTED, anchor="end" if side < 0 else "start")
    f.text(sx + side * 22, y + 9, "Encoding", size=12, color=MUTED, anchor="end" if side < 0 else "start")


def column(f, cx, base, label, emb_label, layers, side, shapes=None):
    """base: 맨 아래 입력 텍스트 y. 블록 테두리, N× 표시 포함"""
    f.text(cx, base, label, size=13, color=MUTED)
    ey = base - 42
    f.arrow(cx, base - 12, cx, ey + 19)
    f.box(cx, ey, BW - 20, 38, emb_label, EMB, size=14)
    py = ey - 58
    f.arrow(cx, ey - 19, cx, py + 12)
    pe_join(f, cx, py, side)
    b0 = py - 45
    f.line(cx, py - 11, cx, b0)
    top, kv = stack(f, cx, b0, layers)
    # 블록 테두리
    f.raw(f'<rect x="{cx - 122}" y="{top + 8}" width="244" height="{b0 + 14 - top - 8}" rx="12" '
          f'fill="none" stroke="{GRID}" stroke-width="2"/>')
    nx = cx + side * 140
    f.text(nx, (top + b0) / 2, "N×", size=16, color=INK, anchor="end" if side < 0 else "start")
    if shapes:
        a, b2 = shapes
        an = "start" if side < 0 else "end"
        f.text(cx - side * (len(label) * 3.6 + 14), base, a, size=12, color=INPUT[2], anchor=an)
        f.text(cx - side * 14, ey - 38, b2, size=12, color=INPUT[2], anchor=an)
    return top, kv


def transformer(name, part="both", shapes=False):
    if part == "both":
        f = Fig(860, 790)
        ex, dx, base = 250, 600, 770
    elif part == "enc":
        f = Fig(640, 560)
        ex, base = 230, 540
    else:
        f = Fig(720, 790)
        dx, base = 430, 770
    enc_top = kv = None
    if part in ("both", "enc"):
        sh = ("x: (batch, src_len)", "(batch, src_len, emb_dim)") if shapes else None
        enc_top, _ = column(f, ex, base, "Inputs", "Input Embedding",
                            [("self", "Multi-Head", "Attention"), ("ffn",)], -1, sh)
        if part == "enc":
            f.arrow(ex, enc_top + 8, ex, enc_top - 30)
            f.text(ex, enc_top - 44, "enc_out", size=14, color=INK, weight=700)
            if shapes:
                f.text(ex + 14, enc_top - 12, "(batch, src_len, emb_dim)", size=12, color=INPUT[2], anchor="start")
            f.text(320, 24, "Transformer Encoder", size=16, weight=700)
    if part in ("both", "dec"):
        sh = ("y: (batch, tgt_len)", "(batch, tgt_len, emb_dim)") if shapes else None
        dec_top, kv = column(f, dx, base, "Outputs (shifted right)", "Output Embedding",
                             [("self", "Masked", "Multi-Head Attention"), ("cross",), ("ffn",)], 1, sh)
        ly = dec_top - 30
        f.arrow(dx, dec_top + 8, dx, ly + 16)
        f.box(dx, ly, BW - 40, 30, "Linear", WEIGHT, size=14)
        sy = ly - 56
        f.arrow(dx, ly - 15, dx, sy + 16)
        f.box(dx, sy, BW - 40, 30, "Softmax", OUTPUT, size=14)
        f.arrow(dx, sy - 15, dx, sy - 40)
        f.text(dx, sy - 52, "Output Probabilities", size=13, color=MUTED)
        if shapes:
            f.text(dx + 66, ly, "logits: (batch, tgt_len, vocab_size)", size=12, color=INPUT[2], anchor="start")
        # encoder 출력 → cross attention K, V
        kx, ky = kv
        if part == "both":
            ry = enc_top - 20
            f.line(ex, enc_top + 8, ex, ry)
            f.path(f"M{ex},{ry} H{dx - 160} V{ky} H{kx}", arrow=False, color=LINE, sw=1.6)
            f.text(ex, ry - 14, "enc_out", size=12, color=MUTED)
            f.text(430, 22, "Transformer 구조", size=17, weight=700)
            f.text(430, 46, "Vaswani et al.(2017) Figure 1을 다시 그림", size=12, color=MUTED)
        else:
            f.path(f"M{dx - 260},{ky} H{kx}", arrow=False, color=ACCENT, sw=1.8)
            f.text(dx - 262, ky - 14, "enc_out", size=13, color=ACCENT, anchor="start", weight=700)
            f.text(dx - 262, ky + 16, "(batch, src_len, emb_dim)" if shapes else "", size=12,
                   color=INPUT[2], anchor="start")
            f.text(360, 22, "Transformer Decoder", size=16, weight=700)
    save(f, name)


# ---------------------------------------------------------------------------
# 검색 비유
# ---------------------------------------------------------------------------
def search_box(f, x, y, w, text):
    f.rect(x, y - 21, w, 42, stroke="#ced4da", fill="#ffffff", r=21, sw=1.6)
    f.raw(f'<circle cx="{x + 24}" cy="{y - 3}" r="7" fill="none" stroke="{MUTED}" stroke-width="2"/>')
    f.line(x + 29, y + 2, x + 35, y + 8, color=MUTED, sw=2.2)
    f.text(x + 48, y, text, size=16, anchor="start")


def search_query_meaning():
    f = Fig(780, 170)
    search_box(f, 40, 50, 330, "Attention 한국어 뜻")
    f.arrow(380, 50, 430, 50)
    words = ["주목", "주의", "관심", "차려 자세"]
    x = 445
    for w in words:
        ww = 34 + 15 * len(w)
        f.box(x + ww / 2, 50, ww, 34, w, NEUTRAL, size=15)
        x += ww + 10
    f.text(390, 110, "같은 단어도 문장·문맥에 따라 알맞은 번역이 다릅니다.", size=15)
    f.text(390, 138, "→ 번역할 때마다 후보 중 지금 문장에 가장 잘 맞는 것을 골라야 함", size=14, color=MUTED)
    save(f, "search_query_meaning")


def search_query_relation():
    f = Fig(780, 150)
    search_box(f, 40, 50, 360, "Attention과 is 사이의 관계")
    f.arrow(410, 50, 460, 50)
    f.text(475, 40, "같은 문장 안의 단어끼리 비교", size=15, anchor="start")
    f.text(475, 64, "= self attention", size=15, anchor="start", color=INPUT[2], weight=700)
    f.text(390, 120, "번역할 단어(target)가 아니라, 입력 문장(source) 안의 단어들끼리 관계를 묻습니다.",
           size=13, color=MUTED)
    save(f, "search_query_relation")


def softmax(xs):
    m = max(xs)
    e = [math.exp(x - m) for x in xs]
    s = sum(e)
    return [v / s for v in e]


def attention_as_search():
    f = Fig(1000, 370)
    f.text(500, 24, "Attention = Query와 Key의 유사도로 Value를 가중 평균", size=17, weight=700)
    keys = ["Attention 한국어로 번역", "Attention 뜻", "Attention 노래", "NewJeans"]
    scores = [3.1, 2.6, 1.2, -0.5]
    w = softmax(scores)
    ys = [120, 175, 230, 285]
    heads = [(110, "Query"), (345, "Key"), (500, "유사도 q·k"), (612, "softmax 가중치"), (790, "Value"),
             (925, "출력")]
    for x, t in heads:
        f.text(x, 76, t, size=14, color=MUTED, weight=700)
    f.box(110, 202, 170, 44, "Attention 한국어 뜻", ATTN, size=14)
    for i, y in enumerate(ys):
        f.path(f"M196,202 C230,202 225,{y} 248,{y}", sw=1.2)
        f.box(345, y, 190, 38, keys[i], HIDDEN, size=13)
        f.text(500, y, f"{scores[i]:.1f}", size=15)
        bw = 110 * w[i]
        f.rect(560, y - 11, bw, 22, stroke=OUTPUT[0], fill=OUTPUT[0], r=3, sw=1)
        f.text(560 + bw + 8, y, f"{w[i]:.2f}", size=13, color=OUTPUT[2], anchor="start")
        f.box(790, y, 110, 38, f"웹페이지 {i + 1}", NEUTRAL, size=13)
        f.text(790 - 70, y, "×", size=14, color=MUTED)
        f.path(f"M846,{y} C875,{y} 860,202 880,202", sw=1.2)
    f.box(925, 202, 80, 54, "가중합", OUTPUT, size=15)
    f.text(500, 332, f"출력 = {w[0]:.2f}·웹페이지1 + {w[1]:.2f}·웹페이지2 + {w[2]:.2f}·웹페이지3 + "
                     f"{w[3]:.2f}·웹페이지4", size=14)
    f.text(500, 356, "검색 비유는 설명을 위한 것일 뿐, 실제 검색엔진의 동작 방식과는 다릅니다", size=12, color=MUTED)
    save(f, "attention_as_search")


def multi_head_as_search():
    f = Fig(960, 340)
    f.text(470, 24, "Multi-Head Attention: 서로 다른 관점(projection)으로 여러 번 attention 후 합치기",
           size=16, weight=700)
    f.box(80, 190, 90, 50, "$Q, K, V$", NEUTRAL, size=16)
    rows = [(100, "1", "예: 문법 관계"), (175, "2", "예: 지시 관계"), (280, "h", "")]
    for y, i, note in rows:
        f.path(f"M126,190 C160,190 150,{y} 186,{y}", sw=1.3)
        f.box(255, y, 130, 40, f"$W_{i}^Q, W_{i}^K, W_{i}^V$", WEIGHT, size=13)
        f.arrow(321, y, 356, y)
        f.box(425, y, 130, 40, "Attention", ATTN, size=14)
        f.arrow(491, y, 526, y)
        f.box(575, y, 90, 36, f"$head_{i}$", HEADS[0] if i == "1" else HEADS[1] if i == "2" else HEADS[2], size=15)
        f.text(425, y + 30, note, size=12, color=MUTED)
        f.arrow(621, y, 676, 190 + (y - 190) * 0.4)
    f.text(425, 228, "⋮", size=20, color=MUTED)
    f.text(575, 228, "⋮", size=20, color=MUTED)
    # concat
    for k, c in enumerate([HEADS[0], HEADS[1], HEADS[2]]):
        f.rect(680 + 24 * k, 150, 24, 80, stroke=c[0], fill=c[1], r=2, sw=1.4)
    f.text(716, 136, "Concat", size=13, color=MUTED)
    f.arrow(756, 190, 790, 190)
    f.box(830, 190, 70, 40, "$W^O$", WEIGHT, size=16)
    f.arrow(866, 190, 900, 190)
    f.text(912, 190, "출력", size=14, anchor="start")
    save(f, "multi_head_as_search")


def mha_head_shapes():
    f = Fig(1000, 380)
    f.text(500, 24, "head 하나의 계산과 shape  (batch 생략, $D$: emb_dim, $h$: head 수, $d_k = D/h$)",
           size=16, weight=700)
    S, D, Dk = 54, 108, 36
    ys = [95, 175, 255]
    names = [("Q", "W_i^Q", "Q_i"), ("K", "W_i^K", "K_i"), ("V", "W_i^V", "V_i")]
    for y, (a, w, b) in zip(ys, names):
        mat(f, 70, y - S / 2, D, S, f"${a}$", NEUTRAL, top="$D$" if y == ys[0] else None, left="$seq$")
        f.arrow(186, y, 246, y)
        f.text(216, y - 13, f"${w}$", size=13, color=WEIGHT[2])
        mat(f, 256, y - S / 2, Dk, S, f"${b}$", HEADS[0], top="$d_k$" if y == ys[0] else None)
    # score
    f.path(f"M300,{ys[0]} H330 V{(ys[0] + ys[1]) / 2} H350", sw=1.4)
    f.path(f"M300,{ys[1]} H330 V{(ys[0] + ys[1]) / 2}", arrow=False, sw=1.4)
    mat(f, 360, (ys[0] + ys[1]) / 2 - S / 2, S, S, "", ATTN, top="$seq$", left="")
    f.text(360 + S / 2, (ys[0] + ys[1]) / 2 + S / 2 + 18, "$Q_i K_i^T / \u221ad_k$", size=13, color=ATTN[2])
    f.arrow(422, (ys[0] + ys[1]) / 2, 480, (ys[0] + ys[1]) / 2)
    f.text(451, (ys[0] + ys[1]) / 2 - 13, "softmax", size=12, color=MUTED)
    my = (ys[0] + ys[1]) / 2
    mat(f, 490, my - S / 2, S, S, "", OUTPUT, top="$seq$")
    f.text(490 + S / 2, my + S / 2 + 18, "가중치", size=12, color=OUTPUT[2])
    # × V_i
    f.path(f"M300,{ys[2]} H570 V{my + 14} H595", sw=1.4)
    f.arrow(552, my, 595, my)
    f.text(575, my - 13, "×", size=14, color=MUTED)
    mat(f, 605, my - S / 2, Dk, S, "", HEADS[0], top="$d_k$")
    f.text(605 + Dk / 2, my + S / 2 + 18, "$head_i$", size=14, color=HEADS[0][2])
    # 반복 표시
    f.rect(240, 52, 420, 270, stroke=MUTED, fill="none", r=12, sw=1.2, dash="6 5")
    f.text(450, 342, "head마다 반복 ($i = 1, \u2026, h$)", size=13, color=MUTED)
    # concat → W^O
    f.arrow(650, my, 700, my)
    f.text(675, my - 13, "concat", size=12, color=MUTED)
    for k in range(3):
        f.rect(710 + Dk * k, my - S / 2, Dk, S, stroke=HEADS[k][0], fill=HEADS[k][1], r=2, sw=1.4)
    f.text(710 + 1.5 * Dk, my - S / 2 - 12, "$D = h \u00b7 d_k$", size=12, color=MUTED)
    f.arrow(822, my, 868, my)
    f.text(845, my - 13, "$W^O$", size=13, color=WEIGHT[2])
    mat(f, 878, my - S / 2, D - 20, S, "출력", NEUTRAL, top="$D$")
    save(f, "mha_head_shapes")


def cards(f, x, y, w, h, n=4, off=10, label=""):
    """head 4개를 겹친 카드로 (뒤에서 앞으로)"""
    for k in reversed(range(n)):
        c = HEADS[k]
        f.rect(x + off * k, y - off * k, w, h, stroke=c[0], fill=c[1], r=2, sw=1.4)
    if label:
        f.text(x + w / 2, y + h / 2, label, size=13)


def stripes(f, x, y, w, h, n=4):
    for k in range(n):
        c = HEADS[k]
        f.rect(x + w / n * k, y, w / n, h, stroke=c[0], fill=c[1], r=2, sw=1.4)


def mha_vectorized_shapes():
    f = Fig(1000, 420)
    f.text(500, 24, "Vectorized Multi-Head Attention: head를 차원 하나로 묶어 한 번에 행렬 곱", size=16, weight=700)
    S = 56
    # 1행
    y1 = 90
    f.text(30, y1 + S / 2, "$Q$", size=16, anchor="start")
    mat(f, 70, y1, 120, S, "", NEUTRAL)
    f.text(130, y1 + S + 18, "(B, seq, D)", size=12, color=MUTED)
    f.arrow(196, y1 + S / 2, 250, y1 + S / 2)
    f.text(223, y1 + S / 2 - 13, "$W_Q$", size=13, color=WEIGHT[2])
    stripes(f, 258, y1, 120, S)
    f.text(318, y1 + S + 18, "(B, seq, D)", size=12, color=MUTED)
    f.text(318, y1 + S + 36, "D를 h개 구간으로 보면 각 구간이 head 하나", size=11, color=MUTED)
    f.arrow(386, y1 + S / 2, 470, y1 + S / 2)
    f.text(428, y1 + S / 2 - 30, "view", size=12, color=MUTED)
    f.text(428, y1 + S / 2 - 14, "transpose(1, 2)", size=12, color=MUTED)
    cards(f, 480, y1 + 14, 30, S)
    f.text(530, y1 + S + 32, "(B, h, seq, $d_k$)", size=12, color=MUTED)
    f.text(640, y1 + S / 2, "K, V도 같은 방법으로", size=13, color=MUTED, anchor="start")
    f.line(30, 225, 970, 225, color=GRID, sw=1.2)
    # 2행
    y2 = 280
    cards(f, 40, y2 + 14, 30, S, label="")
    f.text(70, y2 - 34, "$Q$", size=14)
    f.text(118, y2 + 46, "×", size=16, color=MUTED)
    cards(f, 140, y2 + 14, S, 30)
    f.text(190, y2 - 34, "$K^T$", size=14)
    f.arrow(240, y2 + 40, 290, y2 + 40)
    cards(f, 300, y2 + 14, S, S)
    f.text(345, y2 - 34, "(B, h, seq, seq)", size=12, color=MUTED)
    f.text(345, y2 + 98, "softmax", size=12, color=MUTED)
    f.text(395, y2 + 46, "×", size=16, color=MUTED)
    cards(f, 415, y2 + 14, 30, S)
    f.text(450, y2 - 34, "$V$", size=14)
    f.arrow(490, y2 + 40, 540, y2 + 40)
    cards(f, 550, y2 + 14, 30, S)
    f.text(585, y2 - 34, "(B, h, seq, $d_k$)", size=12, color=MUTED)
    f.arrow(625, y2 + 40, 715, y2 + 40)
    f.text(670, y2 + 18, "transpose", size=12, color=MUTED)
    f.text(670, y2 + 62, "view (concat)", size=12, color=MUTED)
    stripes(f, 725, y2 + 12, 120, S)
    f.text(785, y2 - 4, "(B, seq, D)", size=12, color=MUTED)
    f.arrow(851, y2 + 40, 895, y2 + 40)
    f.text(873, y2 + 26, "$W_O$", size=13, color=WEIGHT[2])
    f.text(905, y2 + 40, "출력", size=14, anchor="start")
    f.text(500, 405, "반복문 없이 모든 head의 유사도·가중합을 행렬 곱 한 번(batch 차원 h)으로 계산합니다",
           size=13, color=MUTED)
    save(f, "mha_vectorized_shapes")


# ---------------------------------------------------------------------------
# Masked attention
# ---------------------------------------------------------------------------
TOK = ["<sos>", "어텐션만", "있으면", "됨"]


def decoder_peeking():
    f = Fig(820, 290)
    f.text(410, 24, "mask 없이 decoder self attention을 하면: 맞혀야 할 정답을 미리 본다", size=16, weight=700)
    xs = [140, 300, 460, 620]
    f.box(xs[0], 90, 110, 38, "<sos> 자리", ATTN, size=14)
    f.text(xs[0] + 70, 90, "다음 단어 '어텐션만'을 예측해야 함", size=13, color=MUTED, anchor="start")
    for i, (x, t) in enumerate(zip(xs, TOK)):
        f.box(x, 220, 100, 38, t, NEUTRAL, size=15)
        ok = i == 0
        c = OUTPUT[0] if ok else ACCENT
        f.path(f"M{x},{200} L{xs[0]},{110}", color=c, sw=2 if ok else 1.6, dash=None if ok else "6 4")
    f.text(700, 160, "미래 단어(정답)", size=13, color=ACCENT, anchor="start")
    f.text(700, 178, "까지 참고 → 컨닝", size=13, color=ACCENT, anchor="start")
    f.text(410, 268, "학습 때 target 문장 전체를 한 번에 넣기 때문에 생기는 문제", size=13, color=MUTED)
    save(f, "decoder_peeking")


def rnn_decoder_sequential():
    f = Fig(860, 320)
    f.text(430, 24, "RNN decoder: 이전 시점이 끝나야 다음 시점을 계산할 수 있다", size=16, weight=700)
    f.box(90, 170, 120, 54, "context", NEUTRAL, size=15)
    xs = [260, 440, 620, 800]
    ins = ["<sos>", "어텐션만", "있으면", None]
    outs = ["어텐션만", "있으면", "됨", None]
    f.arrow(152, 170, xs[0] - 34, 170)
    for i, x in enumerate(xs[:3]):
        f.box(x, 170, 64, 46, f"$h_{i + 1}$", HIDDEN, size=18)
        f.box(x, 272, 96, 34, ins[i], INPUT, size=14)
        f.arrow(x, 254, x, 194)
        f.arrow(x, 146, x, 92)
        f.box(x, 74, 96, 32, outs[i], OUTPUT, size=14)
        nxt = xs[i + 1]
        f.arrow(x + 33, 170, nxt - 36 if i < 2 else nxt - 30, 170)
        if i < 2:
            m = (x + nxt) / 2
            f.path(f"M{x + 49},74 H{m - 10} Q{m},74 {m},84 V262 Q{m},272 {m + 10},272 H{nxt - 49}",
                   color=ACCENT, sw=1.5)
    f.text(xs[3] - 10, 170, "⋯", size=22, color=MUTED)
    save(f, "rnn_decoder_sequential")


def decoder_prefix_inputs():
    f = Fig(860, 300)
    f.text(430, 24, "RNN처럼 하려고 입력을 잘라 넣으면: 한 문장에 decoder를 여러 번 돌려야 한다", size=16,
           weight=700)
    nxt = ["어텐션만", "있으면", "됨", "<eos>"]
    for k in range(4):
        y = 80 + 52 * k
        f.text(40, y, f"{k + 1}번째 실행", size=13, color=MUTED, anchor="start")
        for j in range(k + 1):
            f.box(170 + 96 * j, y, 88, 34, TOK[j], INPUT, size=14)
        f.arrow(170 + 96 * 3 + 50, y, 590, y, color=GRID)
        f.box(640, y, 90, 34, "Decoder", NEUTRAL, size=13)
        f.arrow(686, y, 716, y)
        f.box(770, y, 88, 34, nxt[k], OUTPUT, size=14)
    f.text(430, 290, "매 실행이 서로 다른 입력이라 병렬로 묶을 수 없고, 같은 앞부분을 여러 번 다시 계산합니다",
           size=13, color=MUTED)
    save(f, "decoder_prefix_inputs")


def grid(f, x, y, vals, cell=46, fmt=None, fills=None, colors=None, rows=None, cols=None, title=""):
    n = len(vals)
    for i in range(n):
        for j in range(n):
            fill = fills[i][j] if fills else "#ffffff"
            f.rect(x + cell * j, y + cell * i, cell, cell, stroke=GRID, fill=fill, r=0, sw=1)
            v = vals[i][j]
            s = fmt(v) if fmt else str(v)
            f.text(x + cell * j + cell / 2, y + cell * i + cell / 2, s, size=13,
                   color=colors[i][j] if colors else INK)
    if rows:
        for i, t in enumerate(rows):
            f.text(x - 8, y + cell * i + cell / 2, t, size=12, color=MUTED, anchor="end")
    if cols:
        for j, t in enumerate(cols):
            f.text(x + cell * j + cell / 2, y - 12, t, size=11, color=MUTED)
    if title:
        f.text(x + cell * n / 2, y + cell * n + 24, title, size=14, weight=700)


def causal_mask():
    f = Fig(1100, 330)
    f.text(550, 24, "causal mask: softmax 전에 미래 위치를 −∞로 → 가중치 0", size=17, weight=700)
    rnd = random.Random(7)
    n = 4
    s = [[round(rnd.gauss(0, 1.2), 1) for _ in range(n)] for _ in range(n)]
    lower = [[1 if j <= i else 0 for j in range(n)] for i in range(n)]
    masked = [[s[i][j] if lower[i][j] else None for j in range(n)] for i in range(n)]
    p = []
    for i in range(n):
        row = softmax([s[i][j] for j in range(i + 1)])
        p.append(row + [0.0] * (n - i - 1))
    short = ["<sos>", "어텐션만", "있으면", "됨"]
    y0, c = 90, 44
    xs = [95, 355, 605, 865]
    grid(f, xs[0], y0, s, c, fmt=lambda v: f"{v:.1f}", rows=short, cols=short, title="유사도 $QK^T/\u221ad_k$")
    grid(f, xs[1], y0, lower, c, fills=[[HIDDEN[1] if v else "#f1f3f5" for v in r] for r in lower],
         colors=[[HIDDEN[2] if v else MUTED for v in r] for r in lower], cols=short, title="mask (하삼각)")
    grid(f, xs[2], y0, masked, c, fmt=lambda v: "−∞" if v is None else f"{v:.1f}",
         colors=[[ACCENT if v is None else INK for v in r] for r in masked], cols=short, title="masked_fill")
    grid(f, xs[3], y0, p, c, fmt=lambda v: f"{v:.2f}" if v else "0",
         fills=[[OUTPUT[1] if lower[i][j] else "#f1f3f5" for j in range(n)] for i in range(n)],
         colors=[[OUTPUT[2] if lower[i][j] else MUTED for j in range(n)] for i in range(n)],
         cols=short, title="softmax (각 행의 합 = 1)")
    for a, b, t in ((xs[0] + 4 * c, xs[1], "+"), (xs[1] + 4 * c, xs[2], "→"), (xs[2] + 4 * c, xs[3], "→")):
        f.text((a + b) / 2 - 6, y0 + 2 * c, t if t != "+" else "", size=22, color=MUTED)
    f.text((xs[0] + 4 * c + xs[1]) / 2 - 6, y0 + 2 * c, "&", size=18, color=MUTED)
    f.text(550, 312, "행 = query 위치, 열 = key 위치. 각 위치는 자신과 그 이전 token만 봅니다.", size=13, color=MUTED)
    save(f, "causal_mask")


# ---------------------------------------------------------------------------
# Positional encoding
# ---------------------------------------------------------------------------
def pe_count():
    f = Fig(760, 330)
    f.text(380, 24, "Count: 위치 번호를 그대로 PE로 쓰면 긴 문장에서 값이 끝없이 커진다", size=16, weight=700)
    x0, y0, w, h = 90, 270, 600, 200
    f.line(x0, y0, x0 + w + 10, y0)
    f.line(x0, y0, x0, y0 - h - 10)
    f.line(x0, y0, x0 + w, y0 - h, color=INK, sw=2)
    for pos, lab in ((0, "0"), (100, "100"), (500, "500"), (999, "999")):
        px, py = x0 + w * pos / 1000, y0 - h * pos / 1000
        f.raw(f'<circle cx="{px}" cy="{py}" r="4" fill="{INPUT[0]}"/>')
        f.text(px, y0 + 16, lab, size=12, color=MUTED)
        f.text(px - 10, py - 14, f"PE = {lab}", size=12, color=INPUT[2], anchor="end")
    f.text(x0 + w / 2, y0 + 40, "위치 pos (길이 1,000인 문장)", size=13, color=MUTED)
    f.text(x0 - 12, y0 - h, "PE", size=13, color=MUTED, anchor="end")
    f.rect(x0 + 2, y0 - 6, w, 5, stroke="none", fill=HIDDEN[0], r=0, sw=0)
    f.text(x0 + 330, y0 - 20, "단어 embedding 값의 범위(대략 −1 ~ 1)", size=12, color=HIDDEN[2], anchor="start")
    save(f, "pe_count")


def table(f, x, y, cw, rh, header, rows, rowlabels, highlight_row=None, collabels=None):
    for j, t in enumerate(header):
        f.rect(x + cw * j, y, cw, rh, stroke=LINE, fill="#f8f9fa", r=0, sw=1.2)
        f.text(x + cw * j + cw / 2, y + rh / 2, t, size=15)
    f.text(x - 14, y + rh / 2, "sequence", size=13, color=MUTED, anchor="end")
    for i, r in enumerate(rows):
        yy = y + rh * (i + 1) + 16
        for j, v in enumerate(r):
            hl = highlight_row == i
            if v == "":
                continue
            f.rect(x + cw * j, yy, cw, rh, stroke=ACCENT if hl else LINE, fill="#fff5f5" if hl else "#ffffff",
                   r=0, sw=1.2)
            f.text(x + cw * j + cw / 2, yy + rh / 2, v, size=15, color=ACCENT if hl else INK)
        f.text(x - 14, yy + rh / 2, rowlabels[i], size=13, color=MUTED, anchor="end")
    if collabels:
        yy = y + rh * (len(rows) + 1) + 16
        for j, t in enumerate(collabels):
            f.text(x + cw * j + cw / 2, yy + 14, t, size=12, color=MUTED)


def pe_binary():
    f = Fig(640, 230)
    f.text(320, 24, "Binary indexing: 위치를 2진수 벡터로", size=16, weight=700)
    table(f, 140, 50, 110, 36, ["i", "am", "your", "father"],
          [["0", "0", "1", "1"], ["0", "1", "0", "1"]], ["$2^1$ 자리", "$2^0$ 자리"],
          collabels=["seq[0]", "seq[1]", "seq[2]", "seq[3]"])
    save(f, "pe_binary")


def pe_binary_overflow():
    f = Fig(720, 280)
    f.text(360, 24, "token이 하나만 늘어도 차원이 부족해진다", size=16, weight=700)
    table(f, 130, 50, 105, 36, ["i", "am", "your", "father", "luke"],
          [["", "", "", "", "1"], ["0", "0", "1", "1", "0"], ["0", "1", "0", "1", "0"]],
          ["$2^2$ 자리", "$2^1$ 자리", "$2^0$ 자리"], highlight_row=0,
          collabels=["seq[0]", "seq[1]", "seq[2]", "seq[3]", "seq[4]"])
    f.text(130 + 105 * 4.5, 254, "4 = 100₍₂₎ → 차원을 늘려 모든 벡터를 다시 만들어야 함", size=13, color=ACCENT,
           anchor="end")
    save(f, "pe_binary_overflow")


def color_div(v):
    """−1(파랑) ~ 0(흰색) ~ 1(빨강)"""
    if v >= 0:
        a, b = (255, 255, 255), (201, 42, 42)
    else:
        a, b, v = (255, 255, 255), (28, 126, 214), -v
    return "#%02x%02x%02x" % tuple(round(a[k] + (b[k] - a[k]) * v) for k in range(3))


def pe_matrix():
    f = Fig(860, 400)
    f.text(410, 24, "PE 행렬: 위치(행)마다 $d$차원 벡터 하나  (sin만 쓴 단순화 버전, $n$ = 10000)", size=16,
           weight=700)
    P, d, n = 40, 64, 10000
    cw, ch = 6, 7
    x0, y0 = 300, 70
    for i in range(P):
        for j in range(d):
            v = math.sin(i / n ** (j / d))
            f.rect(x0 + j * cw, y0 + i * ch, cw, ch, stroke="none", fill=color_div(v), r=0, sw=0)
    W, H = d * cw, P * ch
    f.rect(x0, y0, W, H, stroke=LINE, fill="none", r=0, sw=1)
    ri, cj = 24, 22
    f.rect(x0 - 2, y0 + ri * ch - 2, W + 4, ch + 4, stroke=HIDDEN[0], fill="none", r=2, sw=2.4)
    f.rect(x0 + cj * cw - 2, y0 - 2, cw + 4, H + 4, stroke=ACCENT, fill="none", r=2, sw=2.4)
    f.text(x0 + cj * cw + 3, y0 - 16, "차원 $j$", size=13, color=ACCENT)
    f.text(x0 - 10, y0 + ri * ch + 3, "위치 $i$", size=13, color=HIDDEN[2], anchor="end")
    f.text(x0 + W + 10, y0 + ri * ch + 3, "← 위치 $i$의 PE 벡터", size=13, color=HIDDEN[2], anchor="start")
    f.text(x0 + cj * cw + 18, y0 + ri * ch - 18, "$PE(i, j)$", size=13, color=INK, anchor="start")
    f.text(x0 - 10, y0 + 4, "pos 0", size=12, color=MUTED, anchor="end")
    f.text(x0 - 10, y0 + H - 4, f"pos {P - 1}", size=12, color=MUTED, anchor="end")
    f.text(x0 + W / 2, y0 + H + 18, f"차원 0 → {d - 1}", size=12, color=MUTED)
    f.text(120, 150, "sequence", size=15, color=INK)
    f.arrow(120, 165, 120, 205)
    f.text(120, 222, "PE", size=15, color=INK, weight=700)
    # 색 막대
    for k in range(41):
        v = -1 + k / 20
        f.rect(x0 + W / 2 - 100 + 5 * k, y0 + H + 42, 5, 10, stroke="none", fill=color_div(v), r=0, sw=0)
    f.text(x0 + W / 2 - 108, y0 + H + 47, "−1", size=11, color=MUTED, anchor="end")
    f.text(x0 + W / 2 + 112, y0 + H + 47, "1", size=11, color=MUTED, anchor="start")
    save(f, "pe_matrix")


def pe_row_vector():
    f = Fig(900, 170)
    d, n = 64, 10000
    f.text(450, 24, f"위치 1('am')의 PE 벡터  ($d$ = {d}, $n$ = {n:,})", size=16, weight=700)
    cells = [("$sin(1/n^{0/d})$", 0), ("$sin(1/n^{1/d})$", 1), ("$sin(1/n^{2/d})$", 2), ("⋯", None),
             ("$sin(1/n^{(d-1)/d})$", d - 1)]
    x = 60
    ws = [160, 160, 160, 90, 190]
    for (t, j), w in zip(cells, ws):
        f.rect(x, 60, w, 46, stroke=LINE, fill="#ffffff", r=0, sw=1.2)
        f.text(x + w / 2, 83, t, size=15)
        if j is not None:
            f.text(x + w / 2, 128, f"= {math.sin(1 / n ** (j / d)):.4f}", size=13, color=HIDDEN[2])
        x += w
    f.text(450, 156, "뒤쪽 차원일수록 분모가 커져 값이 0에 가깝고, 위치가 바뀌어도 천천히 변합니다", size=13,
           color=MUTED)
    save(f, "pe_row_vector")


def pe_sin_frequencies():
    f = Fig(900, 470)
    d, n = 64, 10000
    f.text(450, 24, f"차원마다 주기가 다른 sin  ($d$ = {d}, $n$ = {n:,})", size=16, weight=700)
    js = [0, 16, 32, 48]
    x0, w, ph = 230, 600, 70
    pos = 12
    X = 60
    px = x0 + w * pos / X
    for k, j in enumerate(js):
        cy = 90 + k * 95
        f.line(x0, cy, x0 + w + 8, cy, color=GRID, sw=1.2)
        pts = []
        for t in range(301):
            xx = X * t / 300
            pts.append(f"{x0 + w * t / 300:.1f},{cy - ph / 2 * math.sin(xx / n ** (j / d)):.1f}")
        f.raw(f'<polyline points="{" ".join(pts)}" fill="none" stroke="{ACCENT}" stroke-width="2"/>')
        v = math.sin(pos / n ** (j / d))
        vy = cy - ph / 2 * v
        f.raw(f'<circle cx="{px}" cy="{vy}" r="4.5" fill="{HIDDEN[0]}"/>')
        f.line(x0 - 6, vy, px, vy, color=HIDDEN[0], dash="4 3", sw=1.2)
        f.text(x0 - 12, vy, f"{v:.2f}", size=13, color=HIDDEN[2], anchor="end")
        period = 2 * math.pi * n ** (j / d)
        f.text(40, cy - 9, f"차원 $j$ = {j}", size=14, anchor="start")
        f.text(40, cy + 11, f"주기 ≈ {period:,.0f}", size=12, color=MUTED, anchor="start")
    f.line(px, 40, px, 400, color=HIDDEN[0], sw=1.4)
    f.text(px, 418, f"pos = {pos}", size=13, color=HIDDEN[2])
    f.text(x0 + w, 418, f"위치 → (0 ~ {X})", size=12, color=MUTED, anchor="end")
    f.text(450, 452, "PE(pos)는 각 곡선이 pos에서 갖는 값을 모은 벡터: 앞쪽 차원은 빠르게, 뒤쪽 차원은 천천히 변합니다",
           size=13, color=MUTED)
    save(f, "pe_sin_frequencies")


def pe_rotation_chord():
    f = Fig(760, 400)
    f.text(380, 24, "같은 각도만큼 회전하면 두 점 사이 거리도 같다", size=16, weight=700)
    cx, cy, R = 230, 215, 140
    f.line(cx - R - 30, cy, cx + R + 30, cy, color=GRID)
    f.line(cx, cy - R - 30, cx, cy + R + 30, color=GRID)
    f.raw(f'<circle cx="{cx}" cy="{cy}" r="{R}" fill="none" stroke="{LINE}" stroke-width="1.6"/>')
    phi = math.radians(70)

    def P(a):
        return cx + R * math.cos(a), cy - R * math.sin(a)
    for a0, col, lab in ((math.radians(15), OUTPUT[0], "l"), (math.radians(150), WEIGHT[0], "l'")):
        p1, p2 = P(a0), P(a0 + phi)
        for p in (p1, p2):
            f.line(cx, cy, *p, color=col, sw=1.4)
            f.raw(f'<circle cx="{p[0]:.1f}" cy="{p[1]:.1f}" r="5" fill="{col}"/>')
        f.line(*p1, *p2, color=ACCENT, sw=2.2)
        mx, my = (p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2
        ox, oy = (mx - cx) * 0.18, (my - cy) * 0.18
        f.text(mx + ox, my + oy, f"${lab}$", size=17, color=ACCENT)
        am = a0 + phi / 2
        f.text(cx + 40 * math.cos(am), cy - 40 * math.sin(am), "$\u03c6$", size=15, color=col)
        rr = 26
        s1 = (cx + rr * math.cos(a0), cy - rr * math.sin(a0))
        s2 = (cx + rr * math.cos(a0 + phi), cy - rr * math.sin(a0 + phi))
        f.path(f"M{s1[0]:.1f},{s1[1]:.1f} A{rr},{rr} 0 0 0 {s2[0]:.1f},{s2[1]:.1f}", color=col, sw=1.4,
               arrow=False)
    f.text(cx + R + 16, cy - R + 6, "반지름 1", size=12, color=MUTED, anchor="start")
    x = 430
    f.text(x, 130, "초록: 위치 $\u03b8_1$ → $\u03b8_1 + \u03c6$", size=15, anchor="start")
    f.text(x, 160, "보라: 위치 $\u03b8_2$ → $\u03b8_2 + \u03c6$", size=15, anchor="start")
    f.text(x, 210, "두 변의 길이가 1이고 끼인각이 $\u03c6$로 같으므로", size=14, anchor="start", color=MUTED)
    f.text(x, 236, "코사인 법칙에 의해", size=14, anchor="start", color=MUTED)
    f.text(x, 272, "$l^2 = l'^2 = 2 - 2cos\u03c6$", size=17, anchor="start", color=ACCENT)
    f.text(x, 310, "→ 거리는 시작 위치 $\u03b8$가 아니라", size=14, anchor="start", color=MUTED)
    f.text(x, 334, "회전각 $\u03c6$(= 간격)에만 의존", size=14, anchor="start", color=MUTED)
    save(f, "pe_rotation_chord")


ALL = {
    "transformer_architecture": lambda: transformer("transformer_architecture"),
    "transformer_encoder_shapes": lambda: transformer("transformer_encoder_shapes", "enc", True),
    "transformer_decoder_shapes": lambda: transformer("transformer_decoder_shapes", "dec", True),
    "search_query_meaning": search_query_meaning,
    "search_query_relation": search_query_relation,
    "attention_as_search": attention_as_search,
    "multi_head_as_search": multi_head_as_search,
    "mha_head_shapes": mha_head_shapes,
    "mha_vectorized_shapes": mha_vectorized_shapes,
    "decoder_peeking": decoder_peeking,
    "rnn_decoder_sequential": rnn_decoder_sequential,
    "decoder_prefix_inputs": decoder_prefix_inputs,
    "causal_mask": causal_mask,
    "pe_count": pe_count,
    "pe_binary": pe_binary,
    "pe_binary_overflow": pe_binary_overflow,
    "pe_matrix": pe_matrix,
    "pe_row_vector": pe_row_vector,
    "pe_sin_frequencies": pe_sin_frequencies,
    "pe_rotation_chord": pe_rotation_chord,
}

if __name__ == "__main__":
    for fn in ALL.values():
        fn()
    print(" ".join(f"figures/svg/{k}.svg" for k in ALL))
