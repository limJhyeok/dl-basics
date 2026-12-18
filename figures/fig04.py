"""04_seq2seq_attention 노트북 그림. 실행: python3 figures/fig04.py && figures/render.sh figures/svg/<name>.svg"""
import math
import os

from svg import (ACCENT, GRID, HIDDEN, INK, INPUT, LINE, MUTED, NEUTRAL, OUTPUT, WEIGHT, Fig)

OUT = os.path.join(os.path.dirname(__file__), "svg")
os.makedirs(OUT, exist_ok=True)

DECODER = ("#c2255c", "#fff0f6", "#a61e4d")   # decoder hidden
CONTEXT = WEIGHT                                # context vector


# ---------- 공통 도우미 ----------
def hlabel(f, cx, cy, sub, size=18, color=INK, mark=None):
    """'h_sub' 라벨. mark='bar'면 h 위에 가로줄(h̄), 'tilde'면 물결(h̃)을 직접 그린다."""
    f.text(cx, cy, f"$h_{{{sub}}}$", size=size, color=color)
    if not mark:
        return
    S = size * 1.12
    total = 0.58 * S + len(str(sub)) * 0.42 * S * 0.72
    hx = cx - total / 2 + 0.36 * S          # h 글자의 중심 근처
    top = cy - 0.56 * S
    if mark == "bar":
        f.line(hx - 0.22 * S, top, hx + 0.26 * S, top, color=color, sw=1.4)
    else:
        w = 0.24 * S
        f.path(f"M{hx - w},{top + 2} q{w / 2},-5 {w},0 t{w},0", color=color, sw=1.4, arrow=False)


def ctx_formula(f, x, y, size=15, color=CONTEXT[2], weight_sym="a_t(s)"):
    """c_t = Σ a h̄_s 를 결합 문자(U+0304)로 한 덩어리 텍스트에 그린다"""
    from svg import MATH
    S = size * 1.12
    sub = lambda t: f'<tspan dy="{S * 0.28:.1f}" font-size="{S * 0.72:.1f}">{t}</tspan><tspan dy="{-S * 0.28:.1f}">\u200b</tspan>'
    a = "a" + sub("t") + "(s)" if weight_sym == "a_t(s)" else "a" + sub("s")
    f.raw(f'<text x="{x}" y="{y}" font-size="{S:.1f}" fill="{color}" text-anchor="middle" dominant-baseline="central" '
          f'font-family="{MATH}" font-style="italic">c{sub("t")} <tspan font-style="normal">= Σ</tspan> {a} h\u0304{sub("s")}</text>')


def hbox(f, cx, cy, sub, role, w=64, h=44, mark=None, size=18):
    f.rect(cx - w / 2, cy - h / 2, w, h, stroke=role[0], fill=role[1], r=8, sw=1.8)
    hlabel(f, cx, cy, sub, size=size, color=role[2], mark=mark)


def chain_arrows(f, xs, y, half=32, color=LINE):
    for a, b in zip(xs, xs[1:]):
        f.arrow(a + half + 2, y, b - half - 3, y, color=color)


def feedback(f, x_from, y_top, x_to, y_bottom, color=OUTPUT[0], dash="5 4", top_half=38, bottom_half=44):
    """윗줄(출력)에서 다음 열 아랫줄(입력)로 꺾여 내려가는 화살표"""
    m = (x_from + x_to) / 2
    f.path(f"M{x_from + top_half},{y_top} H{m - 10} Q{m},{y_top} {m},{y_top + 10} "
           f"V{y_bottom - 10} Q{m},{y_bottom} {m + 10},{y_bottom} H{x_to - bottom_half - 1}",
           color=color, sw=1.3, dash=dash)


# 1. RNN 하나로 번역 -------------------------------------------------------------
def rnn_word_by_word():
    f = Fig(900, 330)
    f.text(450, 24, "RNN 하나로 번역하면: 입력 한 단어마다 출력 한 단어", size=16, weight=700)
    xs = [170, 350, 530, 710]
    hy, iy, oy = 165, 255, 75
    src = ["I", "am", "a", "student"]
    tgt = ["나는", "학생이다", "<eos>", "<pad>"]
    f.text(60, hy, "$h_0$", size=18, color=HIDDEN[2])
    f.arrow(82, hy, xs[0] - 35, hy)
    for i, x in enumerate(xs):
        hbox(f, x, hy, i + 1, HIDDEN)
        f.box(x, iy, 90, 36, src[i], INPUT, size=16)
        f.arrow(x, iy - 19, x, hy + 24)
        f.arrow(x, hy - 23, x, oy + 18)
        f.box(x, oy, 100, 36, tgt[i], OUTPUT, size=16)
    chain_arrows(f, xs, hy)
    f.text(xs[1] + 62, oy, "✗", size=18, color=ACCENT, anchor="start")
    f.text(820, oy, "출력", size=13, color=OUTPUT[2])
    f.text(820, iy, "입력", size=13, color=INPUT[2])
    f.text(450, 302, "'am'을 읽는 순간 '학생이다'를 내야 하지만, 모델은 아직 'student'를 보지 못했습니다",
           size=13, color=ACCENT)
    f.text(450, 322, "단어 수도, 어순도 언어마다 다르므로 한 칸씩 대응시키는 방식은 맞지 않습니다", size=13, color=MUTED)
    f.save(f"{OUT}/rnn_word_by_word.svg")


# 2. source를 조건으로 받는 Language Model ----------------------------------------
def lm_conditioned():
    f = Fig(900, 345)
    f.text(450, 24, "번역 = source 문장을 조건으로 받는 Language Model", size=16, weight=700)
    f.text(450, 50, "P(나는 학생이다 ∣ I am a student)", size=14, color=MUTED)
    xs = [400, 580, 760]
    hy, iy, oy = 185, 285, 95
    ins = ["<sos>", "나는", "학생이다"]
    outs = ["나는", "학생이다", "<eos>"]
    f.box(150, hy, 170, 40, "I am a student", INPUT, size=16)
    f.arrow(237, hy, xs[0] - 35, hy, color=INPUT[0])
    f.text(300, hy - 16, "조건", size=13, color=INPUT[2])
    for i, x in enumerate(xs):
        hbox(f, x, hy, i + 1, DECODER)
        f.box(x, iy, 96, 34, ins[i], NEUTRAL, size=15)
        f.arrow(x, iy - 18, x, hy + 24)
        f.arrow(x, hy - 23, x, oy + 17)
        f.box(x, oy, 96, 34, outs[i], OUTPUT, size=15)
        if i < len(xs) - 1:
            feedback(f, x, oy, xs[i + 1], iy, top_half=48, bottom_half=48)
    chain_arrows(f, xs, hy)
    f.text(450, 330, "3편의 Language Model과 같고, 첫 hidden에 source 정보가 들어간다는 점만 다릅니다",
           size=13, color=MUTED)
    f.save(f"{OUT}/lm_conditioned.svg")


# 3. 사람의 번역: 의미로 encode, 다른 언어로 decode ----------------------------------
def meaning_encode_decode():
    f = Fig(900, 230)
    f.text(450, 24, "사람의 번역: 문장을 의미로 이해한 뒤(encode) 다른 언어로 표현한다(decode)", size=16, weight=700)
    y = 130
    f.box(120, y, 180, 44, "\"I am a student\"", INPUT, size=16)
    f.arrow(212, y, 340, y, color=INPUT[0])
    f.text(276, y - 18, "encode", size=14, color=INPUT[2], weight=700)
    f.rect(345, y - 52, 210, 104, stroke=CONTEXT[0], fill=CONTEXT[1], r=40, sw=1.8)
    f.text(450, y - 12, "문장의 의미", size=17, color=CONTEXT[2], weight=700)
    f.text(450, y + 16, "(나 = 학생)", size=14, color=CONTEXT[2])
    f.arrow(558, y, 686, y, color=OUTPUT[0])
    f.text(622, y - 18, "decode", size=14, color=OUTPUT[2], weight=700)
    f.box(780, y, 180, 44, "\"나는 학생이다\"", OUTPUT, size=16)
    f.text(450, 208, "의미는 언어와 상관없이 같아야 합니다 — 이 '의미'를 벡터로 만드는 것이 Encoder의 일입니다",
           size=13, color=MUTED)
    f.save(f"{OUT}/meaning_encode_decode.svg")


# 4. Encoder-Decoder 블록 ------------------------------------------------------------
def encoder_decoder_blocks():
    f = Fig(900, 210)
    f.text(450, 24, "Encoder–Decoder 구조", size=16, weight=700)
    y = 115
    f.box(100, y, 160, 44, "I am a student", INPUT, size=15)
    f.arrow(182, y, 228, y)
    f.box(320, y, 170, 80, "Encoder", HIDDEN, size=19, weight=700)
    f.arrow(407, y, 493, y, color=CONTEXT[0])
    f.text(450, y - 30, "source의 의미", size=13, color=CONTEXT[2])
    f.text(450, y + 26, "(벡터)", size=13, color=CONTEXT[2])
    f.box(580, y, 170, 80, "Decoder", DECODER, size=19, weight=700)
    f.arrow(667, y, 713, y)
    f.box(800, y, 160, 44, "나는 학생이다", OUTPUT, size=15)
    f.text(320, y + 62, "source 전체를 읽어 정보를 담는다", size=12, color=MUTED)
    f.text(580, y + 62, "그 정보를 조건으로 target을 생성", size=12, color=MUTED)
    f.save(f"{OUT}/encoder_decoder_blocks.svg")


# 5. hidden state는 지금까지의 요약 -------------------------------------------------
def rnn_prefix_summary():
    f = Fig(900, 260)
    f.text(450, 24, "$h_t$는 처음부터 $t$번째 단어까지의 요약", size=16, weight=700)
    xs = [190, 350, 510, 670]
    hy, iy, sy = 150, 225, 78
    src = ["I", "am", "a", "student"]
    f.text(80, hy, "$h_0$", size=18, color=HIDDEN[2])
    f.arrow(102, hy, xs[0] - 35, hy)
    for i, x in enumerate(xs):
        last = i == len(xs) - 1
        hbox(f, x, hy, i + 1, HIDDEN)
        f.box(x, iy, 90, 34, src[i], INPUT, size=15)
        f.arrow(x, iy - 18, x, hy + 24)
        f.line(x, hy - 23, x, sy + 17, color=GRID, sw=1.2, dash="3 3")
        summary = " ".join(src[:i + 1])
        role = CONTEXT if last else NEUTRAL
        f.box(x, sy, 24 + 9 * len(summary), 32, f"\"{summary}\"", role, size=14)
    chain_arrows(f, xs, hy)
    f.text(xs[-1] + 85, sy, "= 문장 전체", size=14, color=CONTEXT[2], anchor="start", weight=700)
    f.text(xs[-1] + 85, sy + 22, "→ context vector", size=13, color=CONTEXT[2], anchor="start")
    f.save(f"{OUT}/rnn_prefix_summary.svg")


# 6/7. Seq2Seq 전체 그림 --------------------------------------------------------------
def seq2seq(name, outs, ins, top_notes=False):
    H = 370 if top_notes else 330
    dy = 40 if top_notes else 0
    f = Fig(980, H)
    title = ("서비스 관점: source는 처음부터 모두 주어지고, target은 하나씩 예측한다" if top_notes
             else "Seq2Seq: Encoder의 마지막 hidden(context vector)으로 Decoder를 시작")
    f.text(490, 24, title, size=16, weight=700)
    ex = [90, 200, 310, 420]
    dx = [690, 800, 910]
    hy, iy, oy = 170 + dy, 255 + dy, 80 + dy
    src = ["I", "am", "a", "student"]
    for i, x in enumerate(ex):
        hbox(f, x, hy, i + 1, HIDDEN, w=62)
        f.box(x, iy, 86, 34, src[i], INPUT, size=15)
        f.arrow(x, iy - 18, x, hy + 24)
    chain_arrows(f, ex, hy, half=31)
    f.box(555, hy, 120, 46, "context vector", CONTEXT, size=14, weight=700)
    f.arrow(ex[-1] + 33, hy, 493, hy, color=CONTEXT[0])
    f.arrow(617, hy, dx[0] - 33, hy, color=CONTEXT[0])
    for i, x in enumerate(dx):
        hbox(f, x, hy, i + 1, DECODER, w=62)
        f.box(x, iy, 90, 34, ins[i], NEUTRAL, size=14)
        f.arrow(x, iy - 18, x, hy + 24)
        f.arrow(x, hy - 23, x, oy + 17)
        f.box(x, oy, 90, 34, outs[i], OUTPUT, size=14)
        if i < len(dx) - 1:
            feedback(f, x, oy, dx[i + 1], iy, top_half=46, bottom_half=46)
    chain_arrows(f, dx, hy, half=31)
    f.brace(ex[0] - 43, ex[-1] + 43, iy + 26, up=False)
    f.text((ex[0] + ex[-1]) / 2, iy + 50, "Encoder", size=15, color=HIDDEN[2], weight=700)
    f.brace(dx[0] - 45, dx[-1] + 45, iy + 26, up=False)
    f.text((dx[0] + dx[-1]) / 2, iy + 50, "Decoder", size=15, color=DECODER[2], weight=700)
    if top_notes:
        f.text((ex[0] + ex[-1]) / 2, 70, "source: 사용자가 처음부터 전부 줍니다", size=13, color=INPUT[2], weight=700)
        f.text((ex[0] + ex[-1]) / 2, 92, "→ 앞뒤 문맥을 모두 봐도 됩니다", size=13, color=MUTED)
        f.text((dx[0] + dx[-1]) / 2 - 20, 58, "target: 아직 없습니다", size=13, color=OUTPUT[2], weight=700)
        f.text((dx[0] + dx[-1]) / 2 - 20, 78, "→ 왼쪽부터 한 token씩 예측 (auto regressive)", size=13, color=MUTED)
    f.save(f"{OUT}/{name}.svg")


# 8. Bidirectional RNN Encoder ---------------------------------------------------------
BACK = ("#0c8599", "#e3fafc", "#0b7285")


def birnn_encoder():
    f = Fig(900, 420)
    f.text(450, 24, "Bidirectional RNN Encoder: 양쪽 방향으로 읽고 이어 붙인다", size=16, weight=700)
    xs = [230, 390, 550, 710]
    src = ["I", "am", "a", "student"]
    iy, fy, by, cy = 375, 285, 195, 92
    f.text(70, fy, "정방향 →", size=14, color=HIDDEN[2], weight=700)
    f.text(70, by, "← 역방향", size=14, color=BACK[2], weight=700)
    f.text(70, cy, "이어 붙임", size=14, color=CONTEXT[2], weight=700)
    for i, x in enumerate(xs):
        f.box(x, iy, 90, 34, src[i], INPUT, size=15)
        f.arrow(x, iy - 18, x, fy + 23)
        hbox(f, x, fy, i + 1, HIDDEN, w=60, h=42)
        # 입력이 역방향 RNN에도 들어감 (옆으로 비켜서)
        f.path(f"M{x},{iy - 18} V{iy - 30} H{x + 44} V{by + 21}", color=LINE, sw=1.3, dash="4 3")
        hbox(f, x + 44, by, i + 1, BACK, w=60, h=42)
        # 위로: concat
        f.path(f"M{x - 14},{fy - 22} V{cy + 22}", color=HIDDEN[0], sw=1.3)
        f.path(f"M{x + 30},{by - 22} V{cy + 22}", color=BACK[0], sw=1.3)
        f.rect(x - 34, cy - 20, 40, 40, stroke=HIDDEN[0], fill=HIDDEN[1], r=4)
        f.rect(x + 6, cy - 20, 40, 40, stroke=BACK[0], fill=BACK[1], r=4)
        f.text(x - 14, cy, "→", size=14, color=HIDDEN[2])
        f.text(x + 26, cy, "←", size=14, color=BACK[2])
    for a, b in zip(xs, xs[1:]):
        f.arrow(a + 32, fy, b - 33, fy, color=HIDDEN[0])
        f.arrow(b + 44 - 32, by, a + 44 + 33, by, color=BACK[0])
    f.text(450, 50, "각 위치의 표현 = [정방향 $h_t$ ; 역방향 $h_t$] → 단어의 앞뒤 문맥을 모두 담음", size=13, color=MUTED)
    f.text(810, fy, "$h_4$ →", size=13, color=HIDDEN[2], anchor="start")
    f.text(195, by, "← $h_1$", size=13, color=BACK[2], anchor="end")
    f.text(450, 412, "Decoder의 첫 hidden은 정방향의 마지막($h_4$)과 역방향의 마지막($h_1$)을 이어 붙여 만듭니다",
           size=13, color=MUTED)
    f.save(f"{OUT}/birnn_encoder.svg")


# 9. Attention 한 시점 (Luong global attention 구조를 다시 그림) ------------------------
def luong_attention():
    f = Fig(920, 470)
    f.text(460, 24, "Attention: Decoder가 매 시점 Encoder의 모든 hidden을 다시 본다", size=16, weight=700)
    ex = [100, 200, 300, 400]
    src = ["I", "am", "a", "student"]
    w = [0.05, 0.20, 0.05, 0.70]
    dx = [580, 700]
    hy, iy = 380, 440
    for i, x in enumerate(ex):
        hbox(f, x, hy, i + 1, HIDDEN, w=60, mark="bar")
        f.text(x, iy, src[i], size=14, color=INPUT[2])
        f.arrow(x, iy - 14, x, hy + 24)
    chain_arrows(f, ex, hy, half=30)
    f.arrow(ex[-1] + 32, hy, dx[0] - 33, hy)
    for i, (x, t) in enumerate(zip(dx, ["<sos>", "나는"])):
        hbox(f, x, hy, "t" if i else "t-1", DECODER, w=64)
        f.text(x, iy, t, size=14, color=MUTED)
        f.arrow(x, iy - 14, x, hy + 24)
    chain_arrows(f, dx, hy)
    # align weights: encoder 위 막대
    base = 300
    for i, x in enumerate(ex):
        bh = 70 * w[i] / 0.7
        f.rect(x - 14, base - bh, 28, bh, stroke=CONTEXT[0], fill=CONTEXT[0] if w[i] > 0.5 else CONTEXT[1], r=2, sw=1.2)
        f.text(x, base + 14, f"{w[i]:.2f}", size=12, color=CONTEXT[2])
        f.line(x, hy - 23, x, base + 24, color=GRID, sw=1.2)
    f.text(440, base - 40, "align weights $a_t$", size=13, color=CONTEXT[2], anchor="start", weight=700)
    f.text(440, base - 20, "(softmax, 합 = 1)", size=12, color=CONTEXT[2], anchor="start")
    # h_t -> score (점선 하나)
    f.path(f"M{dx[1] - 10},{hy - 22} Q{dx[1] - 60},{base + 10} 450,{base + 14}", color=DECODER[0],
           sw=1.3, dash="4 3")
    f.text(560, base + 46, "$h_t$와 각 encoder hidden의 score", size=12, color=DECODER[2])
    # context vector
    cx, cy = 250, 150
    f.box(cx, cy, 150, 44, "", CONTEXT)
    ctx_formula(f, cx, cy)
    for i, x in enumerate(ex):
        f.arrow(x, base - 70 * w[i] / 0.7 - 4, cx + (x - cx) * 0.3, cy + 25, color=CONTEXT[0], sw=1.1)
    f.text(cx, cy - 38, "context vector", size=13, color=CONTEXT[2], weight=700)
    # 출력: [c_t ; h_t] -> tanh -> h~_t -> softmax -> y_t
    ox, oy = 700, 150
    f.arrow(cx + 77, cy, ox - 92, oy, color=CONTEXT[0])
    f.path(f"M{dx[1]},{hy - 23} V{oy + 24}", color=DECODER[0], sw=1.6)
    f.box(ox, oy, 180, 44, "tanh($W_c$[$c_t$ ; $h_t$])", NEUTRAL, size=14)
    f.arrow(ox, oy - 23, ox, 82)
    f.box(ox, 64, 120, 34, "학생이다", OUTPUT, size=15)
    f.text(ox + 72, 64, "softmax로 다음 단어", size=12, color=MUTED, anchor="start")
    f.save(f"{OUT}/luong_attention.svg")


# 10. attention 계산 3단계 ------------------------------------------------------------
def attention_steps():
    f = Fig(940, 360)
    f.text(470, 24, "Attention 계산 3단계 (Decoder가 '학생이다'를 예측하는 시점)", size=16, weight=700)
    src = ["I", "am", "a", "student"]
    scores = [1.2, 2.0, 0.3, 3.1]
    ex = [math.exp(s) for s in scores]
    wts = [e / sum(ex) for e in ex]
    ys = [100, 160, 220, 280]
    # decoder state
    hbox(f, 70, 190, "t", DECODER, w=60)
    f.text(70, 230, "decoder", size=12, color=DECODER[2])
    for y, s in zip(ys, src):
        hbox(f, 215, y, ys.index(y) + 1, HIDDEN, w=58, h=40, mark="bar")
        f.text(262, y, s, size=13, color=INPUT[2], anchor="start")
        f.arrow(102, 190 + (y - 190) * 0.12, 183, y, color=DECODER[0], sw=1.2)
    f.text(215, 60, "① score", size=15, weight=700)
    f.text(215, 318, "$h_t$와 각 encoder hidden을 비교", size=12, color=MUTED)
    # scores
    for y, sc in zip(ys, scores):
        f.box(390, y, 70, 36, f"{sc:.1f}", NEUTRAL, size=15)
    f.text(390, 60, "점수", size=13, color=MUTED)
    f.arrow(434, 190, 500, 190)
    f.text(467, 174, "softmax", size=12, color=MUTED)
    f.text(600, 60, "② weight", size=15, weight=700)
    for y, wv in zip(ys, wts):
        bw = 150 * wv / max(wts)
        f.rect(520, y - 13, bw, 26, stroke=CONTEXT[0], fill=CONTEXT[0] if wv == max(wts) else CONTEXT[1], r=3, sw=1.2)
        f.text(520 + bw + 8, y, f"{wv:.2f}", size=13, color=CONTEXT[2], anchor="start")
    f.text(600, 318, "0~1, 합이 1", size=12, color=MUTED)
    f.arrow(735, 190, 765, 190)
    f.text(845, 60, "③ 가중합", size=15, weight=700)
    f.box(845, 190, 140, 52, "", CONTEXT)
    ctx_formula(f, 845, 180, weight_sym="a_s")
    f.text(845, 202, "context vector", size=12, color=CONTEXT[2])
    f.text(845, 250, "'student'의 정보가", size=12, color=MUTED)
    f.text(845, 268, "가장 많이 담김", size=12, color=MUTED)
    f.save(f"{OUT}/attention_steps.svg")


if __name__ == "__main__":
    rnn_word_by_word()
    lm_conditioned()
    meaning_encode_decode()
    encoder_decoder_blocks()
    rnn_prefix_summary()
    seq2seq("seq2seq_context", ["나는", "학생이다", "<eos>"], ["<sos>", "나는", "학생이다"])
    seq2seq("translation_service", ["예측 1", "예측 2", "예측 3"], ["<sos>", "예측 1", "예측 2"], top_notes=True)
    birnn_encoder()
    luong_attention()
    attention_steps()
    print("ok")
