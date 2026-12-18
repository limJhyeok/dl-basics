"""02_language_modeling 노트북 그림. 실행: python3 figures/fig02.py && figures/render.sh figures/svg/ngram_window.svg"""
import os

from svg import HIDDEN, INPUT, MUTED, NEUTRAL, OUTPUT, Fig

OUT = os.path.join(os.path.dirname(__file__), "svg")
os.makedirs(OUT, exist_ok=True)


def ngram_window():
    words = ["<sos>", "<sos>", "my", "wife", "really", "likes", "this", "dress"]
    f = Fig(900, 300)
    f.text(450, 24, "trigram(n = 3): 직전 2개 단어만 보고 다음 단어를 예측", size=16, weight=700)
    xs = [70 + 108 * i for i in range(len(words))]
    rows = [(4, 100), (5, 200)]  # (예측할 단어 index, y)
    for k, (target, y) in enumerate(rows):
        for i, (x, w) in enumerate(zip(xs, words)):
            if i in (target - 2, target - 1):
                role = INPUT
            elif i == target:
                role = OUTPUT
            elif i < target:
                role = NEUTRAL
            else:
                role = ("#dee2e6", "#ffffff", "#ced4da")   # 아직 보지 않은 단어
            f.box(x, y, 92, 38, w, role, size=15)
        f.rect(xs[target - 2] - 54, y - 27, 108 * 2 + 0, 54, stroke=INPUT[0], fill="none", r=10, dash="5 4")
        ctx = f"{words[target - 2]} {words[target - 1]}"
        label = f"p({words[target]} | {ctx}) = count({ctx} {words[target]}) / count({ctx})"
        f.text(450, y + 40, label, size=13, color=MUTED)
    f.text(450, 284, "주황: 조건(context)   초록: 예측할 단어   — 창이 한 칸씩 오른쪽으로 이동하며 모든 단어의 확률을 곱합니다",
           size=12, color=MUTED)
    f.save(f"{OUT}/ngram_window.svg")


if __name__ == "__main__":
    ngram_window()
    print("ok")
