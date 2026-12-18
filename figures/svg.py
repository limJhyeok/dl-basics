"""노트북 그림용 작은 SVG 도우미 (표준 라이브러리만 사용).

텍스트 안의 `$...$` 구간은 수식으로 그립니다: 영문자는 이탤릭 serif,
`x_{t-1}` / `h^{(2)}` 처럼 아래/위 첨자를 쓸 수 있습니다.
PNG 변환은 render.sh(headless Chrome)가 합니다.
"""
import re
from html import escape

SANS = "'Noto Sans CJK KR','Noto Sans KR','Noto Sans',sans-serif"
MATH = "'Latin Modern Roman','LM Roman 10','DejaVu Serif',serif"

INK = "#1f2937"
MUTED = "#6b7280"
LINE = "#495057"
GRID = "#dee2e6"

# 역할별 색: (선, 채움, 글자)
INPUT = ("#e8590c", "#fff4e6", "#c2410c")
HIDDEN = ("#1c7ed6", "#e7f5ff", "#1864ab")
OUTPUT = ("#2b8a3e", "#ebfbee", "#2b8a3e")
NEUTRAL = ("#adb5bd", "#f8f9fa", INK)
WEIGHT = ("#7048e8", "#f3f0ff", "#5f3dc4")
ACCENT = "#e03131"


def _math_tspans(src, size):
    """'h_{t-1}' -> tspan 목록. 첨자 뒤에는 기준선을 되돌린다."""
    out = []
    sub_dy, sup_dy, small = size * 0.28, -size * 0.38, size * 0.72
    i = 0
    while i < len(src):
        ch = src[i]
        if ch in "_^" and i + 1 < len(src):
            if src[i + 1] == "{":
                j = src.index("}", i)
                body = src[i + 2:j]
                i = j + 1
            else:
                body = src[i + 1]
                i += 2
            dy = sub_dy if ch == "_" else sup_dy
            out.append(f'<tspan dy="{dy:.1f}" font-size="{small:.1f}">{_italic_runs(body)}</tspan>'
                       f'<tspan dy="{-dy:.1f}" font-size="{size}">\u200b</tspan>')
            continue
        j = i
        while j < len(src) and src[j] not in "_^":
            j += 1
        # 첨자가 바로 뒤에 붙는 글자는 base 하나만 분리
        if j < len(src) and j - i > 1:
            j -= 1
        out.append(_italic_runs(src[i:j]))
        i = j
    return "".join(out)


def _italic_runs(s):
    parts = re.split(r"([A-Za-z]+)", s)
    res = []
    for p in parts:
        if not p:
            continue
        if re.fullmatch(r"[A-Za-z]+", p):
            if len(p) > 1 and p in ("tanh", "softmax", "log", "exp", "ih", "hh", "ho"):
                res.append(f'<tspan font-style="normal">{escape(p)}</tspan>')
            else:
                res.append(f'<tspan font-style="italic">{escape(p)}</tspan>')
        else:
            res.append(f'<tspan font-style="normal">{escape(p)}</tspan>')
    return "".join(res)


def rich(src, size):
    """'$h_t$ 는 hidden' 같은 혼합 문자열 -> tspan 문자열"""
    out = []
    for k, seg in enumerate(src.split("$")):
        if not seg:
            continue
        if k % 2:
            out.append(f'<tspan font-family="{MATH}" font-size="{size * 1.12:.1f}">'
                       f'{_math_tspans(seg, size * 1.12)}</tspan>')
        else:
            out.append(f'<tspan>{escape(seg)}</tspan>')
    return "".join(out)


class Fig:
    def __init__(self, w, h):
        self.w, self.h = w, h
        self.items = []

    # ---------- 기본 도형 ----------
    def raw(self, s):
        self.items.append(s)

    def text(self, x, y, s, size=15, color=INK, anchor="middle", weight=400, italic=False):
        style = ' font-style="italic"' if italic else ""
        self.items.append(
            f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" text-anchor="{anchor}" '
            f'font-weight="{weight}" dominant-baseline="central"{style}>{rich(s, size)}</text>')

    def rect(self, x, y, w, h, stroke=NEUTRAL[0], fill=NEUTRAL[1], r=8, sw=1.6, dash=None):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.items.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" '
                          f'fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{d}/>')

    def box(self, cx, cy, w, h, label, role=NEUTRAL, size=17, r=8, sw=1.8, weight=400):
        self.rect(cx - w / 2, cy - h / 2, w, h, stroke=role[0], fill=role[1], r=r, sw=sw)
        if label:
            self.text(cx, cy, label, size=size, color=role[2], weight=weight)

    def line(self, x1, y1, x2, y2, color=LINE, sw=1.6, dash=None):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.items.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" '
                          f'stroke-width="{sw}"{d}/>')

    def arrow(self, x1, y1, x2, y2, color=LINE, sw=1.6, dash=None):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.items.append(f'<path d="M{x1},{y1} L{x2},{y2}" stroke="{color}" stroke-width="{sw}" '
                          f'fill="none" marker-end="url(#a{_mid(color)})"{d}/>')

    def path(self, d, color=LINE, sw=1.6, arrow=True, dash=None, fill="none"):
        m = f' marker-end="url(#a{_mid(color)})"' if arrow else ""
        da = f' stroke-dasharray="{dash}"' if dash else ""
        self.items.append(f'<path d="{d}" stroke="{color}" stroke-width="{sw}" fill="{fill}"{m}{da}/>')

    def brace(self, x1, x2, y, up=True, color=MUTED, depth=8):
        """가로 중괄호. up=True면 위쪽을 향함(아래 물체를 묶음)"""
        s = -1 if up else 1
        xm = (x1 + x2) / 2
        d = (f"M{x1},{y} q0,{s * depth} {depth},{s * depth} L{xm - depth},{y + s * depth} "
             f"q{depth},0 {depth},{s * depth} q0,{-s * depth} {depth},{-s * depth} "
             f"L{x2 - depth},{y + s * depth} q{depth},0 {depth},{-s * depth}")
        self.path(d, color=color, sw=1.3, arrow=False)

    def vbrace(self, x, y1, y2, left=True, color=MUTED, depth=8):
        s = -1 if left else 1
        ym = (y1 + y2) / 2
        d = (f"M{x},{y1} q{s * depth},0 {s * depth},{depth} L{x + s * depth},{ym - depth} "
             f"q0,{depth} {s * depth},{depth} q{-s * depth},0 {-s * depth},{depth} "
             f"L{x + s * depth},{y2 - depth} q0,{depth} {-s * depth},{depth}")
        self.path(d, color=color, sw=1.3, arrow=False)

    # ---------- 출력 ----------
    def svg(self):
        colors = set(re.findall(r'url\(#a([0-9a-f]{6})\)', "".join(self.items)))
        markers = "".join(
            f'<marker id="a{c}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" '
            f'markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="#{c}"/></marker>'
            for c in sorted(colors))
        return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" '
                f'viewBox="0 0 {self.w} {self.h}" font-family="{SANS}">'
                f'<defs>{markers}</defs><rect width="100%" height="100%" fill="#ffffff"/>'
                + "\n".join(self.items) + "</svg>")

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            f.write(self.svg())


def _mid(color):
    return color.lstrip("#").lower()
