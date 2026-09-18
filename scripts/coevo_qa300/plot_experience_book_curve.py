#!/usr/bin/env python3
"""Plot the deterministic offline experience-book pseudo-rollout."""

import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont



ROOT = Path("/Users/zhugaofeng/project/EvolveMemory-cluster")
DATA = ROOT / "experiments/coevo_qa300/experience_book_offline_20260914/predicted_curve.json"
OUT = ROOT / "experiments/coevo_qa300/experience_book_offline_20260914/figures"


def main() -> None:
    data = json.loads(DATA.read_text())
    rounds = data["rounds"]
    f1 = data["f1_percent"]
    dims = data["dimension"]
    colors = {
        "baseline": "#4C566A",
        "global retrieval": "#0072B2",
        "global × category": "#D55E00",
        "question memory": "#009E73",
        "category prompt": "#CC79A7",
    }
    # Dependency-free SVG generation keeps the figure reproducible on the
    # experiment host, which does not ship matplotlib.
    W, H = 760, 430
    left, right, top, bottom = 78, 28, 28, 62
    pw, ph = W-left-right, H-top-bottom
    ymin, ymax = 33.0, 66.5
    def sx(x): return left + (x / 7.35) * pw
    def sy(y): return top + (ymax-y) / (ymax-ymin) * ph
    esc = lambda s: (str(s).replace('&','&amp;').replace('<','&lt;').replace('>','&gt;'))
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
             '<rect width="100%" height="100%" fill="white"/>',
             '<style>text{font-family:Times New Roman,Times,serif;fill:#263238}.axis{stroke:#263238;stroke-width:1}.grid{stroke:#d9d9d9;stroke-width:.8}.small{font-size:12px}.label{font-size:14px}.legend{font-size:12px}</style>']
    parts.append(f'<rect x="{sx(6.72):.1f}" y="{top}" width="{sx(7.28)-sx(6.72):.1f}" height="{ph}" fill="#999" opacity=".08"/>')
    for y in [35,40,45,50,55,60,65]:
        yy=sy(y); parts.append(f'<line class="grid" x1="{left}" y1="{yy:.1f}" x2="{W-right}" y2="{yy:.1f}"/>')
        parts.append(f'<text class="small" x="{left-10}" y="{yy+4:.1f}" text-anchor="end">{y}</text>')
    parts += [f'<line class="axis" x1="{left}" y1="{top}" x2="{left}" y2="{H-bottom}"/>',
              f'<line class="axis" x1="{left}" y1="{H-bottom}" x2="{W-right}" y2="{H-bottom}"/>']
    for r in rounds:
        x=sx(r); parts.append(f'<line class="grid" x1="{x:.1f}" y1="{H-bottom}" x2="{x:.1f}" y2="{H-bottom+5}"/>')
        parts.append(f'<text class="small" x="{x:.1f}" y="{H-bottom+22}" text-anchor="middle">R{r}</text>')
    pts=' '.join(f'{sx(r):.1f},{sy(y):.1f}' for r,y in zip(rounds,f1))
    parts.append(f'<polyline points="{pts}" fill="none" stroke="#263238" stroke-width="2.4"/>')
    for r,y,dim in zip(rounds,f1,dims):
        parts.append(f'<circle cx="{sx(r):.1f}" cy="{sy(y):.1f}" r="6" fill="{colors[dim]}" stroke="white" stroke-width="1.2"/>')
    parts.append(f'<line x1="{sx(7):.1f}" y1="{sy(f1[-1]):.1f}" x2="{sx(5.65):.1f}" y2="{sy(65.1):.1f}" stroke="#555" stroke-width="1"/>')
    parts.append(f'<text class="small" x="{sx(5.65):.1f}" y="{sy(65.1)-5:.1f}">R7: +0.74pp</text><text class="small" x="{sx(5.65):.1f}" y="{sy(65.1)+11:.1f}">near 0.6pp noise floor</text>')
    parts.append(f'<text class="label" x="{(left+W-right)/2:.1f}" y="{H-12}" text-anchor="middle">Evolution round</text>')
    parts.append(f'<text class="label" transform="translate(17 {(top+H-bottom)/2:.1f}) rotate(-90)" text-anchor="middle">LoCoMo F1 (%)</text>')
    legend=["global retrieval","global × category","question memory","category prompt"]
    for i,k in enumerate(legend):
        col=i%2; row=i//2; x=W-265+col*132; y=H-106+row*22
        parts.append(f'<circle cx="{x}" cy="{y-4}" r="5" fill="{colors[k]}"/><text class="legend" x="{x+10}" y="{y}">{esc(k)}</text>')
    parts.append('<text class="small" x="90" y="350" fill="#555">offline pseudo-rollout; cumulative transferred gains</text>')
    parts.append('</svg>')
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "experience_book_predicted_curve.svg").write_text("\n".join(parts))
    # Raster preview for the desktop app; SVG remains the publication artifact.
    img = Image.new("RGB", (W, H), "white")
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf", 14)
        small = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf", 12)
    except OSError:
        font = small = ImageFont.load_default()
    for y in [35,40,45,50,55,60,65]:
        yy=sy(y); draw.line((left,yy,W-right,yy), fill="#d9d9d9", width=1)
        draw.text((left-35,yy-8), str(y), fill="#263238", font=small)
    draw.line((left,top,left,H-bottom), fill="#263238", width=1)
    draw.line((left,H-bottom,W-right,H-bottom), fill="#263238", width=1)
    draw.rectangle((sx(6.72),top,sx(7.28),H-bottom), fill="#f3f3f3")
    xy=[(sx(r),sy(y)) for r,y in zip(rounds,f1)]
    draw.line(xy, fill="#263238", width=3)
    for r,y,dim in zip(rounds,f1,dims):
        x,yy=sx(r),sy(y); draw.ellipse((x-6,yy-6,x+6,yy+6), fill=colors[dim], outline="white", width=1)
        draw.text((x-9,H-bottom+8), f"R{r}", fill="#263238", font=small)
    draw.text((W//2-70,H-30), "Evolution round", fill="#263238", font=font)
    draw.text((8,top+ph//2), "LoCoMo F1 (%)", fill="#263238", font=small)
    draw.text((90,350), "offline pseudo-rollout; cumulative transferred gains", fill="#555555", font=small)
    for i,k in enumerate(["global retrieval","global × category","question memory","category prompt"]):
        col=i%2; row=i//2; x=W-265+col*132; yy=H-106+row*22
        draw.ellipse((x-5,yy-9,x+5,yy+1), fill=colors[k])
        draw.text((x+10,yy-12), k, fill="#263238", font=small)
    img.save(OUT / "experience_book_predicted_curve.png", dpi=(300,300))

    (OUT / "experience_book_predicted_curve_caption.md").write_text(
        "**Experience-book offline pseudo-rollout on LoCoMo.** The curve starts from the mean R0 F1 of three qwen3.6-flash seeds (36.07%). Each subsequent point cumulatively adds the transferred historical gain selected by the support-gated experience policy: global retrieval, global×category configuration, question-scoped memory, category prompt, global×category configuration, and two memory updates. This is a planning curve, not a counterfactual or fresh provider run; the R7 increment (0.74pp) is close to the 0.6pp shadow-noise floor."
    )
    print(OUT / "experience_book_predicted_curve.svg")


if __name__ == "__main__":
    main()
