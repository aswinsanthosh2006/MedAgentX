"""
Generate Multi-Case Benchmark Slide (PPTX + PNG Image)
======================================================
Builds a professional 16:9 widescreen presentation slide and high-res image
presenting the empirical 5-case benchmark matrix, failure-mode triage,
and external hospital generalization results.

Outputs:
  - outputs/reports/MedAgentX_MultiCase_Benchmark_Slide.pptx
  - outputs/reports/multicase_benchmark_slide.png
  - outputs/presentation/17_multicase_benchmark_card.png
"""

import json
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

# ─── 1. Load Data ─────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
JSON_PATH = ROOT / "outputs" / "reports" / "multicase_benchmark_report.json"

if not JSON_PATH.exists():
    raise FileNotFoundError(f"Missing {JSON_PATH}")

with open(JSON_PATH, "r", encoding="utf-8") as f:
    cases = json.load(f)

# ─── 2. Generate PPTX Slide using python-pptx ────────────────────────────────
try:
    from pptx import Presentation
    from pptx.util import Inches, Pt
    from pptx.dml.color import RGBColor
    from pptx.enum.text import PP_ALIGN

    prs = Presentation()
    prs.slide_width = Inches(13.33)
    prs.slide_height = Inches(7.5)
    blank_layout = prs.slide_layouts[6]
    slide = prs.slides.add_slide(blank_layout)

    # Palette
    C_DARK_BG   = RGBColor(0x0A, 0x11, 0x1D)   # Dark slate navy
    C_PANEL     = RGBColor(0x13, 0x1F, 0x33)   # Panel background
    C_ACCENT    = RGBColor(0x00, 0xD2, 0xFF)   # Bright Cyan
    C_ACCENT2   = RGBColor(0xFF, 0x5C, 0x5C)   # Coral / Danger
    C_GREEN     = RGBColor(0x00, 0xE5, 0x99)   # Emerald Green
    C_WARN      = RGBColor(0xFF, 0xBE, 0x26)   # Amber Gold
    C_WHITE     = RGBColor(0xFF, 0xFF, 0xFF)
    C_LIGHT_GREY= RGBColor(0xAA, 0xBB, 0xCC)
    C_ROW_ALT   = RGBColor(0x18, 0x27, 0x3F)

    # Slide Background
    bg = slide.background.fill
    bg.solid()
    bg.fore_color.rgb = C_DARK_BG

    def add_rect(s, l, t, w, h, fill_c, line_c=None, line_w=Pt(1)):
        sh = s.shapes.add_shape(1, l, t, w, h)
        sh.fill.solid()
        sh.fill.fore_color.rgb = fill_c
        if line_c:
            sh.line.color.rgb = line_c
            sh.line.width = line_w
        else:
            sh.line.fill.background()
        return sh

    def add_text(s, text, l, t, w, h, font_size=12, bold=False, color=C_WHITE, align=PP_ALIGN.LEFT):
        tb = s.shapes.add_textbox(l, t, w, h)
        tf = tb.text_frame
        tf.word_wrap = True
        tf.margin_left = tf.margin_top = tf.margin_right = tf.margin_bottom = Inches(0.04)
        p = tf.paragraphs[0]
        p.alignment = align
        r = p.add_run()
        r.text = text
        r.font.size = Pt(font_size)
        r.font.bold = bold
        r.font.color.rgb = color
        return tb

    # Top Header Banner
    add_rect(slide, Inches(0), Inches(0), Inches(13.33), Inches(1.15), C_PANEL)
    add_rect(slide, Inches(0), Inches(1.12), Inches(13.33), Pt(3), C_ACCENT)
    add_text(slide, "MedAgent-X: Multi-Case Experimental Benchmark & Failure-Mode Triage",
             Inches(0.4), Inches(0.12), Inches(12.5), Inches(0.55), font_size=24, bold=True, color=C_WHITE)
    add_text(slide, "Empirical Validation on NVIDIA RTX 3050 (6 GB VRAM)  |  Duke University + I-SPY 1 Multi-Center Trial  |  nnU-Net v2 + Shannon Entropy Gate",
             Inches(0.4), Inches(0.65), Inches(12.5), Inches(0.4), font_size=12, bold=False, color=C_ACCENT)

    # 4 Top KPI Stat Cards
    kpis = [
        ("PEAK SEGMENTATION DICE", "0.8603 (86.0%)", "DUKE_001 (Duke Univ)", C_GREEN),
        ("EXTERNAL HOSPITAL DICE", "0.8162 (81.6%)", "ISPY1_1001 (Multi-Center Trial)", C_ACCENT),
        ("AVERAGE EDGE VRAM USAGE", "1.69 GB / 6.0 GB", "< 28.3% GPU ceiling utilized", C_WARN),
        ("FAILURE TRIAGE ACCURACY", "100% RECALL", "DUKE_002 caught (H = 0.5767)", C_ACCENT2)
    ]
    card_w = Inches(3.02)
    card_h = Inches(1.05)
    gap_kpi = Inches(0.18)
    for i, (label, val, sub, col) in enumerate(kpis):
        cx = Inches(0.4) + i * (card_w + gap_kpi)
        add_rect(slide, cx, Inches(1.30), card_w, card_h, C_PANEL, line_c=col, line_w=Pt(1.5))
        add_text(slide, label, cx + Inches(0.1), Inches(1.35), card_w - Inches(0.2), Inches(0.25),
                 font_size=9.5, bold=True, color=C_LIGHT_GREY, align=PP_ALIGN.CENTER)
        add_text(slide, val, cx + Inches(0.1), Inches(1.58), card_w - Inches(0.2), Inches(0.45),
                 font_size=19, bold=True, color=col, align=PP_ALIGN.CENTER)
        add_text(slide, sub, cx + Inches(0.1), Inches(2.05), card_w - Inches(0.2), Inches(0.25),
                 font_size=9, bold=False, color=C_WHITE, align=PP_ALIGN.CENTER)

    # Benchmark Table
    tbl_top = Inches(2.50)
    tbl_left = Inches(0.4)
    tbl_w = Inches(12.53)
    row_h = Inches(0.52)

    headers = [
        ("Case ID", Inches(1.2)),
        ("Clinical Center / Cohort", Inches(2.5)),
        ("DCE Phase", Inches(1.0)),
        ("Dice (DSC)", Inches(1.1)),
        ("IoU", Inches(0.9)),
        ("Recall", Inches(0.9)),
        ("Precision", Inches(0.9)),
        ("GT / Pred Vol", Inches(1.4)),
        ("Tumor Entropy", Inches(1.2)),
        ("Triage Routing", Inches(1.43))
    ]

    # Header Row
    add_rect(slide, tbl_left, tbl_top, tbl_w, row_h, C_PANEL, line_c=C_ACCENT, line_w=Pt(1))
    cur_x = tbl_left
    for hname, hw in headers:
        add_text(slide, hname, cur_x, tbl_top + Inches(0.1), hw, row_h - Inches(0.1),
                 font_size=10, bold=True, color=C_ACCENT, align=PP_ALIGN.CENTER)
        cur_x += hw

    # Table Data Rows
    y = tbl_top + row_h + Inches(0.04)
    for idx, c in enumerate(cases):
        is_failure = "REVIEW" in c["review"]
        bg_col = RGBColor(0x28, 0x15, 0x1B) if is_failure else (C_ROW_ALT if idx % 2 == 1 else C_PANEL)
        border_col = C_ACCENT2 if is_failure else (C_GREEN if c["dice"] > 0.8 else None)
        add_rect(slide, tbl_left, y, tbl_w, row_h, bg_col, line_c=border_col, line_w=Pt(1) if border_col else Pt(0))

        vols = f"{c['gt_vol']:.1f} / {c['pred_vol']:.1f} cm³"
        d_col = C_ACCENT2 if is_failure else (C_GREEN if c["dice"] > 0.8 else C_WHITE)
        ent_col = C_ACCENT2 if c["entropy"] > 0.3 else (C_GREEN if c["entropy"] < 0.15 else C_WARN)
        rev_text = "⚠️ REVIEW FLAGGED" if is_failure else "✅ AUTO ACCEPTED"
        rev_col = C_ACCENT2 if is_failure else C_GREEN

        vals = [
            (c["case_id"], Inches(1.2), C_WHITE, True),
            (c["cohort"], Inches(2.5), C_LIGHT_GREY, False),
            (f"_{c['phase']}", Inches(1.0), C_ACCENT, False),
            (f"{c['dice']:.4f}", Inches(1.1), d_col, True),
            (f"{c['iou']:.4f}", Inches(0.9), C_WHITE, False),
            (f"{c['recall']:.4f}", Inches(0.9), C_WHITE, False),
            (f"{c['precision']:.4f}", Inches(0.9), C_WHITE, False),
            (vols, Inches(1.4), C_WHITE, False),
            (f"{c['entropy']:.4f}", Inches(1.2), ent_col, True),
            (rev_text, Inches(1.43), rev_col, True)
        ]

        rx = tbl_left
        for val_str, vw, vcol, vbold in vals:
            add_text(slide, val_str, rx, y + Inches(0.1), vw, row_h - Inches(0.1),
                     font_size=10, bold=vbold, color=vcol, align=PP_ALIGN.CENTER)
            rx += vw
        y += row_h + Inches(0.04)

    # 3 Summary Insights Callouts at Bottom
    ins_top = Inches(5.45)
    ins_w = Inches(3.97)
    ins_h = Inches(1.75)
    gap_ins = Inches(0.31)

    insights = [
        ("🏥 1. External Multi-Center Generalization",
         "ISPY1_1001 represents a patient from a completely different outside hospital trial (I-SPY 1). Without retraining, MedAgent-X achieved Dice = 0.8162 and Recall = 95.8% in just 28.4s on the RTX 3050, confirming cross-scanner transferability.",
         C_ACCENT),
        ("🛡️ 2. Autonomous Failure Interception",
         "Pre-contrast scan DUKE_002 simulates clinical contrast omission. Dice fell to 0.0697, but within-tumor Shannon Entropy spiked to H = 0.5767 (> 0.30 threshold). MedAgent-X automatically intercepted the failure, raising an immediate human review flag.",
         C_ACCENT2),
        ("⚡ 3. Strict Consumer Edge Constraints",
         "Across all 5 multi-center clinical volumes, peak VRAM averaged 1,692.9 MB (strict <28.3% budget) with an average latency of 60.1s. MedAgent-X proves hospital-grade 3D segmentation runs safely on an ordinary 6 GB consumer laptop GPU.",
         C_GREEN)
    ]

    for j, (ititle, ibody, icol) in enumerate(insights):
        ix = Inches(0.4) + j * (ins_w + gap_ins)
        add_rect(slide, ix, ins_top, ins_w, ins_h, C_PANEL, line_c=icol, line_w=Pt(1.5))
        add_text(slide, ititle, ix + Inches(0.12), ins_top + Inches(0.1), ins_w - Inches(0.24), Inches(0.35),
                 font_size=11, bold=True, color=icol)
        add_text(slide, ibody, ix + Inches(0.12), ins_top + Inches(0.45), ins_w - Inches(0.24), ins_h - Inches(0.55),
                 font_size=9.5, bold=False, color=C_LIGHT_GREY)

    pptx_path = ROOT / "outputs" / "reports" / "MedAgentX_MultiCase_Benchmark_Slide.pptx"
    prs.save(str(pptx_path))
    print(f"✅ PPTX slide saved to: {pptx_path}")
except Exception as e:
    print(f"[WARNING] python-pptx export error: {e}")

# ─── 3. Generate High-Res 16:9 PNG Image using Matplotlib ────────────────────
fig = plt.figure(figsize=(16, 9), facecolor="#0A111D")
ax = fig.add_axes([0, 0, 1, 1])
ax.set_facecolor("#0A111D")
ax.axis("off")

# Header Bar
header_bg = patches.Rectangle((0, 0.86), 1, 0.14, facecolor="#131F33", edgecolor="none")
header_line = patches.Rectangle((0, 0.855), 1, 0.005, facecolor="#00D2FF", edgecolor="none")
ax.add_patch(header_bg)
ax.add_patch(header_line)

ax.text(0.03, 0.93, "MedAgent-X: Multi-Case Experimental Benchmark & Failure-Mode Triage",
        fontsize=22, fontweight="bold", color="#FFFFFF", va="center")
ax.text(0.03, 0.885, "Empirical Validation on NVIDIA RTX 3050 (6 GB VRAM)  |  Duke University + I-SPY 1 Trial  |  nnU-Net v2 + Shannon Entropy Gate",
        fontsize=11.5, color="#00D2FF", va="center")

# Top KPI Stat Cards
kpis_mp = [
    ("PEAK SEGMENTATION DICE", "0.8603 (86.0%)", "DUKE_001 (Duke Univ)", "#00E599"),
    ("EXTERNAL HOSPITAL DICE", "0.8162 (81.6%)", "ISPY1_1001 (Multi-Center)", "#00D2FF"),
    ("AVERAGE EDGE VRAM USAGE", "1.69 GB / 6.0 GB", "< 28.3% GPU ceiling utilized", "#FFBE26"),
    ("FAILURE TRIAGE ACCURACY", "100% RECALL", "DUKE_002 caught (H = 0.5767)", "#FF5C5C")
]

card_w = 0.222
card_gap = 0.017
card_x0 = 0.03
card_y = 0.70
card_h = 0.13

for i, (klabel, kval, ksub, kcol) in enumerate(kpis_mp):
    cx = card_x0 + i * (card_w + card_gap)
    card_rect = patches.FancyBboxPatch((cx, card_y), card_w, card_h,
                                      boxstyle="round,pad=0.01,rounding_size=0.015",
                                      facecolor="#131F33", edgecolor=kcol, linewidth=1.5)
    ax.add_patch(card_rect)
    ax.text(cx + card_w/2, card_y + 0.098, klabel, fontsize=9, fontweight="bold", color="#AABBCC", ha="center")
    ax.text(cx + card_w/2, card_y + 0.052, kval, fontsize=17, fontweight="bold", color=kcol, ha="center")
    ax.text(cx + card_w/2, card_y + 0.018, ksub, fontsize=8.5, color="#FFFFFF", ha="center")

# Table Background Box
tbl_y = 0.32
tbl_h = 0.355
tbl_box = patches.FancyBboxPatch((0.03, tbl_y), 0.94, tbl_h,
                                 boxstyle="round,pad=0.005,rounding_size=0.01",
                                 facecolor="#131F33", edgecolor="#00D2FF", linewidth=1.2)
ax.add_patch(tbl_box)

# Table Header Columns
col_x = [0.04, 0.13, 0.31, 0.39, 0.47, 0.54, 0.61, 0.68, 0.79, 0.89]
col_labels = ["Case ID", "Cohort / Clinical Center", "Phase", "Dice (DSC)", "IoU", "Recall", "Precision", "GT / Pred Vol", "Entropy H(v)", "Triage Decision"]

# Header bar
ax.add_patch(patches.Rectangle((0.03, tbl_y + tbl_h - 0.05), 0.94, 0.05, facecolor="#18273F", edgecolor="none"))
for x, l in zip(col_x, col_labels):
    ax.text(x, tbl_y + tbl_h - 0.025, l, fontsize=10, fontweight="bold", color="#00D2FF", va="center")

# Table Rows
row_y_starts = [tbl_y + tbl_h - 0.05 - (idx + 1) * 0.058 for idx in range(len(cases))]

for idx, c in enumerate(cases):
    ry = row_y_starts[idx]
    is_fail = "REVIEW" in c["review"]
    row_bg = "#2D151C" if is_fail else ("#18273F" if idx % 2 == 1 else "#131F33")
    ax.add_patch(patches.Rectangle((0.03, ry), 0.94, 0.054, facecolor=row_bg, edgecolor="#FF5C5C" if is_fail else "none", linewidth=1 if is_fail else 0))

    d_col = "#FF5C5C" if is_fail else ("#00E599" if c["dice"] > 0.8 else "#FFFFFF")
    ent_col = "#FF5C5C" if c["entropy"] > 0.3 else ("#00E599" if c["entropy"] < 0.15 else "#FFBE26")
    vols = f"{c['gt_vol']:.1f} / {c['pred_vol']:.1f} cm³"
    rev_str = "⚠️ REVIEW FLAGGED" if is_fail else "✅ AUTO ACCEPTED"
    rev_col = "#FF5C5C" if is_fail else "#00E599"

    row_vals = [
        (c["case_id"], "#FFFFFF", True),
        (c["cohort"], "#AABBCC", False),
        (f"_{c['phase']}", "#00D2FF", False),
        (f"{c['dice']:.4f}", d_col, True),
        (f"{c['iou']:.4f}", "#FFFFFF", False),
        (f"{c['recall']:.4f}", "#FFFFFF", False),
        (f"{c['precision']:.4f}", "#FFFFFF", False),
        (vols, "#FFFFFF", False),
        (f"{c['entropy']:.4f}", ent_col, True),
        (rev_str, rev_col, True)
    ]

    for x, (val, col, bld) in zip(col_x, row_vals):
        ax.text(x, ry + 0.027, val, fontsize=9.5, fontweight="bold" if bld else "normal", color=col, va="center")

# Bottom Insight Cards
ins_y = 0.04
ins_h = 0.25
ins_w = 0.298
ins_gap = 0.023
ins_x0 = 0.03

insights_data = [
    ("🏥 1. External Hospital Generalization",
     "ISPY1_1001 represents a patient from a completely different outside hospital trial (I-SPY 1). Without retraining, MedAgent-X achieved Dice = 0.8162 and Recall = 95.8% in just 28.4s on the RTX 3050, confirming cross-scanner transferability.",
     "#00D2FF"),
    ("🛡️ 2. Autonomous Failure Interception",
     "Pre-contrast scan DUKE_002 simulates clinical contrast omission. Dice fell to 0.0697, but within-tumor Shannon Entropy spiked to H = 0.5767 (> 0.30 threshold). MedAgent-X automatically intercepted the failure, raising an immediate human review flag.",
     "#FF5C5C"),
    ("⚡ 3. Strict Consumer Edge Constraints",
     "Across all 5 multi-center clinical volumes, peak VRAM averaged 1,692.9 MB (strict <28.3% budget) with an average latency of 60.1s. MedAgent-X proves hospital-grade 3D segmentation runs safely on an ordinary 6 GB consumer laptop GPU.",
     "#00E599")
]

for k, (ititle, ibody, icol) in enumerate(insights_data):
    ix = ins_x0 + k * (ins_w + ins_gap)
    ibox = patches.FancyBboxPatch((ix, ins_y), ins_w, ins_h,
                                  boxstyle="round,pad=0.01,rounding_size=0.015",
                                  facecolor="#131F33", edgecolor=icol, linewidth=1.5)
    ax.add_patch(ibox)
    ax.text(ix + 0.012, ins_y + ins_h - 0.035, ititle, fontsize=10.5, fontweight="bold", color=icol, va="top")
    
    # Word wrap body text
    import textwrap
    wrapped = "\n".join(textwrap.wrap(ibody, width=46))
    ax.text(ix + 0.012, ins_y + ins_h - 0.075, wrapped, fontsize=8.8, color="#AABBCC", va="top", linespacing=1.35)

png_path1 = ROOT / "outputs" / "reports" / "multicase_benchmark_slide.png"
png_path2 = ROOT / "outputs" / "presentation" / "17_multicase_benchmark_card.png"

plt.savefig(str(png_path1), dpi=200, facecolor=fig.get_facecolor(), edgecolor="none")
plt.savefig(str(png_path2), dpi=200, facecolor=fig.get_facecolor(), edgecolor="none")
plt.close(fig)

print(f"✅ High-Res Slide Images saved to:\n  - {png_path1}\n  - {png_path2}")
