"""
Publication-grade Matplotlib styling for bilingual (CN + EN) electrical engineering journals.
Supports both Chinese core/EI journals (using Noto Sans CJK SC) and IEEE/Elsevier SCI journals.
"""

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager

# Journal-friendly, colorblind-accessible palette
PALETTE = {
    "green": "#1B9E77",
    "yellow": "#E6AB02",
    "red": "#D95F02",
    "red_strong": "#C0392B",
    "blue": "#2B5C8F",
    "navy": "#1D3557",
    "teal": "#2A9D8F",
    "purple": "#6C5CE7",
    "gray": "#636E72",
    "light_gray": "#DFE6E9",
    "orange": "#E76F51",
}


def configure_style(lang: str = "en") -> None:
    """Configure Matplotlib rcParams for crisp IEEE / Chinese EI journal figures."""
    # Register Noto CJK fonts if available
    cjk_paths = [
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSerifCJK-Bold.ttc",
    ]
    for p in cjk_paths:
        try:
            font_manager.fontManager.addfont(p)
        except Exception:
            pass

    if lang == "cn":
        font_family = ["Noto Sans CJK SC", "DejaVu Sans", "sans-serif"]
    else:
        font_family = ["DejaVu Sans", "Noto Sans CJK SC", "sans-serif"]

    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": font_family,
        "axes.unicode_minus": False,
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 8.5,
        "figure.titlesize": 12,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.08,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "grid.linestyle": "--",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "lines.linewidth": 1.8,
    })
