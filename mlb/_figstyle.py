"""Shared figure palette and typography.

The ordinal ramp (black -> lighter blue, luminance strictly increasing) used by
Figures 1 and 2 of the article (envelope_figure.py, series_figure.py) and by the plot of
size_figure.py (indexed
by the break count m), which the texts do not print.
"""
import contextlib

BLACK = "#000000"

ORDINAL_RAMP = [
    dict(color=BLACK,      ls="-",  marker="o", ms=4.5),
    dict(color="#08306B",  ls="--", marker="s", ms=4.5),
    dict(color="#2171B5",  ls="-.", marker="^", ms=4.5),
    dict(color="#6BAED6",  ls=":",  marker="D", ms=4.0),
]

# --- house rcParams ------------------------------------------------------------
# The typography of the figures, applied by envelope_figure.py, series_figure.py and
# size_figure.py before they draw (nothing is applied on import). Figures 1 and 2 are
# drawn at the width the article prints them (TEXT_WIDTH_IN times the fraction of
# \linewidth of their \includegraphics), so a size in points here is the size in print;
# no printed text is below 7 pt, the sub- and superscripts included (printed_indices).
# The font is Arial where it is installed and otherwise the first of Helvetica,
# Liberation Sans (the usual case on Linux) and DejaVu Sans (matplotlib's own) that is,
# for the text and, through the custom mathtext set, for the mathematics; font_used()
# names it. The PDF embeds the fonts as CID TrueType (Type 42), the EPS as Type 3
# outlines (save_print).
TEXT_WIDTH_IN = 6.27       # the text width of the article: A4 with 1 in margins
MIN_PRINTED_PT = 7.0
SANS = ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"]
HOUSE_RCPARAMS = {
    "font.family": "sans-serif", "font.sans-serif": SANS,
    "mathtext.fontset": "custom", "mathtext.rm": "sans", "mathtext.it": "sans:italic",
    "mathtext.bf": "sans:bold", "mathtext.sf": "sans",
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5, "savefig.dpi": 300, "axes.linewidth": 0.7,
    "pdf.fonttype": 42,   # the PDF embeds the fonts as CID TrueType
}


def apply_house_rcparams():
    """Apply HOUSE_RCPARAMS to matplotlib (call before drawing)."""
    import matplotlib
    matplotlib.rcParams.update(HOUSE_RCPARAMS)


def font_used():
    """The family matplotlib resolves for the text (Arial where it is installed)."""
    from matplotlib import font_manager
    return font_manager.FontProperties(
        fname=font_manager.findfont(font_manager.FontProperties(family=["sans-serif"]))
    ).get_name()


def _glyph_sizes(t):
    """The font sizes, in points, of the glyphs of the text t: its font size, and for a
    text with mathematics ($...$) the size of every glyph of its mathtext layout, so that
    a sub- or superscript counts at the size it is drawn."""
    from matplotlib.mathtext import MathTextParser
    s, ismath = t._preprocess_math(t.get_text())
    if ismath != True:  # noqa: E712 (ismath may be "TeX")
        return [t.get_fontsize()]
    glyphs = MathTextParser("path").parse(s, 72, t.get_fontproperties()).glyphs
    return [g[1] for g in glyphs] or [t.get_fontsize()]


def smallest_text_pt(fig):
    """The smallest size, in points, of the glyphs of the visible non-empty texts of fig,
    sub- and superscripts included."""
    sizes = [x for t in fig.findobj(
        match=lambda a: hasattr(a, "get_fontsize") and hasattr(a, "get_text"))
        if t.get_visible() and t.get_text() for x in _glyph_sizes(t)]
    return min(sizes)


@contextlib.contextmanager
def printed_indices(line_pt):
    """Within the block, mathtext draws a sub- or superscript of a line of line_pt points
    at MIN_PRINTED_PT (7 pt) instead of its default 70% (5.25 pt for a 7.5 pt line):
    matplotlib's scale factor of the script level (matplotlib._mathtext.SHRINK_FACTOR,
    0.7) is MIN_PRINTED_PT / line_pt within the block, and matplotlib's caches of
    mathtext layouts and text metrics are emptied on entry and on exit, so that no layout
    of the other factor is reused. Draw and save the figure inside the block."""
    from matplotlib import _mathtext, mathtext, text
    old = _mathtext.SHRINK_FACTOR

    def clear():
        mathtext.MathTextParser._parse_cached.cache_clear()
        text._get_text_metrics_with_cache_impl.cache_clear()
    _mathtext.SHRINK_FACTOR = max(old, MIN_PRINTED_PT / line_pt)
    clear()
    try:
        yield
    finally:
        _mathtext.SHRINK_FACTOR = old
        clear()


def save_print(fig, pdf_path):
    """Save fig as PDF (no creation date) and, beside it, as EPS (its creation date
    fixed at the epoch, SOURCE_DATE_EPOCH = 0, so that the file does not depend on the
    time of the run); asserts that no glyph, sub- and superscripts included, is below
    MIN_PRINTED_PT. Returns the paths.

    The EPS embeds the fonts as Type 3 outlines: with Arial as Type 42, Ghostscript
    10.07 draws none of the text of matplotlib 3.10's EPS, while the Type 3 outlines
    draw as in the PDF."""
    import os

    import matplotlib
    small = smallest_text_pt(fig)
    if small < MIN_PRINTED_PT - 1e-9:
        raise ValueError(f"a text of {small} pt, below {MIN_PRINTED_PT} pt in print")
    fig.savefig(pdf_path, metadata={"CreationDate": None})
    eps_path = os.path.splitext(pdf_path)[0] + ".eps"
    old = os.environ.get("SOURCE_DATE_EPOCH")
    os.environ["SOURCE_DATE_EPOCH"] = "0"
    try:
        with matplotlib.rc_context({"ps.fonttype": 3}):
            fig.savefig(eps_path, format="eps")
    finally:
        if old is None:
            del os.environ["SOURCE_DATE_EPOCH"]
        else:
            os.environ["SOURCE_DATE_EPOCH"] = old
    return pdf_path, eps_path
