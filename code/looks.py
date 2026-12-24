"""Three looks for the report charts. Colour always means the same thing:
smart = weekly re-hedging, simple = hedges set once, asia / europe = the two markets."""
import glob
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
for f in glob.glob("/usr/share/texmf/fonts/opentype/public/lm/lmroman10-regular.otf") + glob.glob("/usr/share/texmf/fonts/opentype/public/lm/lmromandemi10-regular.otf"):
    fm.fontManager.addfont(f)

LOOKS = {
    "chart": dict(name="Sea chart", bg="#FBF6EA", ink="#14304A", smart="#0F5E7C", simple="#D5573B", asia="#0F5E7C", europe="#C08A2B", mute="#7C8578", grid="#E6DEC9", steps=["#C9DDE0", "#7FB0BD", "#3D83A0", "#0F5E7C"], neg=["#F3CDBE", "#D5573B"]),
    "page": dict(name="Sea chart on white, for the report", bg="#FFFFFF", ink="#14304A", smart="#0F5E7C", simple="#D5573B", asia="#0F5E7C", europe="#C08A2B", mute="#6F7A72", grid="#E4E4DF", steps=["#C9DDE0", "#7FB0BD", "#3D83A0", "#0F5E7C"], neg=["#F3CDBE", "#D5573B"]),
    "flame": dict(name="Gas flame", bg="#FFFFFF", ink="#1B1B2F", smart="#2446C8", simple="#F07818", asia="#2446C8", europe="#F07818", mute="#74747E", grid="#E9E9EE", steps=["#D3DBFA", "#93A6F0", "#5570DE", "#2446C8"], neg=["#FCDDC0", "#F07818"]),
    "night": dict(name="Night shipping", bg="#0E1A2B", ink="#F1EDE2", smart="#54D2C8", simple="#FF8A5C", asia="#54D2C8", europe="#F5C45E", mute="#9FB0C0", grid="#22344B", steps=["#1D4353", "#2A7480", "#3EA6A6", "#54D2C8"], neg=["#5A3A3A", "#FF8A5C"]),
}


def use(look):
    c = LOOKS[look]
    plt.rcParams.update({"font.family": "LM Roman 10", "font.size": 12, "pdf.fonttype": 42, "figure.facecolor": c["bg"], "axes.facecolor": c["bg"], "savefig.facecolor": c["bg"],
        "text.color": c["ink"], "axes.labelcolor": c["ink"], "xtick.color": c["mute"], "ytick.color": c["mute"], "axes.edgecolor": c["mute"], "axes.spines.top": False, "axes.spines.right": False,
        "axes.unicode_minus": False, "lines.solid_capstyle": "round"})
    return c


BOLD = dict(fontfamily="LM Roman Demi 10")
