"""Project-wide constants: palette, file paths, labels and the settings copied from the notebook."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
ASSETS_DIR = ROOT / "assets"

# ---- Presentation palette: the single source of truth for every colour in the app ----------
# charts.py reads these names, ui.inject_css() turns them into CSS variables for assets/style.css,
# and .streamlit/config.toml repeats the same hex values (Streamlit reads that file before Python runs).
NAVY = "#142B3B"            # primary deep navy: sidebar, hero, table headers, chart tooltips
TEAL_DARK = "#1D4650"       # secondary dark teal: buttons, active menu item, hover on dark tables
TEAL = "#4F8A83"            # accent muted teal: main chart colour, tab underline, focus
GOLD = "#D6A86C"            # highlight muted gold: second chart colour, callouts, result pill
IVORY = "#F3F1EA"           # main page background, text on dark surfaces
SURFACE_DARK = "#253746"    # dark tables and other dark surfaces
TEXT = "#1C2933"            # main text
TEXT_MUTED = "#687781"      # secondary text
WHITE = "#FFFFFF"           # light surface: cards, charts, inputs
BORDER = "#DCE2E2"          # borders and chart gridlines
BLUE_GRAY = "#8FA6B3"       # fifth chart colour, secondary text on navy
TABLE_TEXT_MUTED = "#C5D0D5"  # secondary text on dark tables

CSS_PALETTE = {
    "navy": NAVY, "teal-dark": TEAL_DARK, "teal": TEAL, "gold": GOLD, "ivory": IVORY,
    "surface-dark": SURFACE_DARK, "text": TEXT, "text-muted": TEXT_MUTED, "white": WHITE,
    "border": BORDER, "blue-gray": BLUE_GRAY, "table-text-muted": TABLE_TEXT_MUTED,
}

# ---- Notebook settings (copied from the notebook, do not change) ------------
RANDOM_STATE = 42
SUBJECTS = {
    "Mathematics": {"file": "clean_mat.csv", "short": "Math"},
    "Portuguese": {"file": "clean_por.csv", "short": "Portuguese"},
}
SUBJECT_NAMES = list(SUBJECTS.keys())

TARGET = "G3"
GRADE_BINS = [-1, 9, 14, 20]
CLASS_NAMES = ["Low", "Medium", "High"]
CLASS_RANGES = {"Low": "G3 0-9", "Medium": "G3 10-14", "High": "G3 15-20"}

NOMINAL_COLUMNS = ["Mjob", "Fjob", "reason", "guardian"]
NOMINAL_CATEGORIES = {
    "Mjob": [0, 1, 2, 3, 4],
    "Fjob": [0, 1, 2, 3, 4],
    "reason": [0, 1, 2, 3],
    "guardian": [0, 1, 2],
}

REG_TEST_SIZE = 0.2          # Part 3
CLS_TEST_SIZE = 0.25         # Part 4 (stratified)
CLUSTER_FEATURES = [
    "age", "studytime", "failures", "absences", "traveltime", "famrel",
    "freetime", "goout", "Dalc", "Walc", "health", "G1", "G2",
]
PROFILE_FEATURES = ["G1", "G2", "G3", "studytime", "failures", "absences"]

CLASS_COLORS = {"Low": GOLD, "Medium": TEAL, "High": NAVY}   # light to dark, so the order stays readable
