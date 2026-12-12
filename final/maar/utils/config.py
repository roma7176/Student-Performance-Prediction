"""Project-wide constants: palette, file paths, labels and the settings copied from the notebook."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
ASSETS_DIR = ROOT / "assets"

# ---- Presentation palette (the only colours used in the app) ---------------
NAVY = "#102B53"        # sidebar, headings, primary sections
STEEL = "#4E7AB1"       # primary buttons, charts, highlights
SLATE = "#50698D"       # secondary elements
SOFT_BLUE = "#7D9FC0"   # chart accents, cards
LAVENDER = "#CEB5D4"    # special highlights
OFF_WHITE = "#F3F4F9"   # page background
WHITE = "#FFFFFF"       # cards and content surfaces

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

CLASS_COLORS = {"Low": LAVENDER, "Medium": SOFT_BLUE, "High": NAVY}
