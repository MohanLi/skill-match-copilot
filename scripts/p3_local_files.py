"""Locate the private inputs listed in the public study manifest."""
from pathlib import Path


GAP = Path("results/p3_verifier/p3_verifier_gap.md")
CLAUDE = GAP.with_name("p3_verifier_labels_claude.json")
CODEX = GAP.with_name("p3_verifier_labels_codex.xlsx")
CALIBRATION = Path("data/labels_ext/calibration")


def add_local_files_argument(parser, *, required=True):
    parser.add_argument("--local-files", type=Path, required=required, metavar="DIR",
                        help="Directory containing private inputs at the paths listed in LOCAL_FILES.md.")


def local_file(root, relative):
    path = root / relative
    if not path.is_file():
        raise SystemExit(f"Missing local study file: {path}. See results/p3_verifier/LOCAL_FILES.md.")
    return path
