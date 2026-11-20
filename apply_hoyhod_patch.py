"""
Add two plain-number time columns to src/hy2dl/datasetzoo/hourlycamelsde.py

    hoy   hour of year   0 ... 8759 (normal year) / 8783 (leap year)
    hod   hour of day    0 ... 23

No sine/cosine encoding. Hy2DL standardizes them like every other input.
They are only used by runs that list them in dynamic_input, so existing configs and results are unaffected.
Needs apply_season_patch.py to be applied first. Backup: hourlycamelsde.py.bak_pre_hoyhod. Safe to run twice.

Usage (from Hy2DL-Testing/):  python3 apply_hoyhod_patch.py
"""

import shutil
import sys
from pathlib import Path

TARGET = Path("src/hy2dl/datasetzoo/hourlycamelsde.py")
ANCHOR = '        df["hoy_cos"] = np.cos(2 * np.pi * hour_of_year / 8766.0)\n'
ADDITION = '''        # Plain-number time columns (no sin/cos): hour of year and hour of day
        df["hoy"] = hour_of_year.astype("float32")  # 0 ... 8759 / 8783
        df["hod"] = time_index.hour.values.astype("float32")  # 0 ... 23
'''
MARKER = 'df["hod"]'


def main():
    if not TARGET.exists():
        sys.exit("Run this from the project root (the folder that contains src/hy2dl).")
    text = TARGET.read_text()
    if MARKER in text:
        print(f"  already patched: {TARGET}")
        return
    if text.count(ANCHOR) != 1:
        sys.exit(f"  STOP: seasonality patch not found in {TARGET} (run apply_season_patch.py first). Nothing changed.")
    bak = TARGET.with_suffix(".py.bak_pre_hoyhod")
    if not bak.exists():
        shutil.copy2(TARGET, bak)
    TARGET.write_text(text.replace(ANCHOR, ANCHOR + ADDITION))
    print(f"  patched: {TARGET}  (backup: {bak.name})")


if __name__ == "__main__":
    main()
