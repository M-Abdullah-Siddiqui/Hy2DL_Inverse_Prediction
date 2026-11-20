"""
Add seasonality features to src/hy2dl/datasetzoo/hourlycamelsde.py

New columns (computed from the timestamp of every hour, available to any config):
    doy_sin, doy_cos   day of year   (period 365.25 days)
    hoy_sin, hoy_cos   hour of year  (period 365.25 * 24 = 8766 hours)

They are only used by a run if they are listed in its config's dynamic_input, so all existing
configs and results are unaffected. With future_shift > 0 they are shifted together with the other
inputs, so every position in the window carries the calendar time of its own data.

A backup is saved as hourlycamelsde.py.bak_pre_season. Safe to run twice.

Usage (from Hy2DL-Testing/):  python3 apply_season_patch.py
"""

import shutil
import sys
from pathlib import Path

TARGET = Path("src/hy2dl/datasetzoo/hourlycamelsde.py")

ANCHOR = '            df[f"discharge_lead_{lead}h"] = df[base_discharge_col].shift(-lead)\n'
ADDITION = '''
        # Seasonality features (sin/cos encoding, so 31 Dec and 1 Jan are close to each other).
        # Only used when listed in dynamic_input.
        time_index = pd.to_datetime(df.index)
        day_of_year = time_index.dayofyear.values - 1  # 0 ... 365
        hour_of_year = day_of_year * 24 + time_index.hour.values  # 0 ... 8783
        df["doy_sin"] = np.sin(2 * np.pi * day_of_year / 365.25)
        df["doy_cos"] = np.cos(2 * np.pi * day_of_year / 365.25)
        df["hoy_sin"] = np.sin(2 * np.pi * hour_of_year / 8766.0)
        df["hoy_cos"] = np.cos(2 * np.pi * hour_of_year / 8766.0)
'''
MARKER = 'df["doy_sin"]'

# Fix for multi-frequency + future_shift: the same variable can be listed for several frequencies
# (1W, 1D, 1h); shift each column only once.
SHIFT_OLD = "            input_cols = [c for c in self._dynamic_input_names() if c in df.columns]\n"
SHIFT_NEW = "            input_cols = list(dict.fromkeys(c for c in self._dynamic_input_names() if c in df.columns))\n"


def main():
    if not TARGET.exists():
        sys.exit("Run this from the project root (the folder that contains src/hy2dl).")
    text = TARGET.read_text()
    if MARKER in text and SHIFT_NEW in text:
        print(f"  already patched: {TARGET}")
        return
    if SHIFT_OLD not in text and SHIFT_NEW not in text:
        sys.exit(f"  STOP: future_shift code not found in {TARGET} (apply_bilstm_patch.py first). Nothing changed.")

    new = text
    if MARKER not in new:
        if new.count(ANCHOR) != 1:
            sys.exit(f"  STOP: expected the discharge_lead line once in {TARGET}, found {new.count(ANCHOR)}. Nothing changed.")
        new = new.replace(ANCHOR, ANCHOR + ADDITION)
    new = new.replace(SHIFT_OLD, SHIFT_NEW)
    if "import numpy as np" not in new:
        new = "import numpy as np\n" + new

    bak = TARGET.with_suffix(".py.bak_pre_season")
    if not bak.exists():
        shutil.copy2(TARGET, bak)
    TARGET.write_text(new)
    print(f"  patched: {TARGET}  (backup: {bak.name})")


if __name__ == "__main__":
    main()
