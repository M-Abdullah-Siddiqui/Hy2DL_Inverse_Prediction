"""
Add the BiLSTM model and the `future_shift` option to your Hy2DL code.

What it does (from the project root, Hy2DL-Testing/):
  1. copies bilstm.py            -> src/hy2dl/modelzoo/bilstm.py
  2. src/hy2dl/modelzoo/factory.py         : registers model "bilstm"
  3. src/hy2dl/utils/config.py             : adds config key `future_shift` (default 0)
  4. src/hy2dl/datasetzoo/hourlycamelsde.py: shifts inputs by -future_shift when it is > 0

With future_shift = 0 (all your existing configs) nothing changes - old runs behave exactly as before.
Every edited file is backed up first as <file>.bak_pre_bilstm. Safe to run twice (already-patched files are skipped).

Usage:  python3 apply_bilstm_patch.py
"""

import shutil
import sys
from pathlib import Path

SRC = Path("src/hy2dl")
HERE = Path(__file__).resolve().parent


def backup(path: Path):
    bak = path.with_suffix(path.suffix + ".bak_pre_bilstm")
    if not bak.exists():
        shutil.copy2(path, bak)


def replace_once(path: Path, old: str, new: str, marker: str):
    text = path.read_text()
    if marker in text:
        print(f"  already patched: {path}")
        return
    n = text.count(old)
    if n != 1:
        sys.exit(f"  STOP: expected the anchor text once in {path}, found it {n} times. Nothing changed in this file.")
    backup(path)
    path.write_text(text.replace(old, new))
    print(f"  patched: {path}")


def main():
    if not SRC.is_dir():
        sys.exit("Run this from the project root (the folder that contains src/hy2dl).")

    # 1. model file
    target = SRC / "modelzoo" / "bilstm.py"
    if target.exists():
        print(f"  already present: {target}")
    else:
        shutil.copy2(HERE / "bilstm.py", target)
        print(f"  added: {target}")

    # 2. factory
    replace_once(
        SRC / "modelzoo" / "factory.py",
        old='    from hy2dl.modelzoo.cudalstm import CudaLSTM\n',
        new='    from hy2dl.modelzoo.bilstm import BiLSTM\n    from hy2dl.modelzoo.cudalstm import CudaLSTM\n',
        marker="from hy2dl.modelzoo.bilstm import BiLSTM",
    )
    replace_once(
        SRC / "modelzoo" / "factory.py",
        old='"cudalstm": CudaLSTM,',
        new='"cudalstm": CudaLSTM, "bilstm": BiLSTM,',
        marker='"bilstm": BiLSTM',
    )

    # 3. config key
    replace_once(
        SRC / "utils" / "config.py",
        old='''    @property
    def forecast_input(self) -> list[str] | dict[str, list[str]]:
        return self._cfg.get("forecast_input", [])
''',
        new='''    @property
    def forecast_input(self) -> list[str] | dict[str, list[str]]:
        return self._cfg.get("forecast_input", [])

    @property
    def future_shift(self) -> int:
        """Hours of future context inside the input window (inverse task only).

        All dynamic inputs are shifted by -future_shift, so the window that ends at target time t covers
        [t - (seq_length - future_shift) + 1, t + future_shift]. Default 0 = original behaviour.
        """
        return int(self._cfg.get("future_shift", 0))
''',
        marker="def future_shift",
    )

    # 4. dataset shift
    replace_once(
        SRC / "datasetzoo" / "hourlycamelsde.py",
        old='''            df[f"discharge_lead_{lead}h"] = df[base_discharge_col].shift(-lead)

        return df
''',
        new='''            df[f"discharge_lead_{lead}h"] = df[base_discharge_col].shift(-lead)

        # Future context window (used by the BiLSTM and its unidirectional control).
        # Shift every dynamic INPUT column by -F hours, so that at row t the inputs come from t+F.
        # A window ending at row t (target at t) then spans [t-(L-F)+1, t+F]: past AND future context.
        # Targets are not shifted. F = 0 (default) leaves everything unchanged.
        future_shift = self.cfg.future_shift
        if future_shift > 0:
            input_cols = [c for c in self._dynamic_input_names() if c in df.columns]
            df[input_cols] = df[input_cols].shift(-future_shift)

        return df

    def _dynamic_input_names(self) -> list[str]:
        """Flat list of all dynamic input variable names, whatever the config layout (list / dict / nested dict)."""
        di = self.cfg.dynamic_input
        if isinstance(di, list):
            return list(di)
        names = []
        for v in di.values():
            if isinstance(v, dict):
                for vv in v.values():
                    names.extend(vv)
            else:
                names.extend(v)
        return names
''',
        marker="def _dynamic_input_names",
    )

    print("\nDone. Check:  python3 -c \"from hy2dl.modelzoo import get_model_registry; print(get_model_registry().keys())\"")


if __name__ == "__main__":
    main()
