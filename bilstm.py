from typing import Any

import torch
import torch.nn as nn

from hy2dl.modelzoo import get_head
from hy2dl.modelzoo.inputlayer import InputLayer
from hy2dl.utils.config import Config


class BiLSTM(nn.Module):
    """Bidirectional LSTM for the inverse (discharge -> precipitation) task.

    The forward direction reads the past up to the target hour, the backward direction reads the future
    (e.g. the discharge response) back to the target hour. Their outputs at the target hour are concatenated
    and passed to the head.

    Use together with `future_shift: F` in the config: the dataset then places the target hour F steps before
    the end of the window, and this model reads its output at that position (index -(F+1)).

    Size: each direction has hidden_size // 2 units, so the concatenated state has `hidden_size` units and the
    same head as CudaLSTM is used. This keeps the parameter count close to the unidirectional model.

    Parameters
    ----------
    cfg : Config
        Configuration object containing model hyperparameters and settings.
    """

    def __init__(self, cfg: Config):
        super().__init__()

        if cfg.forecast_signals:
            raise NotImplementedError("BiLSTM is for simulation/inverse runs only (no forecast inputs).")
        if cfg.hidden_size % 2 != 0:
            raise ValueError("BiLSTM needs an even `hidden_size` (it is split across the two directions).")

        self.emb_hc = InputLayer(cfg)
        self.hidden_per_direction = cfg.hidden_size // 2

        self.lstm = nn.LSTM(
            input_size=self.emb_hc.output_size,
            hidden_size=self.hidden_per_direction,
            batch_first=True,
            bidirectional=True,
        )

        self.dropout = nn.Dropout(p=cfg.dropout_rate)
        self.predict_last_n = cfg.predict_last_n
        self.future_shift = cfg.future_shift

        self.head = get_head(cfg=cfg)  # expects cfg.hidden_size = 2 * hidden_per_direction

        self._reset_parameters(cfg=cfg)

    def _reset_parameters(self, cfg: Config):
        """Forget-gate bias initialisation, for both directions (same as CudaLSTM)."""
        if cfg.initial_forget_bias is not None:
            h = self.hidden_per_direction
            self.lstm.bias_hh_l0.data[h : 2 * h] = cfg.initial_forget_bias
            self.lstm.bias_hh_l0_reverse.data[h : 2 * h] = cfg.initial_forget_bias

    def forward(self, sample: dict[str, Any]) -> dict[str, torch.Tensor]:
        """Forward pass.

        Returns the head output for the last `predict_last_n` target steps, which sit `future_shift`
        steps before the end of the input window.
        """
        x_lstm = self.emb_hc(sample)  # (B, L, E)
        hs, _ = self.lstm(x_lstm)  # (B, L, hidden_size) = [forward | backward]

        seq_len = hs.shape[1]
        end = seq_len - self.future_shift  # position after the target hour
        hs = hs[:, end - self.predict_last_n : end, :]
        hs = self.dropout(hs)

        return self.head(hs)
