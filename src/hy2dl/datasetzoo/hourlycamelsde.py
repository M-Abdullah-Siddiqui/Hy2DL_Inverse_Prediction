import numpy as np
# import necessary packages
from typing import Optional

import pandas as pd

from hy2dl.datasetzoo.camelsde import CAMELS_DE
from hy2dl.utils.config import Config


class Hourly_CAMELS_DE(CAMELS_DE):
    """
     Class to process hourly data in similar format as the CAMELS DE dataset.

    Parameters
    ----------
     cfg : Config
         Configuration file.
     time_period : {'training', 'validation', 'testing'}
         Defines the period for which the data will be loaded..
    gauge_id : Optional[str | list[str]], default=None
        Id of gauge(s) to be loaded.
    """

    def __init__(
        self,
        cfg: Config,
        time_period: str,
        gauge_id: Optional[str | list[str]] = None,
    ):
        # Run the __init__ method of BaseDataset class, where the data is processed
        super(Hourly_CAMELS_DE, self).__init__(cfg=cfg, time_period=time_period, gauge_id=gauge_id)

    def _read_data(self, gauge_id: str) -> pd.DataFrame:
        """Read the catchments` timeseries

        Parameters
        ----------
        gauge_id : str
            identifier of the basin.

        Returns
        -------
        df: pd.DataFrame
            Dataframe with the catchments` timeseries
        """
        # Read hourly data
        path_timeseries = self.cfg.path_data / "timeseries" / f"CAMELS_DE_1h_hydromet_timeseries_{gauge_id}.csv"

        # load time series
        df = pd.read_csv(path_timeseries, index_col="date", parse_dates=["date"])

        # Add lead discharge columns: at time t, each column holds the discharge value
        # that occurs N hours in the future (t + N). A negative shift pulls future rows
        # backward to align with the current timestep.
        lead_hours = [12, 24, 36, 48]
        base_discharge_col = "discharge_spec_obs"
        for lead in lead_hours:
            df[f"discharge_lead_{lead}h"] = df[base_discharge_col].shift(-lead)

        # Seasonality features (sin/cos encoding, so 31 Dec and 1 Jan are close to each other).
        # Only used when listed in dynamic_input.
        time_index = pd.to_datetime(df.index)
        day_of_year = time_index.dayofyear.values - 1  # 0 ... 365
        hour_of_year = day_of_year * 24 + time_index.hour.values  # 0 ... 8783
        df["doy_sin"] = np.sin(2 * np.pi * day_of_year / 365.25)
        df["doy_cos"] = np.cos(2 * np.pi * day_of_year / 365.25)
        df["hoy_sin"] = np.sin(2 * np.pi * hour_of_year / 8766.0)
        df["hoy_cos"] = np.cos(2 * np.pi * hour_of_year / 8766.0)
        # Plain-number time columns (no sin/cos): hour of year and hour of day
        df["hoy"] = hour_of_year.astype("float32")  # 0 ... 8759 / 8783
        df["hod"] = time_index.hour.values.astype("float32")  # 0 ... 23

        # Future context window (used by the BiLSTM and its unidirectional control).
        # Shift every dynamic INPUT column by -F hours, so that at row t the inputs come from t+F.
        # A window ending at row t (target at t) then spans [t-(L-F)+1, t+F]: past AND future context.
        # Targets are not shifted. F = 0 (default) leaves everything unchanged.
        future_shift = self.cfg.future_shift
        if future_shift > 0:
            input_cols = list(dict.fromkeys(c for c in self._dynamic_input_names() if c in df.columns))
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

    def _fill_precipitation_gaps(self, df):
        """
        CAMELS-DE-1h already contains gap-filled precipitation data, instead of using the entirely gap-filled data, we could
        also fill the gaps with different strategies, e.g. based on gap length.

        Parameters
        ----------
        df: pd.DataFrame
            Dataframe with the catchments` timeseries

        Returns
        -------
        df: pd.DataFrame
            Dataframe with the catchments` timeseries with the gaps filled
        """
        raise NotImplementedError(
            "This method is not implemented yet. Would be possible to fill gaps with different strategies, e.g. based on gap length."
        )