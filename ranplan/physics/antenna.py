"""Antenna models.

Element and array patterns follow 3GPP TR 38.901 Table 7.3-1, which is the
reference model for sector antennas in 5G/6G system-level studies.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PanelPattern:
    """Uniform rectangular panel of TR 38.901 elements.

    Angles are in degrees, gains in dB. ``rows``/``cols`` scale the peak gain by
    the array factor of a boresight-steered panel; the beam is not electrically
    steered, so mechanical azimuth and downtilt fully define the orientation.
    """

    peak_gain_dbi: float = 8.0
    hpbw_az: float = 65.0
    hpbw_el: float = 65.0
    front_to_back_db: float = 30.0
    max_sidelobe_db: float = 30.0
    rows: int = 1
    cols: int = 1

    @property
    def array_gain_db(self) -> float:
        return 10.0 * np.log10(self.rows * self.cols)

    def gain_db(
        self,
        azimuth: np.ndarray,
        elevation: np.ndarray,
        boresight_az: float = 0.0,
        downtilt: float = 0.0,
    ) -> np.ndarray:
        """Directional gain toward (azimuth, elevation) for a given orientation.

        ``azimuth`` is measured counter-clockwise from +x, ``elevation`` is
        positive above the horizon. ``downtilt`` is positive below the horizon,
        matching operator convention.
        """
        d_az = _wrap180(np.asarray(azimuth, dtype=float) - boresight_az)
        d_el = np.asarray(elevation, dtype=float) + downtilt

        horizontal = -np.minimum(12.0 * (d_az / self.hpbw_az) ** 2, self.front_to_back_db)
        vertical = -np.minimum(12.0 * (d_el / self.hpbw_el) ** 2, self.max_sidelobe_db)
        combined = -np.minimum(-(horizontal + vertical), self.max_sidelobe_db)
        return self.peak_gain_dbi + self.array_gain_db + combined

    def gain_linear(self, *args, **kwargs) -> np.ndarray:
        return 10.0 ** (self.gain_db(*args, **kwargs) / 10.0)


@dataclass(frozen=True)
class IsotropicPattern:
    """Reference pattern used to isolate propagation from antenna directivity."""

    peak_gain_dbi: float = 0.0

    def gain_db(self, azimuth, elevation, boresight_az=0.0, downtilt=0.0) -> np.ndarray:
        return np.full(np.shape(azimuth), self.peak_gain_dbi, dtype=float)

    def gain_linear(self, *args, **kwargs) -> np.ndarray:
        return 10.0 ** (self.gain_db(*args, **kwargs) / 10.0)


def _wrap180(angle: np.ndarray) -> np.ndarray:
    return (angle + 180.0) % 360.0 - 180.0
