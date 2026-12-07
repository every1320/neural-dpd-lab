"""Absolute power calibration and EVM unit helpers.

The OpenDPD I/Q files are normalised (peak |x| = 1), so they carry no absolute power.
APA_200MHz was captured on a 3.5 GHz GaN Doherty PA (Ampleon AR211132) at 41.2 dBm
average output power, P1dB 46.5 dBm, P3dB 50 dBm (OpenDPDv2 paper, arXiv:2507.06849,
Table I / Sec. IV-B). Its nominal-drive, no-DPD output is therefore pinned to 41.2 dBm.

The physics PAs have no physical scale. They are mapped to the same 41.2 dBm nominal
point so the plots share one x-axis; this is an assumption, stated wherever it is used.
"""
import numpy as np

NOMINAL_POUT_DBM = 41.2
POUT_SOURCE = {
    "APA_200MHz": "measured: 41.2 dBm avg at nominal drive (OpenDPDv2, Ampleon GaN Doherty, 3.5 GHz)",
    "APA_200MHz_b": "same device as APA_200MHz; absolute power of this capture not published",
}
P1DB_DBM, P3DB_DBM = 46.5, 50.0


def pout_dbm(rel_db, ds):
    """Relative output power (dB vs no-DPD at nominal) -> dBm."""
    return np.asarray(rel_db, dtype=float) + NOMINAL_POUT_DBM


def is_assumed_scale(ds):
    return ds.startswith("PHY-")


def evm_db(pct):
    """EVM in % -> dB (20*log10(EVM_rms))."""
    return 20 * np.log10(np.asarray(pct, dtype=float) / 100.0)


EVM_SPEC_PCT = 3.5                       # 3GPP BS, 256QAM
EVM_SPEC_DB = float(evm_db(EVM_SPEC_PCT))  # = -29.1 dB
ACLR_SPEC_DBC = -45.0
