"""
hybrid_match.py

Import and call:
    from hybrid_match import get_match

    mismatch, idx, phase = get_match(code="0069", M=70.0, iota=0.5, DL=1000.0,
                                     approximant="IMRPhenomXP")
    mismatch, idx, phase = get_match(code="0069", M=70.0, iota=0.5, DL=1000.0,
                                     approximant="teobresums", ecc=0.1)

Returns (1 - match, idx, phase).
Pass return_waveforms=True to additionally get (hp_hybrid, hp_model).
"""

import h5py
import numpy as np
import scipy.interpolate
import sxs

import pycbc.waveform
from pycbc.waveform import waveform_modes, get_td_waveform
from pycbc.types.timeseries import TimeSeries
from pycbc.filter import match
from pycbc.psd import aLIGOZeroDetHighPower
from lal import C_SI, PC_SI, MTSUN_SI

__all__ = ["get_match"]

BASE = "/home/rohanroy/EccHybAnalysis/new_hybrids"
SAMPLE_RATE = 4096
LOW_FREQUENCY_CUTOFF = 20.0
XREF_DEFAULT = 0.0337

PHENOM = "IMRPhenomXP"
DALI = "teobresums"    # name registered with pycbc

_teobresums_registered = False


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------
def hyb_wf(code):
    """Return the HDF5 filename for the hybrid waveform."""
    return f"{BASE}/{code}_Ebersold_EccTD_22_hyb_final.h5"


def M_by_R(total_mass, dist):
    """Return M/R in dimensionless units (M in solar masses, dist in Mpc)."""
    dist_in_m = dist * PC_SI * 10**6
    mass_in_m = total_mass * MTSUN_SI * C_SI
    return mass_in_m / dist_in_m


def _get_q(code, q=None):
    """Return mass ratio; load from SXS metadata if not supplied."""
    if q is None:
        sim = sxs.load(f"SXS:BBH:{code}v2.0")
        q = sim.metadata.reference_mass_ratio
    return q


def _f_ref(M, xref):
    """Reference frequency (Hz) from x = (M omega)^(2/3)."""
    return xref ** (3.0 / 2.0) / (np.pi * M * MTSUN_SI)


def _register_teobresums():
    """Register the teobresums waveform with pycbc (once)."""
    global _teobresums_registered
    if _teobresums_registered:
        return
    if DALI not in pycbc.waveform.td_approximants():
        from teobresums import teobresums_td
        pycbc.waveform.add_custom_waveform(
            DALI, teobresums_td, "time", force=True
        )
    _teobresums_registered = True


def get_hybrid(code, iota, M, DL):
    """Load the (2, 2) hybrid mode and return h_plus and h_cross."""
    mode = (2, 2)
    y_lm = waveform_modes.get_glm(mode[0], mode[1], iota)
    dt = 1.0 / SAMPLE_RATE

    with h5py.File(hyb_wf(code), "r") as f:
        time = f["l2_m2"][:, 0] * M * MTSUN_SI
        h_plus = f["l2_m2"][:, 1] * M_by_R(M, DL) * y_lm
        h_cross = f["l2_m2"][:, 2] * M_by_R(M, DL) * y_lm

    hp_interp = scipy.interpolate.interp1d(time, h_plus)
    hc_interp = scipy.interpolate.interp1d(time, h_cross)

    t_arr = np.arange(time[0], time[-1], dt)
    hp_arr = hp_interp(t_arr)
    hc_arr = hc_interp(t_arr)

    # Complex strain, same convention as the teobresums wrapper
    wf = hp_arr - 1j * hc_arr

    # By convention t = 0 is the merger, taken at the peak of |h|
    offset = -np.argmax(np.abs(wf)) * dt
    wf = TimeSeries(wf, delta_t=dt, epoch=offset)
    return wf.real(), -wf.imag()

def get_td_wf(iota, M, DL, q, f_ref, approximant=PHENOM,
              ecc=0.0, anomaly=0.0):
    """
    Generate h_plus and h_cross time series for IMRPhenomXP or
    teobresums (via pycbc's get_td_waveform).

    ecc and anomaly are used only for teobresums.
    """
    m1 = M * q / (1.0 + q)
    m2 = M / (1.0 + q)

    if approximant == PHENOM:
        hp, hc = get_td_waveform(
            approximant=PHENOM,
            mass1=m1,
            mass2=m2,
            spin1x=0, spin1y=0, spin1z=0,
            spin2x=0, spin2y=0, spin2z=0,
            distance=DL,
            inclination=iota,
            delta_t=1.0 / SAMPLE_RATE,
            f_lower=f_ref,
            mode_arrays=[(2, 2)],
        )
    elif approximant == DALI:
        _register_teobresums()
        hp, hc = get_td_waveform(
            approximant=DALI,
            mass1=m1,
            mass2=m2,
            lambda1=0., lambda2=0.,
            spin1z=0., spin2z=0.,
            f_lower=f_ref,                 # start at f_ref, as the old get_td_dali did
            eccentricity=float(ecc),
            mean_per_ano=float(anomaly),   # the keyword the wrapper reads
            distance=DL,
            inclination=iota,
            delta_t=1.0 / SAMPLE_RATE,
        )
    else:
        raise ValueError(
            f"approximant must be '{PHENOM}' or '{DALI}', got '{approximant}'"
        )
    return hp, hc


def _compute_match(hp_model, hp_other):
    """
    Match (maximised over time and phase) between the hybrid and another
    h_plus series, using the aLIGO zero-detuned high-power PSD.
    """
    # Interpolate the other waveform onto the hybrid waveform's time grid
    # (zero outside its support).
    hp_other_interp = np.interp(
        np.asarray(hp_model.sample_times),
        np.asarray(hp_other.sample_times),
        np.asarray(hp_other),
        left=0.0,
        right=0.0,
    )
    hp_other_ts = TimeSeries(
        hp_other_interp,
        delta_t=hp_model.delta_t,
        epoch=hp_model.start_time,
    )

    # Make both waveforms the same length.
    n = max(len(hp_model), len(hp_other_ts))
    hp1 = hp_model.copy()
    hp2 = hp_other_ts.copy()
    hp1.resize(n)
    hp2.resize(n)

    delta_f = 1.0 / (n * hp1.delta_t)
    flen = n // 2 + 1
    psd = aLIGOZeroDetHighPower(flen, delta_f, low_freq_cutoff=LOW_FREQUENCY_CUTOFF)

    match_value, idx, phase = match(
        hp1,
        hp2,
        psd=psd,
        low_frequency_cutoff=LOW_FREQUENCY_CUTOFF,
        return_phase=True,
    )
    return match_value, idx, phase


# ----------------------------------------------------------------------
# Public API
# ----------------------------------------------------------------------
def get_match(code, M, iota, DL, approximant=PHENOM, q=None, ecc=0.0,
              anomaly=0.0, xref=XREF_DEFAULT, fref="None", return_waveforms=False):
    """
    Mismatch between the hybrid and a model h_plus signal.

    Parameters
    ----------
    code : str
        SXS waveform identifier, e.g. "0069".
    M : float
        Total mass in solar masses.
    iota : float
        Inclination angle in radians.
    DL : float
        Luminosity distance in Mpc.
    approximant : str
        "IMRPhenomXP" (default) or "teobresums".
    q : float, optional
        Mass ratio (>= 1). Loaded from SXS metadata if None.
    ecc, anomaly : float, optional
        Eccentricity and anomaly; used only for teobresums.
    xref : float, optional
        Reference x = (M omega)^(2/3) used to set f_ref.
    return_waveforms : bool
        If True, also return (hp_hybrid, hp_model).

    Returns
    -------
    mismatch, idx, phase  (and the two waveforms if requested)
    """
    if approximant not in (PHENOM, DALI):
        raise ValueError(
            f"approximant must be '{PHENOM}' or '{DALI}', got '{approximant}'"
        )

    q = _get_q(code, q)
    if fref == "None":
        f_ref = _f_ref(M, xref)
    else:
        f_ref = float(fref)

    hp_hyb, _ = get_hybrid(code, iota=iota, M=M, DL=DL)

    hp_model, _ = get_td_wf(iota=iota, M=M, DL=DL, q=q, f_ref=f_ref,
                            approximant=approximant,
                            ecc=ecc, anomaly=anomaly)

    match_value, idx, phase = _compute_match(hp_hyb, hp_model)

    if return_waveforms:
        return 1.0 - match_value, idx, phase, hp_hyb, hp_model
    return 1.0 - match_value, idx, phase


if __name__ == "__main__":
    # Edit these example parameters if running this module directly.
    for appx in (PHENOM, DALI):
        mm, idx, ph = get_match(code="0069", M=70.0, iota=0.5, DL=1000.0,
                                approximant=appx, ecc=0.1, anomaly=0.0)
        print(f"{appx}: mismatch={mm:.4e}, idx={idx}, phase={ph:.4f}")