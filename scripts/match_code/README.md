These are the various python scripts used to compute the match

1)  [match_code.py](https://github.com/divyajyoti09/ecc_hybrids_HM_mass_ratio_study/blob/main/scripts/match_code/hybrid_match.py)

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
