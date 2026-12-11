## Python Scripts for Match Computation

The following Python scripts are used to compute the waveform match between the hybrid waveform and the chosen waveform model.

### 1. `hybrid_match.py`

[View `hybrid_match.py`](https://github.com/divyajyoti09/ecc_hybrids_HM_mass_ratio_study/blob/main/scripts/match_code/hybrid_match.py)

This script provides the `get_match()` function to compute the match (and corresponding mismatch) between the hybrid waveform and a selected waveform approximant.

**Usage:**

```python
from hybrid_match import get_match

# Using IMRPhenomXP
mismatch, idx, phase = get_match(
    code="0069",
    M=70.0,
    iota=0.5,
    DL=1000.0,
    approximant="IMRPhenomXP"
)

# Using TEOBResumS with non-zero eccentricity
mismatch, idx, phase = get_match(
    code="0069",
    M=70.0,
    iota=0.5,
    DL=1000.0,
    approximant="teobresums",
    ecc=0.1
)
```

**Returns:**
- `mismatch`: The waveform mismatch, calculated as \(1-\text{match}\).
- `idx`: The index corresponding to the best match.
- `phase`: The phase associated with the best match.

Set `return_waveforms=True` to additionally return the hybrid and model waveforms:

```python
mismatch, idx, phase, hp_hybrid, hp_model = get_match(
    code="0069",
    M=70.0,
    iota=0.5,
    DL=1000.0,
    approximant="IMRPhenomXP",
    return_waveforms=True
)
```
