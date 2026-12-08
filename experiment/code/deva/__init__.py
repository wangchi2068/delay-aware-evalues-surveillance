"""deva: delay-aware e-values for multistream outbreak surveillance (SB-DEVA-R).

Package layout (see ``experiment/README_code.md``):

- ``nb``, ``ebh``, ``evalues``, ``boost``     numerical primitives
- ``nuisance``                                 causal nuisance estimation (delay, baseline, dispersion, band)
- ``calendar``                                 reporting-calendar utilities (closed-day detection)
- ``predictive``                               one-step predictive law of the arrival sum
- ``detectors``                                SB-DEVA-R (legacy and v2), MS-DEVA, DEVA-1d, online e-procedures
- ``baselines``                                classical comparators B1-B8 and dev tuning
- ``evaluation``                               events, metrics, inference, bootstrap
- ``simulation``                               data-generating processes and scenarios
- ``experiments``                              experiment drivers (one JSON each)
- ``config``                                   frozen method configurations (legacy and v2)
"""

__version__ = "2.0.0"
