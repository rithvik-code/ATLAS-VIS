"""Training and learned-parameter packages for ATLAS.

The modules here turn the hand-set parts of the identity system into
*measured, learned* parameters:

* :mod:`atlas.train.metric` — Fisher-style dimension weights, precision
  calibrated decision thresholds, and a softmax label head;
* :mod:`atlas.train.synthetic` — deterministic labelled view generator;
* :mod:`atlas.train.pipeline` — train + validate + register a model version;
* :mod:`atlas.train.enroll` — teach ATLAS a real object from photographs;
* :mod:`atlas.train.runtime` — load the active model inside the pipeline.
"""

from atlas.train.runtime import active_metric, enrolled_bank, invalidate

__all__ = ["active_metric", "enrolled_bank", "invalidate"]
