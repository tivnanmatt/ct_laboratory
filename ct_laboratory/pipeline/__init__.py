"""Standard study pipeline: image dataset -> measurement simulator -> reconstructor -> metrics.

One case at a time:
    (x, s)  = image_dataset.get(case_id)              image and labels, chosen systematically (not sampled)
    y       ~ simulator.sample(x)                     ConditionalRandomVariable p(y | x); the only randomness (seeded per case and dose)
    x_hat   = reconstructor.sample(y)                 deterministic ConditionalRandomVariable
    metrics = metric.sample((x, x_hat, s))            deterministic ConditionalRandomVariable, one object per metric

Everything is described by one YAML config (see docker/ctrate_staticct.yml):
    ctlab pipeline precompute config.yml      one-time, shared inputs (e.g. the reconstructor's preconditioner) -> inputs dir
    ctlab pipeline run config.yml             every case of the config, one worker per GPU, finished cases are skipped
    ctlab pipeline aggregate config.yml       statistics over all finished cases -> <output>/summary
"""
from .core import Deterministic, load_config, run, run_case, aggregate, precompute  # noqa: F401
