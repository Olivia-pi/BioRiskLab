"""Single-event scenario analysis for synthetic projects. Run from repo root."""
import json
import numpy as np
from .multifactor import simulate_multifactor, validate_inputs, theoretical_latent_correlation


def update(p, groups, loads, source, event, weight=1., worlds=100000, seed=42):
    """Mix conditional and prior predictions using an assumed attribution weight."""
    p, *loads = validate_inputs(p, *loads)
    groups = tuple(tuple(g) for g in groups)
    if not 0 <= source < len(p) or not 0 <= weight <= 1:
        raise ValueError("Invalid source or attribution weight")
    # Validate the full model before selecting a scenario.
    theoretical_latent_correlation(*groups, *loads)
    posterior = p.copy()
    review = []
    if event == "delay":
        site = groups[2][source]
        review = [i for i, g in enumerate(groups[2])
                  if site is not None and site == g and i != source]
    elif event in ("bio", "platform"):
        # Only the specified factor is shared with the failed source.
        # Other source variance becomes independent residual noise.
        axis = ("bio", "platform").index(event)
        selected = [v.copy() for v in loads]
        for k, v in enumerate(selected):
            if k != axis:
                v[source] = 0
        corr = theoretical_latent_correlation(*groups, *selected)[source]
        _, success = simulate_multifactor(p, *groups, *selected,
                                          n_worlds=worlds, seed=seed)
        failed = ~success[:, source]
        if failed.sum() < 100:
            raise ValueError("Too few failure samples; increase worlds")
        peers = corr > 0
        peers[source] = False
        conditional = success[failed][:, peers].mean(axis=0)
        posterior[peers] += weight * (conditional - p[peers])
    elif event not in ("unknown", "private"):
        raise ValueError("Unknown event type")
    # The observed source is outside the prediction set, not a new prior.
    values = posterior.tolist()
    values[source] = None
    return dict(peer_probability=values, review_only=review,
                source_status="delayed" if event == "delay" else "failed")


EXAMPLE = ([.3]*4, (['T','T',None,None], ['P',None,'P',None],
                     ['C',None,None,'C']), ([.4]*4, [.3]*4, [.1]*4))

if __name__ == '__main__':
    print(json.dumps({f"{e}_{w}": update(*EXAMPLE, 0, e, w)
                      for e, w in [('bio',1), ('bio',.5), ('platform',1),
                                   ('delay',1), ('unknown',1)]}, indent=2))
