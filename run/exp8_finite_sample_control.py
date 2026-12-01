"""Known-Gaussian control: finite-N density estimation error at native RGB D."""
import json
import math
from pathlib import Path

import numpy as np
from scipy.special import digamma

root=Path(__file__).resolve().parents[1]
out=root/'outputs/exp8_fixed_state_diagnostic_2026-11-29'
dim=196608;reference=.5*(math.log(2*math.pi)+1)
rows=[]
for n in (8,16,32,64):
    observations=[];known_mean=[]
    for seed in (1801,1802,1803):
        rng=np.random.default_rng([20261129,seed,n])
        train=rng.standard_normal((n,dim));test=rng.standard_normal((16,dim))
        mean=train.mean(0);variance=train.var(0)
        fitted=.5*(math.log(2*math.pi)+np.log(variance)+np.square(test-mean)/variance)
        observations.append(float(fitted.mean()-reference))
        known_mean.append(float((.5*np.square(test-mean)+.5*math.log(2*math.pi)).mean()-reference))
    # E log(vhat)=psi((n-1)/2)+log2-logn; E test quadratic=(n+1)/(n-3).
    expected=.5*(float(digamma((n-1)/2))+math.log(2)-math.log(n)+(n+1)/(n-3)-1)
    assert abs(np.mean(observations)-expected)<.01
    rows.append(dict(n_train=n,expected_excess_nll_per_coordinate=expected,
        observed_excess_nll_per_coordinate=observations,
        known_variance_mean_only_expected_excess=1/(2*n),
        known_variance_mean_only_observed_excess=known_mean))
result=dict(dimension=dim,true_distribution='Independent standard normal, perfectly inside the K1 diagonal family.',
    estimator='Coordinatewise unregularized Gaussian MLE of mean and variance;16 independent test samples,three MC seeds.',
    rows=rows,interpretation='A held-out gap in a direct high-dimensional fit can occur even with the exactly correct model family. This control demonstrates finite-sample estimation error, not a proof that actual image transitions are Gaussian or that this alone explains their failures.',
    formula='0.5*[digamma((n-1)/2)+log(2)-log(n)+(n+1)/(n-3)-1], n>3')
(out/'finite_sample_control.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
