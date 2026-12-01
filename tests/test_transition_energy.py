import numpy as np

from gmmd.experiments.transition_student_evaluation import energy


def test_energy_is_symmetric_and_detects_separated_distributions():
    rng=np.random.default_rng(11)
    x=rng.normal(size=(32,8));y=rng.normal(size=(48,8))
    np.testing.assert_allclose(energy(x,y),energy(y,x),atol=1e-12)
    left=rng.normal(scale=.01,size=(32,8))+np.array([1,0,0,0,0,0,0,0])
    right=rng.normal(scale=.01,size=(48,8))+np.array([-1,0,0,0,0,0,0,0])
    assert energy(left,right)>3.9
    assert abs(energy(x,y))<.1
