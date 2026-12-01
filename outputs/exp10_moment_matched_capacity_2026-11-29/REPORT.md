# Equal-full-moment Gaussian / GMM comparison

All196608 coordinates retained. Global mean and full covariance match analytically;128 draws/method/case. Four inspected roots, exploratory diagnosis only.

| Split | Model | Conditional DINO energy ↓ | NLL/d ↓ |
|---|---|---:|---:|
| val | original_k4 | 0.119082 | 1.520291 |
| val | matched_k1 | 0.118524 | 1.478951 |
| test | original_k4 | 0.126271 | 1.521957 |
| test | matched_k1 | 0.124276 | 1.480227 |

K4-minus-matched-K1 descriptive grouped intervals: {'val': {'mean': 0.0005577405293782575, 'bootstrap95': [-0.0035652443766593933, 0.004232078790664673]}, 'test': {'mean': 0.0019948830207189017, 'bootstrap95': [-0.0025429104765256234, 0.005753427743911757]}}

A K4 advantage here concerns higher-order mixture shape, not its first two moments. No advantage would suggest the earlier matched-rank4 K1 control missed useful covariance; neither outcome proves population-wide equivalence or impossibility.
