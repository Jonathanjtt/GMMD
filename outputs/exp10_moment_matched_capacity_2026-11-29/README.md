# Exp10: isolate mixture shape from complete covariance

User asked what useful work fits the remaining conversation budget. Reuse all
Exp8 caches and learned models, with no training or new continuation collection.
For each of12 fixed cases, compare original fitted pixel-factor K4 against its
unique moment-matched Gaussian. Both means and FULL covariance match exactly.
The K1 diagonal is sum(w_k*D_k); its factor columns concatenate sqrt(w_k)*U_k
and sqrt(w_k)*(mu_k-global_mu). All20 columns and196608 coordinates retained.
No PCA/SVD, coordinate truncation, temperature change or nonlinear flow.

Two independent dense-matrix mathematical tests pass: full covariance and exact
Gaussian likelihood equality, including the single-component limiting case.
This K1 is a capacity diagnosis, not the old trained rank4 K1 network.

128 draws/method/case; native endpoint denoising for nonterminal cases equally
charges2048 new teacher score examples. Reuse old16 validation and16 independent
test endpoint features. No fitting/tuning/model selection. Four previously
inspected roots, three intervals each: exploratory, not population confirmation
or an inference accelerator. Paired uncertainty groups intervals by root.

K4 improvement after moment matching would concern higher distributional
structure; no observed gain would suggest that a useful covariance, rather than
mixture shape alone, explains the previous local benefit. Finite-sample feature
metrics cannot establish exact distribution equality or universal impossibility.

Build25083061 -> evaluation25083062 -> saved-only audit25083063. Protocol and
source freeze at build. Leave jobs running when ending the conversation. After
completion inspect quality.json, audit.json and all12 report images. No automatic
additional sweep is authorized by the scripts.
