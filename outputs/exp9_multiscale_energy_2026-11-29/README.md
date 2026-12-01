# Exp9: multiscale distribution objective, matched controls

Authorized follow-up to completed Exp8. Frozen protocol/source registered before
training. All native196608 RGB coordinates, global K1/K4 diagonal+rank4 GMMs;
no PCA/flow/new bank. Same old64 training roots and8 validation roots, no oracle
fixed-test endpoint data used for training. Same architecture and data ordering.

2x2 experiment: K1/K4 x original NLL / NLL+pooled energy. All four start from
corresponding validation-selected Exp8 extended weights, restart AdamW with the
same hyperparameters and4000-step budget. Both objectives select checkpoints by
identical validation NLL/d+energy with fixed validation noise. Initial checkpoints
are eligible, so extra training cannot force a worse validation checkpoint.

Additional score evaluates exact linear Gaussian-mixture marginals after
16/32/64 disjoint averaging. Diagonal variance under averaging is sum(v)/s^4;
factors and means use linear averaging. Every component is enumerated, with
independent reparameterized draws in the model/model term. This is a distribution
score, not a samplewise regression to a randomly paired teacher output. Native
pixel NLL remains part of the loss; the original logit gradient preconditioner is
retained. Three mathematical tests pass: dense projected covariance, equal-moment
Gaussian vs bimodal distribution discrimination, and finite parameter gradients.

Evaluation25081845 follows all four fits. All16 old full-chain roots, four methods
per objective, same three intervals/candidate RNG/ranking/16 repair updates and39
suffix teacher calls/image. Teacher and20k controls are reused. Also evaluate
32 conditional draws at the same4 old fixed roots x3 times against independent
held endpoints, with common noise and the old saved teacher features. These roots
were already inspected; this is exploratory, not new-population confirmation.
Saved-only audit25081864 checks checkpoint selection, source hashes, complete
chains, recomputed draws, teacher call counts and metrics; exports a manifest.

Read progress with `python run/exp9_status.py`. Preserve immutable source/protocol,
weights and caches. Leave jobs running when ending the conversation. Check
execution JSON/logs for failures; do not interpret pending dependencies as results.
