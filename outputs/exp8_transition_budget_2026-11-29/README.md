# Exp8 optimization-budget control

Both original Exp7 networks stopped at a fixed4000-step budget, with validation
NLL still improving. This was not proof of convergence. Restore each original
latest checkpoint, optimizer and NumPy data stream, then continue to20000 steps.
Same architecture, old64 training roots/8 validation roots, loss, learning rate,
augmentation and validation rule. No new oracle-condition data enter training.
Source and settings are pinned in protocol.json/source.py.

Compare original4k and continued20k checkpoints within the fixed-condition
Exp8 diagnosis. Select by validation likelihood only, including the original
best as a candidate; do not select using held-out test energy. A budget-induced
likelihood improvement need not imply improved sampling. Report both.

## Matched full-chain control

`chain_evaluation/` evaluates both validation-selected continued checkpoints on
all16 original Exp7 roots with the original three intervals, four candidates,
ranking noise and16 teacher repair updates. Four new methods consume2496 score
examples total (39 suffix calls/image); all old4k and teacher controls reuse
saved images. These inspected roots provide a paired budget diagnostic, not
independent confirmation. Checkpoints are selected only by validation NLL.
Job25081214 follows both training jobs; saved-draw CPU audit25081236 follows it.
