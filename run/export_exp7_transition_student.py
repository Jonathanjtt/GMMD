"""Export both selected neural GMMs with explicit experimental limitations."""
import json
from pathlib import Path
import shutil

from gmmd.experiments import latent_bank as B
from gmmd.experiments.latent_feasibility import sha
from gmmd.experiments.transition_student import OUT


def export(out=OUT):
    assert json.loads((out/'evaluation_complete.json').read_text())['completed']
    assert json.loads((out/'audit.json').read_text())['passed']
    quality=json.loads((out/'quality.json').read_text())
    protocol=json.loads((out/'protocol.json').read_text())
    packet=out/'model_packet';packet.mkdir(parents=True,exist_ok=True)
    files={}
    for name,source in [('k1.pt',out/'models/k1/best.pt'),('k4.pt',out/'models/k4/best.pt'),
                        ('source.py',out/'source.py'),('protocol.json',out/'protocol.json')]:
        target=packet/name
        if target.exists():assert sha(target)==sha(source)
        else:shutil.copyfile(source,target)
        files[name]=sha(target)
    manifest=dict(experiment='Real reverse-transition conditional GMM student',
        source_protocol_sha256=sha(out/'protocol.json'),files_sha256=files,
        checkpoint_sha256=protocol['checkpoint_sha256'],teacher_config=protocol['teacher_config'],
        state_space='Native3x256x256 RGB float32, raw noisy state without clipping; clean estimate unclipped. No VQ, PCA or SD latent scaling.',
        distribution='State-conditioned global Gaussian mixture. K=1 or4; component covariance diag(positive variance)+B B^T, rank4.',
        network=dict(width=32,rank=4),schedule=protocol['schedule'],
        inference_teacher_calls=1039,prefix_teacher_calls=1000,
        model_class='gmmd.experiments.transition_student.MixtureStudent',
        quality_sha256=sha(out/'quality.json'),audit_sha256=sha(out/'audit.json'),
        practical_teacher_dino_mean_margin_passed=quality['practical_teacher_margin_passed'],
        k4_minus_k1_nll_per_dim=quality['k4_minus_k1_nll_per_dim'],
        k4_minus_k1_conditional_energy=quality['k4_minus_k1_conditional_energy'],
        recommended_for_acceleration=False,
        limits='Experimental16-root pilot,8 validation roots. Selected checkpoint by validation likelihood only. Quality margin is exploratory; no complete inference wall-clock speed claim. Requires pinned external teacher and project source.')
    B.atomic_json(packet/'manifest.json',manifest)
    (packet/'README.md').write_text('''# Experimental conditional neural GMMs

Both files are trained models, selected on8 validation roots and evaluated on16
disjoint test roots. Read ../REPORT.md, ../quality.json and ../audit.json before
interpreting quality. This packet is not a validated general-purpose accelerator.

Load in the matching GMMD project checkout:

```python
import torch
from gmmd.experiments.transition_student import MixtureStudent
checkpoint = torch.load("k4.pt", map_location="cpu", weights_only=True)
model = MixtureStudent(checkpoint["k"]).eval()
model.load_state_dict(checkpoint["model"])
```

The model inputs are native noisy RGB, the UNCLIPPED one-call teacher Tweedie
estimate, [sigma_t,sigma_s,residual_scale], and four registered time features.
The outputs parameterize the NORMALIZED residual around the one-call ancestral
mean. Draw ONE mixture component per entire image, add diagonal and rank4 noise,
then unnormalize and add that mean. Do not draw independent component IDs per pixel.
`draw`, `teacher_condition`, `prepare_batch` and the evaluation source give the
exact parameterization, RNG and complete multi-interval chain.

Teacher checkpoint/config/digest and every packet digest are in manifest.json.
The external teacher is frozen and its weights are not duplicated here. The
original clean-image bank and VQ model were not changed. No SD scaling applies.
''')
    print(json.dumps(manifest,indent=2))


if __name__=='__main__':export()
