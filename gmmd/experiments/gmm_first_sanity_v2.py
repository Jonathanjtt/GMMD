"""Same2500-step conditional-density check with the explicit raw-condition path.

The failed first-version protocol, source, checkpoints and metrics remain intact.
"""
import argparse
from pathlib import Path

from gmmd.experiments import gmm_first_sanity as S, gmm_first_model_v2 as M
from gmmd.experiments.latent_feasibility import sha


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=S.OUT/'optimization_v2')
    p.add_argument('--device',default='cuda');p.add_argument('--steps',type=int,default=2500)
    args=p.parse_args()
    S.M=M
    # Archive this wrapper too, since S.run archives its original shared engine.
    folder=args.out/'sanity';folder.mkdir(parents=True,exist_ok=True)
    (folder/'wrapper_source.py').write_bytes(Path(__file__).read_bytes())
    S.B.atomic_json(folder/'wrapper.json',dict(wrapper_sha256=sha(Path(__file__)),
        original_model_sha256=sha(Path(M.OriginalStudent.__module__.replace('.','/')+'.py')),
        change='Add a zero-initialized linear raw RGB/time path to conditional means; same2500-step optimizer/data/loss/gate as v1.'))
    S.run(args)
