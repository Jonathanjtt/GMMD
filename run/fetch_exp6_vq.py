"""Download only the pinned public CompVis f4 autoencoder, never the diffusion model."""
import hashlib
import json
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL = "CompVis/ldm-celebahq-256"
REVISION = "03978f22272a3c2502da709c3940e227c9714bdd"
DEST = ROOT / "data/vae/ldm-celebahq-256-vq-f4"


def main():
    with urllib.request.urlopen(f"https://huggingface.co/api/models/{MODEL}/revision/{REVISION}?blobs=true", timeout=40) as r:
        info = json.load(r)
    assert info["sha"] == REVISION
    DEST.mkdir(parents=True, exist_ok=True)
    files = {v["rfilename"]: v for v in info["siblings"]}
    for name in ("config.json", "diffusion_pytorch_model.bin"):
        remote = "vqvae/" + name
        meta = files[remote]
        expected = meta.get("lfs", {}).get("sha256")
        target = DEST / name
        if not target.exists():
            part = target.with_suffix(target.suffix + ".part")
            print(f"Downloading {remote}, {meta.get('size')} bytes", flush=True)
            with urllib.request.urlopen(f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{remote}?download=true", timeout=90) as r, part.open("wb") as stream:
                while block := r.read(2**20):
                    stream.write(block)
            if expected:
                with part.open("rb") as stream:
                    assert hashlib.file_digest(stream, "sha256").hexdigest() == expected
            part.rename(target)
        with target.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        if expected:
            assert actual == expected
        elif "blobId" in meta:
            content = target.read_bytes()
            assert hashlib.sha1(f"blob {len(content)}\0".encode() + content).hexdigest() == meta["blobId"]
        print(f"Verified {name}: {actual}", flush=True)
    provenance = DEST / "model_info.json"
    if not provenance.exists():
        provenance.write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    main()
