"""Project paths and restricted loading of locally trained checkpoints."""
import hashlib
import json
from pathlib import Path

def root_path(value=None):
    root = Path(value).resolve() if value else Path.cwd().resolve()
    if not (root / "pyproject.toml").is_file():
        raise FileNotFoundError("Run from the repository root or pass --root PATH")
    return root

def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def checked_checkpoint(root, name, checkpoint_path):
    import numpy as np
    import torch
    from .models.cnn import DAEM_UNet
    from .models.transformer_adaln import TransformerAdaLN

    path = Path(checkpoint_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    allowed = {
        "numpy.dtype": np.dtype, "numpy.ndarray": np.ndarray,
        "numpy.core.multiarray.scalar": np._core.multiarray.scalar,
        "numpy._core.multiarray.scalar": np._core.multiarray.scalar,
        "numpy.core.multiarray._reconstruct": np._core.multiarray._reconstruct,
        "numpy._core.multiarray._reconstruct": np._core.multiarray._reconstruct,
    }
    unsafe = torch.serialization.get_unsafe_globals_in_checkpoint(path)
    if set(unsafe) - set(allowed):
        raise ValueError(f"Unapproved checkpoint globals: {set(unsafe)-set(allowed)}")
    safe = [(allowed[k], k) for k in unsafe] + [np.dtypes.Float64DType, np.dtypes.Float32DType, np.dtypes.Int64DType, np.dtypes.Int32DType]
    with torch.serialization.safe_globals(safe):
        payload = torch.load(path, map_location="cpu", weights_only=True)
    if "transformer" in name:
        c = payload.get("run_config", {})
        keys = {"num_noise_channels": 5, "patch_size": 2, "embed_dim": 32, "depths": [2,2,6,2], "num_heads": [2,4,8,16], "window_size": 8}
        model = TransformerAdaLN(**{k:c.get(k,v) for k,v in keys.items()})
    else:
        model = DAEM_UNet(num_noise_channels=5)
    model.load_state_dict(payload["model_state_dict"], strict=True)
    model.eval()
    return model, payload["stats"]["mean"].float(), payload["stats"]["std"].float().clamp_min(1e-6)

def writable_output(root, path):
    """Keep generated products separate from implementation and configuration files."""
    p = Path(path).resolve()
    for directory in ["src", "configs", "docs", "tests", ".git", "results/reference"]:
        protected = (root / directory).resolve()
        if p == protected or protected in p.parents:
            raise ValueError(f"Output cannot be inside {directory}/")
    return p
