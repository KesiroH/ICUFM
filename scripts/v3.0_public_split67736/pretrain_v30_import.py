"""Load the pretraining driver whose filename contains a dot."""

import importlib.util
import sys
from pathlib import Path


path = Path(__file__).resolve().parent / "pretrain_v3.0.py"
spec = importlib.util.spec_from_file_location("v30_pretrain_driver", path)
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)

pretraining_is_complete = module.pretraining_is_complete
