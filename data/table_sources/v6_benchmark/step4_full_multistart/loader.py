"""Read existing benchmark modules under local aliases."""
from hashlib import sha256
import importlib.util
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
V6 = HERE.parent


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module

