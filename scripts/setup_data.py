"""Download the public dataset once, verifying it before atomic installation."""
from pathlib import Path
import os
import sys
import tempfile
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src'))
from ml_project.data import WDBC_SHA256, file_sha256  # noqa: E402

TARGET = ROOT / 'data/raw/wdbc.data'
URL = 'https://archive.ics.uci.edu/ml/machine-learning-databases/breast-cancer-wisconsin/wdbc.data'

def validate(path):
    if file_sha256(path) != WDBC_SHA256:
        raise SystemExit(f'Dataset checksum mismatch: {path}. No dataset file was replaced.')

def main():
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    if TARGET.exists():
        validate(TARGET)
        print('Verified existing WDBC dataset.')
        return
    name = None
    try:
        with urlopen(URL, timeout=60) as source, tempfile.NamedTemporaryFile(dir=TARGET.parent, delete=False) as tmp:
            name = tmp.name
            while chunk := source.read(65536):
                tmp.write(chunk)
        validate(Path(name))
        try:
            os.link(name, TARGET)  # Atomic and never replaces a file created concurrently.
        except FileExistsError:
            validate(TARGET)
        print('Downloaded and verified WDBC dataset.')
    finally:
        if name is not None:
            Path(name).unlink(missing_ok=True)

if __name__ == '__main__':
    main()
