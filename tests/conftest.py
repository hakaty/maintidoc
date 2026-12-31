import glob
import hashlib
import os
import shutil
from pathlib import Path

import pytest
from scripts.make_sample_pdf import DEFAULT_OUTPUT, make_pdf

if os.name == "nt" and shutil.which("pg_dump") is None:
    # E3.2-CORRECTIONS: the PostgreSQL client tools (pg_dump/psql) used by
    # tests/test_export_import.py's integration test are installed on this
    # machine but not on PATH. Session-scoped only, never touches the
    # user's persistent Windows PATH.
    for _bin_dir in sorted(glob.glob(r"C:\Program Files\PostgreSQL\*\bin"), reverse=True):
        if shutil.which("pg_dump", path=_bin_dir):
            os.environ["PATH"] = _bin_dir + os.pathsep + os.environ.get("PATH", "")
            break


@pytest.fixture(scope="session")
def sample_pdf() -> Path:
    return make_pdf(DEFAULT_OUTPUT)


@pytest.fixture(scope="session")
def sample_pdf_sha256(sample_pdf: Path) -> str:
    return hashlib.sha256(sample_pdf.read_bytes()).hexdigest()
