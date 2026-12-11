"""Build the single self-contained Kaggle kernel for the stdmask radiomics job.

Concatenates src/petct/runlog.py + stream.py + features.py + stdmask.py +
scripts/radiomics/kernel_main.py into ONE file (build/kernel.py) that runs on
a fresh Kaggle CPU VM: ``from petct...`` imports are stripped (the concatenated
sources define those names themselves, so the bare names resolve to them) and a
pip-install prefix provides nibabel / remotezip / SimpleITK / pyradiomics
(E8/E9: none are preinstalled on a fresh VM and the pyradiomics PyPI sdist does
not build on py3.13, so it is installed from the AIM-Harvard git repo).

Usage (from the repo root):

    python scripts/radiomics/build_kernel.py <KAGGLE_USER> [--out-dir scripts/radiomics/build]

Writes <out-dir>/kernel.py (py_compile-checked) and <out-dir>/kernel-metadata.json.
"""
from __future__ import annotations

import argparse  # CLI: KAGGLE_USER positional, --out-dir optional
import json  # kernel-metadata.json
import py_compile  # the built kernel must pass `python -m py_compile`
import re  # strip petct imports line-wise
from pathlib import Path  # source/output paths

REPO_ROOT = Path(__file__).resolve().parents[2]  # scripts/radiomics/ -> repo root
SRC_DIR = REPO_ROOT / "src" / "petct"
# order matters: runlog.py first (defines get_logger used by every later module)
LIB_FILES = ("runlog.py", "stream.py", "features.py", "stdmask.py")
MAIN_FILE = Path(__file__).resolve().parent / "kernel_main.py"  # concatenated last, holds main()
KERNEL_NAME = "kernel.py"
METADATA_NAME = "kernel-metadata.json"

# E8/E9: fresh Kaggle VM has none of these; pyradiomics only builds from git on
# py3.13. A script kernel is run as `python kernel.py`, so `!pip` is illegal --
# use subprocess instead. Runs before any concatenated import statement.
PIP_PREFIX = (
    "import subprocess as _sp, sys as _sys\n"
    "_sp.check_call([_sys.executable, '-m', 'pip', 'install', '-q', 'nibabel', 'remotezip', 'SimpleITK',\n"
    "                'git+https://github.com/AIM-Harvard/pyradiomics.git'])  # E8/E9: install deps on the fresh VM\n"
)

# runlog.py resolves logs/ relative to the repo root; in the flat kernel that
# expression would evaluate to / (parents[2] of /kaggle/working/kernel.py), so
# pin it to the writable Kaggle working directory instead
_LOG_DIR_LINE = 'LOG_DIR = Path(__file__).resolve().parents[2] / "logs"  # repo/logs, works on Mac and Colab'
_LOG_DIR_KAGGLE = ('LOG_DIR = Path("/kaggle/working/logs")  # Kaggle kernel: fixed writable log dir '
                   "(parents[2] of the flat kernel.py would be /)")


def _flatten(src: str) -> str:
    """Drop lines that are illegal or redundant mid-file in a concatenation.

    - ``from __future__ import annotations`` is only legal before any other
      statement in a file; on py3.10+ the PEP 604 unions used in the sources
      (``X | None``) and the builtin generics (``tuple[...]``) evaluate natively,
      so dropping the line is behaviour-preserving.
    - ``from petct... import ...`` lines are removed because the concatenated
      file defines those names itself (runlog above provides get_logger, etc.).
    """
    out = []
    for line in src.splitlines():
        if line.strip() == "from __future__ import annotations":
            continue  # SyntaxError if it appears after the first statement
        if re.match(r"^from petct[\w.]* import ", line):
            continue  # names resolve to the concatenated definitions above
        out.append(line)
    return "\n".join(out) + "\n"


def build(kaggle_user: str, out_dir: Path) -> tuple[Path, Path]:
    """Assemble kernel.py + kernel-metadata.json under ``out_dir`` and py_compile-check the kernel.

    Args:
        kaggle_user: Kaggle username; becomes the kernel id prefix
            ``"<kaggle_user>/petct-stdmask-radiomics"``.
        out_dir: output directory (created if missing); receives ``kernel.py``
            and ``kernel-metadata.json``.
    Returns:
        ``(kernel_py_path, metadata_json_path)``.
    Raises:
        RuntimeError: runlog.py no longer contains the expected LOG_DIR line
            (source drifted; update the replacement below).
    """
    parts = [
        '"""Kaggle kernel: petct stdmask radiomics (auto-built by '
        'scripts/radiomics/build_kernel.py -- do not edit)."""\n',
        PIP_PREFIX,
    ]
    for name in LIB_FILES:
        src = (SRC_DIR / name).read_text()
        if name == "runlog.py":
            if _LOG_DIR_LINE not in src:
                raise RuntimeError("runlog.py no longer contains the expected LOG_DIR line; "
                                   "update _LOG_DIR_LINE/_LOG_DIR_KAGGLE in build_kernel.py")
            src = src.replace(_LOG_DIR_LINE, _LOG_DIR_KAGGLE)
        parts.append(f"\n# {'=' * 74}\n# begin src/petct/{name}\n# {'=' * 74}\n\n")
        parts.append(_flatten(src))
    parts.append(f"\n# {'=' * 74}\n# begin scripts/radiomics/kernel_main.py\n# {'=' * 74}\n\n")
    parts.append(_flatten(MAIN_FILE.read_text()))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    kernel_py = out_dir / KERNEL_NAME
    kernel_py.write_text("".join(parts))
    py_compile.compile(str(kernel_py), doraise=True)  # the built kernel must pass `python -m py_compile`
    metadata = {
        "id": f"{kaggle_user}/petct-stdmask-radiomics",
        "title": "petct stdmask radiomics",
        "code_file": KERNEL_NAME,
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": False,
        "enable_internet": True,
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
    }
    meta_path = out_dir / METADATA_NAME
    meta_path.write_text(json.dumps(metadata, indent=2) + "\n")
    return kernel_py, meta_path


def main(argv: list[str] | None = None) -> None:
    """CLI entry point: ``python build_kernel.py <KAGGLE_USER> [--out-dir DIR]``."""
    ap = argparse.ArgumentParser(description="Build the self-contained petct stdmask Kaggle kernel.")
    ap.add_argument("kaggle_user", help="Kaggle username for the kernel id <user>/petct-stdmask-radiomics")
    ap.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent / "build",
                    help="output dir for kernel.py + kernel-metadata.json "
                         "(default: scripts/radiomics/build)")
    args = ap.parse_args(argv)
    kernel_py, meta_path = build(args.kaggle_user, args.out_dir)
    # scripts/ may print (AGENTS.md rule 3 restricts print to src/)
    print(f"built {kernel_py} ({kernel_py.stat().st_size} bytes) and {meta_path}")


if __name__ == "__main__":
    main()
