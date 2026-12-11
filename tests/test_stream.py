"""Tests for petct.stream using local zips (no network)."""
import zipfile
from pathlib import Path

from petct import stream


def test_group_cases_hf_layout():
    """HF autoPET-III-Lite member names group into one case with CT, PET and mask."""
    names = ["Images-CT/", "Images-CT/psma_ab12_2018-01-01_0000.nii.gz",
             "Images-PET/psma_ab12_2018-01-01_0001.nii.gz", "Masks/psma_ab12_2018-01-01.nii.gz"]
    g = stream.group_cases(names)
    assert list(g) == ["psma_ab12_2018-01-01"] and len(g["psma_ab12_2018-01-01"]) == 3


def test_multizip_stream_and_resume(tmp_path):
    """MultiZip routes members to the right zip; stream_batches resumes without redoing cases."""
    zips = []
    for folder, suf in [("Images-CT", "_0000"), ("Images-PET", "_0001"), ("Masks", "")]:
        zp = tmp_path / f"{folder}.zip"
        with zipfile.ZipFile(zp, "w") as z:
            for case in ("fdg_a_1", "fdg_b_2"):
                z.writestr(f"{folder}/{case}{suf}.nii.gz", b"x")
        zips.append(zipfile.ZipFile(zp))
    mz = stream.MultiZip(zips)
    seen = []
    prog = tmp_path / "progress.json"
    n1 = stream.stream_batches(mz, tmp_path / "scr", prog, 1, lambda c, p: seen.append((c, len(p))), limit=1)
    n2 = stream.stream_batches(mz, tmp_path / "scr", prog, 1, lambda c, p: seen.append((c, len(p))))
    assert (n1, n2) == (1, 1) and seen == [("fdg_a_1", 3), ("fdg_b_2", 3)]


def test_stream_retries_and_reopens(tmp_path):
    """A download that fails once is retried with a reopened zip, and the case still completes (E12)."""
    import zipfile
    zp = tmp_path / "Masks.zip"
    with zipfile.ZipFile(zp, "w") as z:
        z.writestr("Masks/fdg_a_1.nii.gz", b"x")

    class Flaky:
        def __init__(self): self.z = zipfile.ZipFile(zp); self.fail = True
        def namelist(self): return self.z.namelist()
        def extract(self, m, p):
            if self.fail:
                raise TimeoutError("stall")
            return self.z.extract(m, p)
    flaky = Flaky()
    good = Flaky(); good.fail = False
    n = stream.stream_batches(flaky, tmp_path / "s", tmp_path / "prog.json", 1, lambda c, p: None, reopen=lambda: good)
    assert n == 1
