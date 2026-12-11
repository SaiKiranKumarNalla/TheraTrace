"""End-to-end test of petct.pipeline.process_case on a synthetic study."""
import numpy as np
import pandas as pd
import yaml

from conftest import REPO_ROOT, write_case
from petct.pipeline import process_case


def test_process_case_writes_all_tables(tmp_path):
    """A passing study writes qc, lesions (2 rows), patients (1 row) and radiomics for the >=1 mL lesion only."""
    cfg = yaml.safe_load((REPO_ROOT / "configs" / "data.yaml").read_text())
    pet = np.ones((30, 30, 30), np.float32)
    mask = np.zeros_like(pet)
    mask[2:8, 2:8, 2:8] = 1; pet[2:8, 2:8, 2:8] = 6.0        # 216 vox * 8 mm3 = 1.728 mL -> radiomics
    mask[20:22, 20:22, 20:22] = 1; pet[20:22, 20:22, 20:22] = 4.0  # 0.064 mL -> no radiomics
    paths = write_case(tmp_path, "fdg_abc_2020-01-01", pet, mask, spacing=(2.0, 2.0, 2.0))
    out = tmp_path / "derived"
    process_case("fdg_abc_2020-01-01", paths, cfg, out)
    les = pd.read_csv(out / "lesions.csv"); pat = pd.read_csv(out / "patients.csv"); rad = pd.read_csv(out / "radiomics.csv")
    assert len(les) == 2 and len(pat) == 1 and len(rad) == 1
    assert rad.lesion_id.iloc[0] == 1 and abs(rad["original_firstorder_Maximum"].iloc[0] - 6.0) < 0.5
    assert abs(pat.mtv_ml.iloc[0] - (1.728 + 0.064)) < 1e-6
