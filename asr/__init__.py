"""Fongbe tonal ASR: data, metric, training, inference.

The official competition scripts (normalize.py, syllabify.py, score.py) are imported from the folder named by
the FONGBE_OFFICIAL environment variable (default: the repository root, i.e. the local copies).
"""
import os
import sys
from pathlib import Path

OFFICIAL_DIR = Path(os.environ.get("FONGBE_OFFICIAL", Path(__file__).resolve().parents[1]))
if str(OFFICIAL_DIR) not in sys.path:
    sys.path.insert(0, str(OFFICIAL_DIR))

# SHA-256 of the competition files in the local project folder (source of truth).
LOCAL_FINGERPRINTS = {
    "Train_reliable.csv": "41ac6bae578ac323439835b7b5028a27ec61551095fc68186b6ba5b7f00e89d9",
    "Train_uncertain.csv": "b75dc24ffcfdbfde68d22ac668c690f7370487794ee0d9bd40c474dc11155519",
    "Train_religious.csv": "012b3fdda72f27e4fa64883edbd8fbf22982dc23b1fdd40826888cb3766aa146",
    "Test.csv": "88e720bf7e5ab0010bb8aac0f48887188a3cb898c3c1f8367a3294e83368ecd8",
    "SampleSubmission.csv": "a1ad875ccceeb44ae7d9593e3929f64423f6fc10f1e8e2333d2ae93b22309128",
    "normalize.py": "dd49a02529a7ee34ceef0a7e43533fcef3b4eb8b9d0cc026329965473fdf0ac5",
    "syllabify.py": "dea9eac13fd656de7fef83bc583c7aaa1f134b5aa2255fc5dabc19094e782341",
}
