import os
import tempfile
from pathlib import Path

# Force every test process onto the explicitly separate test database.
os.environ["DATABASE_NAME"] = "trustra_test"
os.environ["ENVIRONMENT"] = "test"
os.environ["DATABASE_PORT"] = "5432"
os.environ["BASELINE_APPROVAL_TOKEN"] = "test-baseline-token"
os.environ["INGESTION_API_KEY"] = "test-ingestion-key"

# This environment's user-level Temp directory is not readable by pytest's
# numbered-directory discovery. Keep pytest scratch files inside the repo.
test_temp = Path(__file__).resolve().parents[1] / ".pytest-tmp"
test_temp.mkdir(exist_ok=True)
os.environ["TEMP"] = str(test_temp)
os.environ["TMP"] = str(test_temp)
tempfile.tempdir = str(test_temp)
