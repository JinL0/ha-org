"""Check the raw Parquet files against the AIDev v5 snapshot."""
from pathlib import Path
import hashlib
for line in Path("inputs.sha256").read_text().splitlines():
    expected,name=line.split()
    with open(name,"rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=expected:
            raise SystemExit("Input mismatch: "+name)
print("Eight input files verified")
