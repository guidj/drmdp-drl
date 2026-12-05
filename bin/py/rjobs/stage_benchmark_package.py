"""Zip the benchmark's code and upload it as a Ray ``working_dir`` package.

Usage (needs ``google-cloud-storage`` and application-default credentials):
    python bin/py/rjobs/stage_benchmark_package.py
Prints the ``gs://`` URI to put in ``.hendrix/config/job/benchmark-gpu.yaml``.
The package holds only what the benchmark imports (``src/drmdp``, the driver
and the pip requirements), which keeps the upload small.
"""

import datetime
import io
import pathlib
import zipfile

import google.cloud.storage

BUCKET = "content-dl-clf-harness"
INCLUDED = ("src/drmdp", "pip", "bin/py/rjobs/benchmark_gpu.py")
EXCLUDED_PARTS = ("__pycache__", ".pyc")


def main() -> None:
    root = pathlib.Path(__file__).resolve().parents[3]
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for entry in INCLUDED:
            path = root / entry
            files = [path] if path.is_file() else sorted(path.rglob("*"))
            for file in files:
                if file.is_file() and not any(
                    part in str(file) for part in EXCLUDED_PARTS
                ):
                    archive.write(file, file.relative_to(root))
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    blob = (
        google.cloud.storage.Client()
        .bucket(BUCKET)
        .blob(f"drmdp-bench/{stamp}/code.zip")
    )
    blob.upload_from_string(buffer.getvalue())
    print(f"gs://{BUCKET}/{blob.name}")


if __name__ == "__main__":
    main()
