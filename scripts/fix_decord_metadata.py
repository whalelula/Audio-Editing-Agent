"""Correct decord 0.6.0's stale inner wheel tag on Linux x86_64.

PyPI distributes decord-0.6.0-py3-none-manylinux2010_x86_64.whl, but its WHEEL
file incorrectly says cp36-cp36m. It uses a Python-independent ctypes library,
not a CPython extension. pip 26 checks the stale inner tag. Only packaging
metadata is changed; the installed native library is tested separately.
"""
import base64
import csv
import hashlib
from importlib.metadata import distribution
import platform


def main():
    dist = distribution("decord")
    if dist.version != "0.6.0" or platform.system() != "Linux" or platform.machine() != "x86_64":
        return
    wheel_entry = next(p for p in dist.files if str(p).endswith(".dist-info/WHEEL"))
    wheel_path = dist.locate_file(wheel_entry)
    old = wheel_path.read_text()
    new = old.replace("Tag: cp36-cp36m-manylinux2010_x86_64", "Tag: py3-none-manylinux2010_x86_64")
    if new == old:
        return
    wheel_path.write_text(new)
    record = wheel_path.with_name("RECORD")
    with record.open(newline="") as stream:
        rows = list(csv.reader(stream))
    digest = base64.urlsafe_b64encode(hashlib.sha256(new.encode()).digest()).rstrip(b"=").decode()
    for row in rows:
        if row[0] == str(wheel_entry):
            row[1:] = ["sha256=" + digest, str(len(new.encode()))]
    with record.open("w", newline="") as stream:
        csv.writer(stream).writerows(rows)
    print("Corrected decord 0.6.0 wheel metadata to match its published wheel filename")


if __name__ == "__main__":
    main()
