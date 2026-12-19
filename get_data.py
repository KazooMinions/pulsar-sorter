"""Download the public data: HTRU1 (183 MB, Zenodo) and the ATNF pulsar catalogue."""
import hashlib
import io
import tarfile
import urllib.request
from pathlib import Path

HTRU1 = "https://zenodo.org/api/records/3205409/files/htru1-batches-py.tar.gz/content"
HTRU1_MD5 = "e7b063301ada3eb50f212afeea185a36"
PSRCAT = "https://www.atnf.csiro.au/research/pulsar/psrcat/downloads/psrcat_pkg.tar.gz"


def unpack_htru1(blob, root):
    if hashlib.md5(blob).hexdigest() != HTRU1_MD5:
        raise SystemExit("HTRU1 download is damaged (checksum mismatch); please try again")
    with tarfile.open(fileobj=io.BytesIO(blob)) as tar:
        tar.extractall(root / "htru1", filter="data")


def unpack_psrcat(blob, root):
    with tarfile.open(fileobj=io.BytesIO(blob)) as tar:
        (root / "psrcat.db").write_bytes(tar.extractfile("psrcat_tar/psrcat.db").read())


def get(url):
    print("downloading", url)
    with urllib.request.urlopen(url) as r:
        return r.read()


if __name__ == "__main__":
    data = Path("data")
    (data / "htru1").mkdir(parents=True, exist_ok=True)
    if not (data / "htru1/htru1-batches-py/test_batch").exists():
        unpack_htru1(get(HTRU1), data)
    if not (data / "psrcat.db").exists():
        unpack_psrcat(get(PSRCAT), data)
    print("data ready")
