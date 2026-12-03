"""Fetch the source archives into a temporary data cache. Uses the standard library."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
import shutil
import socket
import tempfile
from urllib.error import URLError
from urllib.request import Request, urlopen

ORL_URL = (
    "https://codeload.github.com/ramezmaher/Face-Recognition/zip/"
    "fdeb4ed11d81ac200cbb19665bca8508a0216086"
)
ORL_SHA256 = "b4cd135f5d7a9a61639748192dbd3f032ccb966338baedd08a38339c92647eeb"
YALE_P00_URL = "https://cseweb.ucsd.edu/classes/sp18/cse152-a/hw5/yaleBfaces.zip"
YALE_P00_SHA256 = "2a171a15a754e0b1aeb5a57de83ed361ccb72159c96957dc9957d14ccf7f35b2"
YALE_FTP = "ftp://plucky.cs.yale.edu/CVC/pub/images/yalefacesB/TarSets"
YALE_ARCHIVES = [
    f"yaleB{subject:02d}_P{pose:02d}.tar.gz"
    for subject in range(1, 11) for pose in range(9)
]
DEFAULT_CACHE = Path(tempfile.gettempdir()) / "pattern_recognition_face_data"


def file_digest(path):
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch(url, path, expected_hash=None):
    if path.is_file() and (expected_hash is None or file_digest(path) == expected_hash):
        return "cached"
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + ".",
                                     suffix=".part", delete=False) as temporary:
        partial = Path(temporary.name)
    try:
        request = Request(url, headers={"User-Agent": "FaceLab/1.0"})
        with urlopen(request, timeout=30) as source, partial.open("wb") as target:
            shutil.copyfileobj(source, target, length=1024 * 1024)
        if expected_hash and file_digest(partial) != expected_hash:
            raise ValueError(f"SHA-256 mismatch for {url}")
        if not expected_hash:
            with partial.open("rb") as stream:
                if stream.read(2) != b"\x1f\x8b":
                    raise ValueError(f"The download is not a gzip archive: {url}")
        partial.replace(path)
    finally:
        partial.unlink(missing_ok=True)
    return "downloaded"


def download_full(cache, base_url, workers):
    directory = cache / "yale_b_full"
    pending = [name for name in YALE_ARCHIVES if not (directory / name).is_file()]
    if not pending:
        print("All 90 Yale B files already cached.")
        return
    if base_url.startswith("ftp://plucky.cs.yale.edu/"):
        # Surface DNS failure once before starting 90 similar requests.
        socket.getaddrinfo("plucky.cs.yale.edu", 21)
    base_url = base_url.rstrip("/")

    def download_part(name):
        return f"{fetch(f'{base_url}/{name}', directory / name)} {name}"

    # A sample detects stale mirrors before 90 requests. Existing parts are reusable.
    print(download_part(pending[0]), flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for message in pool.map(download_part, pending[1:]):
            print(message, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--yale", choices=["auto", "full", "frontal", "skip"], default="auto",
                        help="auto tries the original archives and uses P00 if unavailable")
    parser.add_argument("--yale-full-base-url", default=YALE_FTP,
                        help="directory URL serving the original 90 named tar.gz archives")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    cache = args.cache_dir.resolve()
    print(f"Data cache: {cache}", flush=True)
    try:
        print(fetch(ORL_URL, cache / "orl.zip", ORL_SHA256), "orl.zip", flush=True)
        if args.yale in {"auto", "full"}:
            try:
                download_full(cache, args.yale_full_base_url, args.workers)
                return
            except (OSError, URLError, ValueError) as exc:
                print(f"Original Yale B unavailable at {args.yale_full_base_url}: {exc}",
                      flush=True)
                if args.yale == "full":
                    raise
        if args.yale in {"auto", "frontal"}:
            print(fetch(YALE_P00_URL, cache / "yale_b_p00.zip", YALE_P00_SHA256),
                  "yale_b_p00.zip (UC San Diego, P00 only)", flush=True)
    except (OSError, URLError, ValueError) as exc:
        parser.exit(1, f"Download failed: {exc}\n")


if __name__ == "__main__":
    main()
