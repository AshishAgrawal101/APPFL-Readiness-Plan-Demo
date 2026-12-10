"""Freeze a held-out case folder, or check that it has not changed.

Hashes are taken over the text with line endings normalized to "\\n", so a
checkout on Windows (CRLF) and one on Linux give the same hash.

    python freeze.py cases/blind            # write FROZEN.sha256
    python freeze.py cases/blind --check    # exit 1 if any case changed
"""

import argparse
import hashlib
import sys
from pathlib import Path

LIST = "FROZEN.sha256"


def case_hash(path):
    text = Path(path).read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(text).hexdigest()


def hashes(directory):
    return {p.name: case_hash(p) for p in sorted(Path(directory).glob("*.json"))}


def read_list(directory):
    entries = {}
    for line in (Path(directory) / LIST).read_text(encoding="utf-8").splitlines():
        if line.strip():
            digest, name = line.split(None, 1)
            entries[name.strip()] = digest
    return entries


def changed(directory):
    """Names of cases that were edited, added or removed since freezing."""
    frozen, now = read_list(directory), hashes(directory)
    return sorted(n for n in set(frozen) | set(now) if frozen.get(n) != now.get(n))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("directory", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    if args.check:
        bad = changed(args.directory)
        print("unchanged" if not bad else "changed: " + ", ".join(bad))
        return 1 if bad else 0
    lines = [f"{digest}  {name}" for name, digest in hashes(args.directory).items()]
    (args.directory / LIST).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"froze {len(lines)} cases in {args.directory / LIST}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
