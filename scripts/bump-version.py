#!/usr/bin/env python3
"""Bump or inspect Beehive minor product version in CMakeLists.txt and packaging/wix/Beehive.wxs."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path


CMAKE_VER_RE = re.compile(
    r'^(set\s*\(\s*BEEHIVE_PRODUCT_VERSION\s+")([^"]+)("\s+CACHE\s+STRING\s+"Beehive product version"\s*\))',
    re.MULTILINE,
)
WIX_VER_RE = re.compile(r'(Version=")([0-9]+\.[0-9]+\.[0-9]+\.[0-9]+)(")')


def parse_version(raw: str) -> tuple[int, int, int, str]:
    m = re.match(r"^(\d+)\.(\d+)\.(\d+)(.*)$", raw.strip())
    if not m:
        raise ValueError(f"Unrecognized BEEHIVE_PRODUCT_VERSION: {raw!r}")
    return int(m.group(1)), int(m.group(2)), int(m.group(3)), m.group(4)


def main() -> int:
    parser = argparse.ArgumentParser(description="Automatic Beehive minor version bump")
    parser.add_argument("--repo", default=".", help="Repository root containing CMakeLists.txt")
    parser.add_argument("--no-bump", action="store_true", help="Report version without incrementing minor")
    parser.add_argument("--sync-wix-only", action="store_true", help="Sync Beehive.wxs to current CMakeLists.txt version without bumping")
    args = parser.parse_args()

    repo = Path(args.repo).resolve()
    cmake_path = repo / "CMakeLists.txt"
    if not cmake_path.is_file():
        print(f"CMakeLists.txt not found at {cmake_path}", file=sys.stderr)
        return 1

    cmake_text = cmake_path.read_text(encoding="utf-8")
    m = CMAKE_VER_RE.search(cmake_text)
    if not m:
        print("Could not locate BEEHIVE_PRODUCT_VERSION in CMakeLists.txt", file=sys.stderr)
        return 1

    old_ver = m.group(2)
    major, minor, patch, suffix = parse_version(old_ver)
    if args.no_bump or args.sync_wix_only:
        new_major, new_minor, new_patch = major, minor, patch
    else:
        new_major, new_minor, new_patch = major, minor + 1, 0

    new_ver = f"{new_major}.{new_minor}.{new_patch}{suffix}"
    msi_ver = f"{new_major}.{new_minor}.{new_patch}.0"

    if not args.no_bump and new_ver != old_ver:
        updated_cmake = CMAKE_VER_RE.sub(rf"\g<1>{new_ver}\g<3>", cmake_text, count=1)
        with cmake_path.open("w", encoding="utf-8", newline="\n") as f:
            f.write(updated_cmake)

    wxs_path = repo / "packaging" / "wix" / "Beehive.wxs"
    wxs_updated = False
    if wxs_path.is_file() and not args.no_bump:
        wxs_text = wxs_path.read_text(encoding="utf-8")
        if WIX_VER_RE.search(wxs_text):
            new_wxs = WIX_VER_RE.sub(rf"\g<1>{msi_ver}\g<3>", wxs_text, count=1)
            if new_wxs != wxs_text:
                with wxs_path.open("w", encoding="utf-8", newline="\n") as f:
                    f.write(new_wxs)
                wxs_updated = True

    edition_m = re.search(r'set\s*\(\s*BEEHIVE_EDITION\s+"([^"]+)"', cmake_text)
    edition = edition_m.group(1) if edition_m else ("oss" if suffix == "-oss" else "premium")

    print(
        json.dumps(
            {
                "repo": str(repo),
                "edition": edition,
                "old_version": old_ver,
                "new_version": new_ver,
                "msi_version": msi_ver,
                "wxs_updated": wxs_updated,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
