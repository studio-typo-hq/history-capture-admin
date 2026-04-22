#!/usr/bin/env python3
"""
Overlay variation images from final_86/ onto data/targets/ and register them
in database.json. Keeps existing default images. Re-uses variation IDs when a
key already exists, otherwise adds a new variation.
"""
import json
import re
import shutil
import sys
import uuid
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FINAL = ROOT / "final_86"
TARGETS = ROOT / "data" / "targets"
DB_PATH = TARGETS / "database.json"

FOLDER_MAP = {
    "boss": "boss",
    "conductor": "conductor",
    "countryside_post_office": "countryside_post_office",
    "mail_man": "mail_man",
    "mail_woman": "mail_woman",
    "mailman_with_sledge": "mailman_with_sledge",
    "office_man": "office_man",
    "portrait_modern": "3",
    "radio_operator": "6",
}

VAR_RE = re.compile(r"^var_st(\d+)_g(\d+)_fh(\d+)_fs(\d+)\.(png|jpg|jpeg)$", re.IGNORECASE)


def key_string(st, g, fh, fs):
    return f"st{st}_g{g}_fh{fh}_fs{fs}"


def main():
    if not FINAL.exists():
        print(f"final_86 not found: {FINAL}")
        sys.exit(1)

    db = json.loads(DB_PATH.read_text())
    targets_by_folder = {t["folder"]: t for t in db["targets"]}

    added = 0
    replaced = 0
    copied = 0
    skipped = 0

    for src_folder, db_folder in FOLDER_MAP.items():
        src_dir = FINAL / src_folder
        if not src_dir.exists():
            print(f"SKIP missing src: {src_dir}")
            continue

        target = targets_by_folder.get(db_folder)
        if target is None:
            print(f"SKIP no DB target for folder={db_folder}")
            continue

        dst_dir = TARGETS / db_folder
        dst_dir.mkdir(parents=True, exist_ok=True)

        for src_file in sorted(src_dir.iterdir()):
            if not src_file.is_file():
                continue
            m = VAR_RE.match(src_file.name)
            if not m:
                print(f"  SKIP unknown name: {src_file.name}")
                skipped += 1
                continue
            st, g, fh, fs = (int(x) for x in m.groups()[:4])
            key = key_string(st, g, fh, fs)

            dst_file = dst_dir / src_file.name
            shutil.copy2(src_file, dst_file)
            copied += 1

            variations = target.setdefault("variations", {})
            existing = variations.get(key)
            if existing:
                # Replace: keep id, refresh filename + timestamp
                if existing.get("filename") != src_file.name:
                    # Remove old file if name differs and it exists
                    old = dst_dir / existing.get("filename", "")
                    if old.exists() and old != dst_file:
                        try:
                            old.unlink()
                        except Exception:
                            pass
                existing["filename"] = src_file.name
                existing["key"] = {"skin_tone": st, "glasses": g, "facial_hair": fh, "face_shape": fs}
                existing["added_date"] = datetime.now().isoformat()
                replaced += 1
            else:
                variations[key] = {
                    "id": uuid.uuid4().hex[:8],
                    "filename": src_file.name,
                    "key": {"skin_tone": st, "glasses": g, "facial_hair": fh, "face_shape": fs},
                    "added_date": datetime.now().isoformat(),
                }
                added += 1

        print(f"{src_folder} -> {db_folder}: done")

    db["updated"] = datetime.now().isoformat()
    DB_PATH.write_text(json.dumps(db, indent=2, ensure_ascii=False))

    print()
    print(f"Files copied: {copied}")
    print(f"Variations replaced: {replaced}")
    print(f"Variations added:    {added}")
    print(f"Skipped (bad name):  {skipped}")


if __name__ == "__main__":
    main()
