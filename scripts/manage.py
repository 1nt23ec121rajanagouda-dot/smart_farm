"""Local maintenance commands. Joblib imports execute trusted local Python objects."""

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pathlib import Path

import joblib

from backend.schema import BANDS
from backend.security import key
from backend.service import bootstrap
from backend.store import ART, DATA, DB, backup, dump, init, now, tx, uid


def main():
    p = argparse.ArgumentParser()
    s = p.add_subparsers(dest="command", required=True)
    s.add_parser("init")
    s.add_parser("backup").add_argument("destination", type=Path)
    imp = s.add_parser("import-model")
    imp.add_argument("trusted_file", type=Path)
    args = p.parse_args()
    if args.command == "init":
        bootstrap()
        key("ADMIN")
        key("ROVER")
        return
    if args.command == "backup":
        if args.destination.exists():
            p.error("Choose a new backup directory")
        args.destination.mkdir(parents=True)
        with tx(True):
            backup(args.destination / DB.name)
            shutil.copytree(ART, args.destination / "artifacts")
            for csv in DATA.glob("*.csv"):
                shutil.copy2(csv, args.destination)
        return
    init()
    a = joblib.load(args.trusted_file)
    if (
        a["feature_order"] != BANDS[:-1]
        or a["unit"] != "reflectance"
        or a["source"] not in ("simulation", "dataset")
    ):
        raise ValueError("Incompatible trusted bundle")
    a["pipeline"].predict_proba([[0.2] * 17])
    mid = uid()
    name = mid + ".joblib"
    with tx(True) as c:
        joblib.dump(a, ART / name, compress=3)
        c.execute(
            "insert into models values(?,?,?,?,?,?,?,?,?,0,0)",
            (
                mid,
                a["name"],
                mid,
                name,
                dump(a["feature_order"]),
                a["source"],
                now(),
                dump(a["metrics"]),
                dump(a["configuration"] | {"grouped": a["grouped"]}),
            ),
        )
    print("Imported inactive model", mid)


if __name__ == "__main__":
    main()
