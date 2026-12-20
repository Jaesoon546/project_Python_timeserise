"""Run trusted notebooks in isolated processes, then check outputs against the input."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--profile", choices=["all", "pairs", "nested", "team"], default="all")
    parser.add_argument("--team", type=Path, help="JSON list of trusted notebook jobs")
    parser.add_argument("--output", type=Path, default=ROOT/"results"/"audit")
    parser.add_argument("--timeout", type=int, default=14400)
    args = parser.parse_args()
    if (args.profile == "team") != bool(args.team):
        parser.error("--team requires --profile team and vice versa")
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = "1"
    os.environ["MPLBACKEND"] = "Agg"
    if args.csv:
        os.environ["NHIS_CSV"] = str(args.csv.resolve(strict=True))
        os.environ["NHIS_AUDIT_CSV"] = os.environ["NHIS_CSV"]
    else:
        os.environ.pop("NHIS_AUDIT_CSV", None)
    import pandas as pd
    import nhis_disease as nd
    import mv_pairs as mp
    from audit_evidence import check_initial, check_pair, check_paths, require
    from pair_audit import pair_study

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    out = args.output.resolve()/stamp
    out.mkdir(parents=True, mode=0o700)
    print(out, flush=True)
    manifest = dict(profile=args.profile, python=sys.version.split()[0], status="running",
                    versions={p: version(p) for p in ("numpy", "pandas", "statsmodels", "scipy", "ipython")},
                    files={}, completed=[])
    record = out/"manifest.json"

    def save():
        record.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    save()
    try:
        nt = mp.ms.nt
        m = nt.to_monthly(nt.prepare(nd.load_daily(os.environ.get("NHIS_AUDIT_CSV"))))
        require(m.index.equals(pd.date_range("2014-01", periods=128, freq="MS")), "expected 128 months")
        manifest["input_sha256"] = sha256(m[mp.ms.COLS + mp.ms.CAL].to_csv().encode()).hexdigest()
        for f in [*ROOT.glob("src/*.py"), Path(__file__), ROOT/"scripts/run_cells.py"]:
            manifest["files"][str(f.relative_to(ROOT))] = digest(f)
        jobs = []
        if args.team:
            jobs = json.loads(args.team.read_text(encoding="utf-8"))
            require(isinstance(jobs, list) and jobs, "empty team jobs")
            manifest["team_sha256"] = digest(args.team)
        elif args.profile != "nested":
            for number in ([10, 12, 13, 14] if args.profile == "all" else [13, 14]):
                book, = (ROOT/"notebooks").glob(f"{number}_*.ipynb")
                jobs.append(dict(notebook=book.name, number=number))
        for i, job in enumerate(jobs):
            path = (ROOT/"notebooks"/job["notebook"]).resolve(strict=True)
            require(path.is_relative_to(ROOT/"notebooks") and path.suffix == ".ipynb", "notebook path")
            manifest["files"][str(path.relative_to(ROOT))] = digest(path)
            folder = out/f"job_{i}"
            folder.mkdir()
            print(path.name, flush=True)
            with (folder/"run.log").open("w", encoding="utf-8") as log:
                subprocess.run([sys.executable, str(ROOT/"scripts/run_cells.py"), str(path)],
                               cwd=path.parent, check=True, timeout=args.timeout,
                               env=dict(os.environ, NHIS_RESULTS=str(folder)),
                               stdout=log, stderr=subprocess.STDOUT)
            if not args.team and job["number"] == 10:
                check_initial(folder/"multivariate", m)
            elif args.team or job["number"] == 12:
                p, = folder.rglob("paths.csv")
                paths, scores = pd.read_csv(p), pd.read_csv(p.with_name("scores.csv"))
                targets = [job["target"]] if args.team else mp.ms.NAMES
                models = [job["model"]] if args.team else ["ARX", "VARX"]
                for target in targets:
                    for model in models:
                        check_paths(paths, scores, m[mp.ms.COLS[mp.ms.NAMES.index(target)]], model, target)
            else:
                cv, = folder.rglob("eligible_cv.csv")
                check_pair(cv.parent, m, job["number"] - 12)
            manifest["completed"].append(path.name)
            save()
        if not args.team:
            for j in (1, 2):
                trials, scores = pair_study(m, j)
                trials.to_csv(out/f"inner_{j}.csv", index=False)
                scores.to_csv(out/f"outer_{j}.csv", index=False)
                manifest["completed"].append(f"nested_{j}")
                save()
        manifest["status"] = "passed"
    except BaseException as exc:
        manifest.update(status="failed", error=type(exc).__name__)
        raise
    finally:
        save()


if __name__ == "__main__":
    main()
