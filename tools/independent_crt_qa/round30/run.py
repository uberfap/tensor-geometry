"""Replay upgrade-specific independent exact CRT QA in a temporary source copy."""
from argparse import ArgumentParser
from pathlib import Path
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile

def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="checkout of the exact source pin in README")
    parser.add_argument("--toolchain", default="1.85.0", help="rustup toolchain; empty means default")
    parser.add_argument("--baseline", action="store_true", help="ordinary exact rational API: #292 or later")
    parser.add_argument("--rational", action="store_true", help="mixed network and affine wrapper: #295")
    parser.add_argument("--determinant", action="store_true", help="signed determinant and SCC bounds: #295 at 92622a1 or later")
    parser.add_argument("--exact-scc", action="store_true", help="require canonical SCC L1 cap (not later tighter bounds)")
    parser.add_argument("--strategic", action="store_true", help="run #297 built-in independent strategic square fixtures")
    parser.add_argument("--research", action="store_true", help="also run stand-alone exact mathematical investigations")
    args = parser.parse_args()
    if not any((args.baseline,args.rational,args.determinant,args.strategic,args.research)):
        args.baseline=True
    source=args.source.resolve()
    here=Path(__file__).resolve().parent
    with tempfile.TemporaryDirectory(prefix="tensor-geometry-qa30-") as tmp:
        dst=Path(tmp)
        for file in ("Cargo.toml","Cargo.lock","README.md","LICENSE","CHANGELOG.md"):
            shutil.copyfile(source/file,dst/file)
        for folder in ("src","tests","examples"):
            shutil.copytree(source/folder,dst/folder)
        fixtures=dst/"tests"/"fixtures"
        fixtures.mkdir(exist_ok=True)
        env=os.environ.copy()
        env.update(QA_FIXTURES_DIR=str(fixtures),PYTHONDONTWRITEBYTECODE="1")
        if args.exact_scc:
            env["QA_EXACT_SCC"]="1"
        else:
            env.pop("QA_EXACT_SCC",None)
        def run(script,*params):
            subprocess.run([sys.executable,str(here/"generators"/script),*map(str,params)],env=env,check=True)
        for script, name in [
            ("rational_mixed_oracle.py","qa30_mixed_rational.txt"),
            ("rational_arithmetic_oracle.py","qa30_rational_arithmetic.txt"),
            ("rational_rect_oracle.py","qa30_rational_rect.txt"),
            ("big_det_oracle.py","qa30_big_det.txt"),
        ]:
            run(script,fixtures/name)
        for line in (here/"FIXTURES.sha256").read_text().splitlines():
            sha,name=line.split()
            assert hashlib.sha256((fixtures/name).read_bytes()).hexdigest()==sha,name
        if args.research:
            run("legacy_square_oracle.py")
            legacy=fixtures/"qa15_square.txt"
            for name in ("frobenius_bound.py","orientation_bound.py","content_scaling.py","content_preclear.py"):
                run(name)
            for name in ("square_prefix.py","square_simple_l1.py","support_determinant.py"):
                run(name,legacy)
            run("strategic_square_oracle.py",legacy,fixtures/"qa30_strategic_square.txt")
        tests=[]
        for enabled,folder in [(args.baseline,"rust_baseline"),(args.rational,"rust_rational"),(args.determinant,"rust_determinant")]:
            if enabled:
                for test in sorted((here/folder).glob("*.rs")):
                    shutil.copyfile(test,dst/"tests"/test.name)
                    tests.append(test.stem)
        if args.strategic:
            tests.append("modular_square_strategic")
        if tests:
            cmd=["cargo"]
            if args.toolchain:
                cmd.append("+"+args.toolchain)
            cmd.extend(["test","--offline","--release"])
            for name in tests:
                cmd.extend(["--test",name])
            cmd.extend(["--","--nocapture"])
            subprocess.run(cmd,cwd=dst,env=env,check=True)

if __name__=="__main__":
    main()
