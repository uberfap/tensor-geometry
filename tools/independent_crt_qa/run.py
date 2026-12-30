"""Replay independent CRT QA in a temporary copy. Python stdlib only."""
from argparse import ArgumentParser
from pathlib import Path
import os
import shutil
import subprocess
import sys
import tempfile

def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path.cwd(), help="tensor-geometry checkout")
    parser.add_argument("--toolchain", default="1.85.0", help="rustup toolchain; empty string uses default")
    parser.add_argument("--sparse", action="store_true", help="also test the sparse integer CRT verifier on a checkout containing it")
    args = parser.parse_args()
    source = args.source.resolve()
    here = Path(__file__).resolve().parent
    with tempfile.TemporaryDirectory(prefix="tensor-geometry-qa15-") as tmp:
        dst = Path(tmp)
        for file in ("Cargo.toml", "Cargo.lock", "README.md", "LICENSE", "CHANGELOG.md"):
            shutil.copyfile(source / file, dst / file)
        for folder in ("src", "tests", "examples"):
            shutil.copytree(source / folder, dst / folder)
        fixtures = dst / "tests" / "fixtures"
        fixtures.mkdir(exist_ok=True)
        env = os.environ | {"QA_FIXTURES_DIR": str(fixtures)}
        for script in sorted((here / "generators").glob("*.py")):
            subprocess.run([sys.executable, str(script)], env=env, check=True)
        tests = sorted((here / "rust").glob("*.rs"))
        if args.sparse:
            tests += sorted((here / "rust_sparse").glob("*.rs"))
        for test in tests:
            shutil.copyfile(test, dst / "tests" / test.name)
        cmd = ["cargo"]
        if args.toolchain:
            cmd.append("+" + args.toolchain)
        cmd.extend(["test", "--offline", "--release"])
        for test in tests:
            cmd.extend(["--test", test.stem])
        cmd.extend(["--", "--nocapture"])
        subprocess.run(cmd, cwd=dst, check=True)

if __name__ == "__main__":
    main()
