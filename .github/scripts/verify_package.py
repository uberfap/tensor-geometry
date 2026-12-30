"""Build the README examples as a clean consumer of the package or registry."""

import argparse
import json
import re
from pathlib import Path, PurePosixPath
import subprocess
import tarfile
import tempfile


def metadata(root, *options):
    result = subprocess.check_output(
        ["cargo", "metadata", "--format-version", "1", *options], cwd=root
    )
    return json.loads(result)


# Cargo rewrites Cargo.toml, may normalize Cargo.lock, and adds transport
# metadata. Its Cargo.toml.orig is the original source manifest.
PAYLOAD_ROOTS = {"src", "tests", "examples"}
SOURCE_ROOT_FILES = {"README.md", "LICENSE", "CHANGELOG.md", "Cargo.toml.orig"}
CARGO_FILE_NAMES = {
    "Cargo.toml", "Cargo.lock", ".cargo_vcs_info.json", ".cargo-ok",
    ".cargo-checksum.json",
}


def source_payload_path(path):
    parts = path.parts
    return (
        (len(parts) == 1 and parts[0] in SOURCE_ROOT_FILES)
        or (
            len(parts) > 1
            and parts[0] in PAYLOAD_ROOTS
            and not any(p.startswith(".") or p == "__pycache__" for p in parts[1:])
            and not path.name.endswith(".pyc")
        )
    )


def check_payload(files, package):
    if any(d["kind"] != "dev" for d in package["dependencies"]):
        raise SystemExit("Packaged tensor-geometry has a production dependency")
    checked = set()
    for path in files:
        if path in checked:
            raise SystemExit(f"Duplicate packaged file: {path}")
        if not (
            source_payload_path(path)
            or (len(path.parts) == 1 and path.name in CARGO_FILE_NAMES)
        ):
            raise SystemExit(f"Unexpected packaged file: {path}")
        checked.add(path)
    required = {PurePosixPath(name) for name in SOURCE_ROOT_FILES}
    required.update(PurePosixPath(name) for name in (
        "Cargo.toml", "Cargo.lock", ".cargo_vcs_info.json"
    ))
    if required - checked:
        raise SystemExit("Missing required packaged files: " + ", ".join(
            str(path) for path in sorted(required - checked)
        ))
    return checked


def expected_payload(root, revision):
    # NUL delimiters separate paths unambiguously, including any spaces.
    output = subprocess.check_output(
        ["git", "ls-tree", "-r", "-z", revision, "--",
         *sorted(PAYLOAD_ROOTS), "README.md", "LICENSE", "CHANGELOG.md", "Cargo.toml"],
        cwd=root,
    )
    expected = {}
    for entry in output.split(b"\0"):
        if not entry:
            continue
        metadata_bytes, path_bytes = entry.split(b"\t", 1)
        mode, kind, blob = metadata_bytes.decode("ascii").split()
        source = PurePosixPath(path_bytes.decode("utf-8"))
        path = PurePosixPath("Cargo.toml.orig") if source == PurePosixPath("Cargo.toml") else source
        if not source_payload_path(path):
            raise SystemExit(f"Unexpected tracked source payload path: {source}")
        if kind != "blob" or mode not in ("100644", "100755"):
            raise SystemExit(f"Non-regular tracked source payload: {source}")
        expected[path] = (source, blob)
    return expected


def check_payload_bytes(files, package, root, revision, read_bytes, *, use_git_blobs):
    actual = check_payload(files, package)
    source_paths = {path for path in actual if source_payload_path(path)}
    expected = expected_payload(root, revision)
    if set(expected) != source_paths:
        missing = sorted(set(expected) - source_paths)
        extra = sorted(source_paths - set(expected))
        raise SystemExit(
            "Packaged source path set differs from trusted revision; "
            f"missing={', '.join(map(str, missing)) or '-'}; "
            f"extra={', '.join(map(str, extra)) or '-'}"
        )

    if use_git_blobs:
        # The registry artifact was published on Linux. Use Git object bytes
        # rather than checkout bytes so CRLF checkout conversion on Windows
        # does not cause a false difference. Read blobs in one subprocess.
        ordered = sorted(expected)
        process = subprocess.run(
            ["git", "cat-file", "--batch"],
            input=b"".join(expected[path][1].encode("ascii") + b"\n" for path in ordered),
            stdout=subprocess.PIPE, cwd=root, check=True,
        )
        output = process.stdout
        offset = 0
        for path in ordered:
            newline = output.index(b"\n", offset)
            blob, kind, size = output[offset:newline].split()
            if blob.decode("ascii") != expected[path][1] or kind != b"blob":
                raise SystemExit(f"Unexpected Git object for packaged file: {path}")
            start = newline + 1
            end = start + int(size)
            if output[end:end + 1] != b"\n":
                raise SystemExit(f"Incomplete Git object for packaged file: {path}")
            if output[start:end] != read_bytes(path):
                raise SystemExit(f"Packaged file differs from Git revision: {path}")
            offset = end + 1
        if offset != len(output):
            raise SystemExit("Unexpected trailing Git object data")
    else:
        # A local cargo package uses the actual checkout bytes, including any
        # platform checkout line-ending conversion. Its source paths must
        # nevertheless match the checked-out Git revision exactly.
        for path, (source, _) in expected.items():
            if (root / source).read_bytes() != read_bytes(path):
                raise SystemExit(f"Packaged file differs from checkout: {path}")
    return len(expected)


def archive_entries(crate, prefix):
    entries = {}
    for member in crate:
        parts = member.name.rstrip("/").split("/")
        if parts[0] != prefix or any(part in ("", ".", "..") or "\\" in part for part in parts):
            raise SystemExit(f"Unexpected crate archive entry: {member.name}")
        if member.isdir():
            continue
        if not member.isfile() or len(parts) < 2:
            raise SystemExit(f"Unexpected crate archive entry: {member.name}")
        path = PurePosixPath(*parts[1:])
        if path in entries:
            raise SystemExit(f"Duplicate packaged file: {path}")
        entries[path] = member
    return entries


def registry_paths(directory):
    for file in directory.rglob("*"):
        if file.is_symlink():
            raise SystemExit(f"Unexpected symlink in registry package: {file}")
        if file.is_file():
            yield PurePosixPath(file.relative_to(directory).as_posix())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry-sha", help="Require a registry crate from this Git commit")
    parser.add_argument(
        "--compat-readme-rev",
        action="append",
        default=[],
        help="Also run examples from a pinned Git commit; accepts multiple revisions",
    )
    args = parser.parse_args()
    for rev in args.compat_readme_rev:
        if len(rev) != 40 or any(c not in "0123456789abcdef" for c in rev):
            parser.error("--compat-readme-rev requires a full lowercase Git SHA")
    root = Path(__file__).resolve().parents[2]
    workspace = metadata(root, "--locked", "--no-deps")
    version = next(p["version"] for p in workspace["packages"] if p["name"] == "tensor-geometry")
    prefix = f"tensor-geometry-{version}"
    package_dir = Path(workspace["target_directory"]) / "package"
    dependency = {"version": f"={version}"}
    if not args.registry_sha:
        subprocess.run(["cargo", "package", "--locked"], cwd=root, check=True)
        dependency["path"] = str(package_dir / prefix)

    with tempfile.TemporaryDirectory() as tmp:
        consumer = Path(tmp)
        spec = ", ".join(f"{key} = {json.dumps(value)}" for key, value in dependency.items())
        (consumer / "Cargo.toml").write_text(
            '[package]\nname = "tensor_geometry_consumer"\nversion = "0.0.0"\nedition = "2024"\n'
            f'[dependencies]\ntensor-geometry = {{ {spec} }}\n[workspace]\n', encoding="utf-8"
        )
        (consumer / "src").mkdir()
        main_rs = consumer / "src" / "main.rs"
        main_rs.write_text("fn main() {}", encoding="utf-8")
        package = next(p for p in metadata(consumer)["packages"] if p["name"] == "tensor-geometry")
        directory = Path(package["manifest_path"]).parent
        if args.registry_sha:
            vcs = json.loads((directory / ".cargo_vcs_info.json").read_text(encoding="utf-8"))
            if not (package["source"] or "").startswith("registry+") or (
                vcs["git"]["sha1"] != args.registry_sha or vcs["git"].get("dirty")
            ):
                raise SystemExit("Unexpected crate source or Git revision")
            payload_count = check_payload_bytes(
                registry_paths(directory), package, root, args.registry_sha,
                lambda path: (directory / path).read_bytes(), use_git_blobs=True,
            )
        else:
            if directory.resolve() != Path(dependency["path"]).resolve():
                raise SystemExit("Expected the unpacked crate")
            # Cargo's local verification creates build files in the extracted
            # directory. Check the distributable archive, not that scratch tree.
            with tarfile.open(package_dir / f"{prefix}.crate", "r:gz") as crate:
                entries = archive_entries(crate, prefix)
                payload_count = check_payload_bytes(
                    entries, package, root, "HEAD",
                    lambda path: crate.extractfile(entries[path]).read(), use_git_blobs=False,
                )
        print(f"Verified the exact path set and original bytes of {payload_count} source/fixture files")
        readme = (directory / "README.md").read_text(encoding="utf-8")
        if readme != (root / "README.md").read_text(encoding="utf-8"):
            raise SystemExit("Packaged README differs from the checkout")
        examples = [block.split("```", 1)[0] for block in readme.split("```rust\n")[1:]]
        if not examples:
            raise SystemExit("No Rust examples found")
        current_count = len(examples)
        compatibility_counts = []
        for rev in args.compat_readme_rev:
            baseline = subprocess.check_output(
                ["git", "show", f"{rev}:README.md"], cwd=root
            ).decode("utf-8")
            old_examples = [
                block.split("```", 1)[0] for block in baseline.split("```rust\n")[1:]
            ]
            if not old_examples:
                raise SystemExit("No Rust examples found in the compatibility README")
            compatibility_counts.append((rev, len(old_examples)))
            examples.extend(re.sub(r"\badelica(?=::)", "tensor_geometry", block) for block in old_examples)
        main_rs.write_text(
            "fn main() {\n" + "\n".join("{" + body + "}" for body in examples) + "\n}",
            encoding="utf-8",
        )
        subprocess.run(["cargo", "run", "--release", "--locked", "--offline"], cwd=consumer, check=True)
        print(f"Verified tensor-geometry {version} and {current_count} packaged examples")
        for rev, count in compatibility_counts:
            print(f"Verified {count} compatibility examples at {rev}")


if __name__ == "__main__":
    main()
