"""Regression controls for exact package payload replay (stdlib only)."""
import io
from pathlib import Path, PurePosixPath
import subprocess
import tarfile
import tempfile
import unittest

from verify_package import archive_entries, check_payload_bytes


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args], stderr=subprocess.STDOUT)


def path(s):
    return PurePosixPath(s)


class TestPackagedPayload(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        git(self.root, "init", "-q")
        git(self.root, "config", "user.email", "test@example.invalid")
        git(self.root, "config", "user.name", "Package Test")
        git(self.root, "config", "core.autocrlf", "false")
        self.sources = {
            "src/lib.rs": b"pub fn answer() -> u32 { 42 }\n",
            "tests/fixtures/a.bin": b"\x00\xff\n",
            "examples/demo.rs": b"fn main() {}\n",
            "README.md": b"# Test\n",
            "LICENSE": b"Test license\n",
            "CHANGELOG.md": b"## 1.0.0\n",
            "Cargo.toml": b"[package]\nname = \"example\"\nversion = \"1.0.0\"\n",
        }
        for name, value in self.sources.items():
            file = self.root / name
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_bytes(value)
        git(self.root, "add", ".")
        git(self.root, "commit", "-qm", "test")
        self.rev = git(self.root, "rev-parse", "HEAD").decode().strip()
        self.payload = {
            path("Cargo.toml.orig" if name == "Cargo.toml" else name): content
            for name, content in self.sources.items()
        }
        self.payload.update({
            path("Cargo.toml"): b"normalized",
            path("Cargo.lock"): b"lock",
            path(".cargo_vcs_info.json"): b"{}",
        })

    def verify(self, use_git_blobs=True):
        return check_payload_bytes(
            self.payload, {"dependencies": []}, self.root, self.rev,
            self.payload.__getitem__, use_git_blobs=use_git_blobs,
        )

    def test_exact_package_and_platform_checkout(self):
        self.assertEqual(self.verify(), len(self.sources))
        # Simulate a CRLF working tree on Windows without relying on system
        # Git configuration or mutating the committed input.
        (self.root / "src/lib.rs").write_bytes(self.sources["src/lib.rs"].replace(b"\n", b"\r\n"))
        self.assertEqual(self.verify(), len(self.sources))  # registry compares Git bytes
        self.payload[path("src/lib.rs")] = (self.root / "src/lib.rs").read_bytes()
        self.assertEqual(self.verify(False), len(self.sources))  # local uses checkout
        with self.assertRaisesRegex(SystemExit, "differs from Git revision"):
            self.verify()

    def test_modified_binary_fixture(self):
        self.payload[path("tests/fixtures/a.bin")] = b"\x00\xfe\n"
        with self.assertRaisesRegex(SystemExit, "differs from Git revision: tests/fixtures/a.bin"):
            self.verify()

    def test_modified_original_manifest(self):
        self.payload[path("Cargo.toml.orig")] += b"# changed\n"
        with self.assertRaisesRegex(SystemExit, "differs from Git revision: Cargo.toml.orig"):
            self.verify()

    def test_missing_source(self):
        del self.payload[path("src/lib.rs")]
        with self.assertRaisesRegex(SystemExit, "missing=src/lib.rs"):
            self.verify()

    def test_extra_allowed_category(self):
        self.payload[path("src/injected.rs")] = b"// not tracked\n"
        with self.assertRaisesRegex(SystemExit, "extra=src/injected.rs"):
            self.verify()

    def test_missing_required_metadata(self):
        del self.payload[path("Cargo.toml.orig")]
        with self.assertRaisesRegex(SystemExit, "Missing required packaged files"):
            self.verify()

    def test_duplicate_archive_entry_and_nonregular(self):
        for names, type_, error in [
            (["test/src/lib.rs", "test/src/lib.rs"], tarfile.REGTYPE, "Duplicate"),
            (["test/src/../lib.rs"], tarfile.REGTYPE, "Unexpected"),
            (["test//src/lib.rs"], tarfile.REGTYPE, "Unexpected"),
            (["test/src/symlink"], tarfile.SYMTYPE, "Unexpected"),
        ]:
            with self.subTest(names=names):
                archive = io.BytesIO()
                with tarfile.open(fileobj=archive, mode="w") as crate:
                    for name in names:
                        member = tarfile.TarInfo(name)
                        member.type = type_
                        crate.addfile(member)
                archive.seek(0)
                with tarfile.open(fileobj=archive, mode="r") as crate:
                    with self.assertRaisesRegex(SystemExit, error):
                        archive_entries(crate, "test")


if __name__ == "__main__":
    unittest.main()
