#!/usr/bin/env python3
"""Check Git index asset blobs, or every commit in a revision range.

Only uses the Python standard library, Git and Git LFS. Never stages files,
downloads assets, or modifies the working tree / user's index.
"""

import argparse
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import tempfile

USDA_LIMIT = 1024 * 1024
POINTER_LIMIT = 1024
POINTER = re.compile(
    rb"version https://git-lfs.github.com/spec/v1\n"
    rb"oid sha256:[0-9a-f]{64}\nsize (0|[1-9][0-9]*)\n"
)


class Checker:
    def __init__(self, root, project, env):
        self.root = root
        # Git index paths, rename records and cached attributes are repository-relative.
        self.prefix = project.relative_to(root)
        self.assets = (self.prefix / "assets").as_posix() + "/"
        self.pathspec = ":(literal)" + self.assets
        self.env = env
        self.sizes = {}
        self.pointers = {}

    def git(self, *args, data=None):
        return subprocess.run(
            ["git", *args], cwd=self.root, env=self.env, input=data,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True,
        ).stdout

    def index_assets(self):
        entries = {}
        for record in self.git("ls-files", "--stage", "-z", "--", self.pathspec).split(b"\0"):
            if not record:
                continue
            meta, path = record.split(b"\t", 1)
            mode, oid, stage = meta.split()
            if stage != b"0":
                raise ValueError("Unresolved asset conflicts in the index.")
            if mode in (b"100644", b"100755"):
                entries[os.fsdecode(path)] = oid.decode()
        return entries

    def tree_assets(self, revision):
        entries = {}
        for record in self.git("ls-tree", "-r", "-z", revision, "--", self.pathspec).split(b"\0"):
            if record:
                meta, path = record.split(b"\t", 1)
                mode, kind, oid = meta.split()
                if mode in (b"100644", b"100755") and kind == b"blob":
                    entries[os.fsdecode(path)] = oid.decode()
        return entries

    def load_pointers(self, oids):
        unknown = sorted(set(oids) - self.sizes.keys())
        if unknown:
            data = ("\n".join(unknown) + "\n").encode()
            for line in self.git("cat-file", "--batch-check", data=data).splitlines():
                oid, kind, size = line.split()
                if kind != b"blob":
                    raise ValueError("Expected a Git blob for the asset.")
                self.sizes[oid.decode()] = int(size)
        small = sorted(oid for oid in set(oids)
                       if self.sizes[oid] < POINTER_LIMIT and oid not in self.pointers)
        if not small:
            return
        data = self.git("cat-file", "--batch", data=("\n".join(small) + "\n").encode())
        offset = 0
        for oid in small:
            end = data.index(b"\n", offset)
            size = self.sizes[oid]
            blob = data[end + 1:end + 1 + size]
            offset = end + 1 + size + 1
            match = POINTER.fullmatch(blob)
            valid = match is not None and int(match.group(1)) <= 2**63 - 1
            # Let Git LFS validate less common pointers, including extensions.
            if not valid and blob.startswith(b"version https://git-lfs.github.com/spec/"):
                result = subprocess.run(
                    ["git", "lfs", "pointer", "--check", "--strict", "--stdin"],
                    cwd=self.root, env=self.env, input=blob,
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                )
                if result.returncode not in (0, 1, 2):
                    raise ValueError("LFS pointer check failed. Verify that Git LFS is installed.")
                valid = result.returncode == 0
            self.pointers[oid] = valid

    def filters(self, paths):
        if not paths:
            return {}
        data = b"".join(os.fsencode(p) + b"\0" for p in paths)
        fields = self.git("check-attr", "--cached", "-z", "--stdin", "filter", data=data).split(b"\0")
        return {os.fsdecode(fields[i]): fields[i + 2] for i in range(0, len(fields) - 1, 3)}

    def renamed_sources(self, parent):
        fields = self.git("diff", "--cached", "--name-status", "-z", "--find-renames", parent).split(b"\0")
        sources = {}
        i = 0
        while i < len(fields) - 1:
            status = fields[i]
            if status.startswith((b"R", b"C")):
                sources[os.fsdecode(fields[i + 2])] = os.fsdecode(fields[i + 1])
                i += 3
            else:
                i += 2
        return sources

    def check(self, parents, label, *, historical=False):
        entries = self.index_assets()
        if not entries:
            if historical:
                print(f"Asset LFS: {label}: skipped (no files under {self.assets}).")
                return True
            if any(self.tree_assets(parent) for parent in parents):
                print(f"Asset LFS: {label}: all files under {self.assets} staged for deletion.")
                return True
            raise ValueError(f"No staged assets under {self.assets}. Check the project directory and index.")
        filters = self.filters(entries)
        previous_lfs = set()
        for parent in parents:
            previous = self.tree_assets(parent)
            self.load_pointers(previous.values())
            renamed = self.renamed_sources(parent)
            for path in entries:
                old_oid = previous.get(renamed.get(path, path))
                if self.pointers.get(old_oid, False):
                    previous_lfs.add(path)
        self.load_pointers(entries.values())
        errors = []
        for path, oid in entries.items():
            size = self.sizes[oid]
            pointer = self.pointers.get(oid, False)
            tracked = filters.get(path) == b"lfs"
            reason = None
            if path.lower().endswith('.usda'):
                if tracked or pointer:
                    reason = "Keep USDA as plain Git text. Remove the LFS rule and stage the complete file again"
                elif size > USDA_LIMIT:
                    reason = f"{size:,} bytes exceed 1 MiB. Move large arrays to internal USDC layers"
            elif (pointer or path in previous_lfs) and not tracked:
                reason = "missing staged filter=lfs rule for an existing LFS asset"
            elif tracked and not pointer and size != 0:
                # Git LFS deliberately leaves empty files as empty Git blobs.
                reason = "expected a valid staged LFS pointer for this asset"
            if reason:
                errors.append((path, reason))
        if not errors:
            print(f"Asset LFS: {label}: passed ({len(entries)} staged asset files under {self.assets}).")
            return True
        print(f"Asset LFS: {label}: check failed:", file=sys.stderr)
        for path, reason in errors:
            print(f"  {path!r}: {reason}", file=sys.stderr)
        text_errors = [path for path, _ in errors if path.lower().endswith('.usda')]
        binary_errors = [path for path, _ in errors if not path.lower().endswith('.usda')]
        if text_errors:
            print("\nKeep USDA entry points as plain Git text. Move mesh arrays to USDC to meet the size limit."
                  "\nFor an LFS pointer, download the full asset before removing the rule. Stage the complete entry file.",
                  file=sys.stderr)
        print("\nFrom the DexJoCo2 project directory:", file=sys.stderr)
        for path in binary_errors[:10]:
            local = Path(path).relative_to(self.prefix).as_posix()
            print(f"  git lfs track --filename {shlex.quote(local)}", file=sys.stderr)
        if binary_errors:
            print("  git add .gitattributes", file=sys.stderr)
        for path, _ in errors[:10]:
            local = Path(path).relative_to(self.prefix).as_posix()
            print(f"  git add --renormalize -- {shlex.quote(local)}", file=sys.stderr)
        print("Review your working tree first. Restaging includes all current changes to the file. "
              "Update and stage any nested .gitattributes files as well.", file=sys.stderr)
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--range", dest="revision_range", metavar="BASE..HEAD",
                        help="Check each commit in the range with an isolated temporary index")
    args = parser.parse_args()
    project = Path(__file__).resolve().parents[2]
    root = Path(subprocess.check_output(
        ["git", "rev-parse", "--show-toplevel"], cwd=project, text=True,
    ).rstrip("\n"))
    env = os.environ.copy()
    checker = Checker(root, project, env)
    if args.revision_range:
        commits = checker.git("rev-list", "--reverse", "--topo-order", args.revision_range, "--").decode().splitlines()
        with tempfile.TemporaryDirectory(prefix="asset-lfs-index-") as directory:
            checker.env = {**env, "GIT_INDEX_FILE": str(Path(directory) / "index")}
            for commit in commits:
                checker.git("read-tree", commit)
                parents = checker.git("show", "-s", "--format=%P", commit).decode().split()
                if not checker.check(parents, commit[:12], historical=True):
                    print("Range checks inspect every commit. Fix the commit that introduced the large file. "
                          "Converting to LFS later leaves that file in history.", file=sys.stderr)
                    return 1
        print(f"Asset LFS: checked {len(commits)} commits.")
        return 0
    result = subprocess.run(["git", "rev-parse", "--verify", "HEAD"], cwd=root, env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    parents = [result.stdout.decode().strip()] if result.returncode == 0 else []
    merge_head = Path(checker.git("rev-parse", "--path-format=absolute", "--git-path", "MERGE_HEAD").decode().strip())
    if merge_head.exists():
        parents.extend(merge_head.read_text().split())
    return 0 if checker.check(parents, "index") else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        print(f"Asset LFS: check failed: {exc}", file=sys.stderr)
        if isinstance(exc, subprocess.CalledProcessError) and exc.stderr:
            print(os.fsdecode(exc.stderr), file=sys.stderr)
        sys.exit(1)
