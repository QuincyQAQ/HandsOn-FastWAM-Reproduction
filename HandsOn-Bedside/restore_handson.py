"""Restore the exact HandsOn/Isaac Lab runtime used by the bedside replay."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
RUNTIME = HERE / "runtime"
ISAAC_DIR = Path("third_party/IsaacLab-HandsOn")


def git_blob_id(path):
    if not path.is_file() or path.is_symlink():
        return None
    digest = hashlib.sha1(f"blob {path.stat().st_size}\0".encode())
    with path.open("rb") as reader:
        for chunk in iter(lambda: reader.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify(root, manifest):
    for relative, mode, expected in manifest:
        path = root / relative
        if git_blob_id(path) != expected:
            raise ValueError(f"Missing or changed runtime file: {path} (expected Git blob {expected})")
        if mode == "100755" and not os.access(path, os.X_OK):
            raise ValueError(f"Missing execute permission on {path}")


def source_tree(source, commit, scratch, sparse=()):
    # Local unpacked source and ordinary Git working copies are both accepted.
    # Only the files in the pinned manifest will be copied out of them.
    local = Path(source).expanduser()
    if local.is_dir() and not (local / "objects").is_dir():
        return local.resolve()
    git_source = str(local.resolve()) if local.is_dir() else source

    def git(*args):
        subprocess.run(["git", "-C", str(scratch), *args], check=True)

    scratch.mkdir()
    git("init", "--quiet")
    git("config", "core.autocrlf", "false")
    git("remote", "add", "origin", git_source)
    if sparse:
        git("sparse-checkout", "set", "--cone", *sparse)
    git("fetch", "--quiet", "--depth=1", "--filter=blob:none", "origin", commit)
    git("checkout", "--quiet", "--detach", commit)
    return scratch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path, default=HERE / "HandsOn")
    parser.add_argument("--handson-source", default="https://github.com/TsinghuaC3I/HandsOn.git",
                        help="Pinned upstream Git URL, local bare mirror or unpacked HandsOn source")
    parser.add_argument("--isaaclab-source", default="https://github.com/isaac-sim/IsaacLab.git",
                        help="Pinned upstream Git URL, local bare mirror or unpacked Isaac Lab source")
    options = parser.parse_args()
    destination = options.destination.expanduser().resolve()
    provenance = json.loads((RUNTIME / "restore.json").read_text())
    manifest = []
    for line in (RUNTIME / "runtime-files.tsv").read_text().splitlines():
        mode, expected, relative = line.split("\t", 2)
        manifest.append((Path(relative), mode, expected))

    if destination.exists():
        verify(destination, manifest)
    else:
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".bedside-restore-", dir=destination.parent) as temp:
            staging = Path(temp)
            handson = source_tree(options.handson_source, provenance["upstream"], staging / "handson-src")
            lab = source_tree(options.isaaclab_source, provenance["isaaclab_upstream"],
                              staging / "isaaclab-src", ("apps", "source"))
            overlay = HERE.parent / "overlay"
            patched = {Path(row["path"]) for row in
                       provenance["modified_files"] + provenance["additional_runtime_files"]}
            result = staging / "result"
            for relative, mode, _ in manifest:
                if relative == Path("run_handson_sim.sh"):
                    src = RUNTIME / relative
                elif relative in patched:
                    src = overlay / relative
                elif ISAAC_DIR in relative.parents:
                    src = lab / relative.relative_to(ISAAC_DIR)
                else:
                    src = handson / relative
                output = result / relative
                output.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, output)
                output.chmod(0o755 if mode == "100755" else 0o644)
            verify(result, manifest)
            (result / ".provenance").mkdir()
            shutil.copyfile(RUNTIME / "restore.json", result / ".provenance/restore.json")
            result.rename(destination)
    print(f"Verified {len(manifest)} pinned runtime files in {destination}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        sys.exit(str(error))
