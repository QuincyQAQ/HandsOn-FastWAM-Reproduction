"""Restore the USD scene's external textures, people and hospital assets."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import lzma
from pathlib import Path
import shutil
import tempfile
import time
from urllib.error import URLError
from urllib.request import urlopen


HERE = Path(__file__).resolve().parent
BLOCK = 1024 * 1024


def matches(path, entry):
    if not path.is_file() or path.stat().st_size != entry["bytes"]:
        return False
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(BLOCK), b""):
            digest.update(block)
    return digest.hexdigest() == entry["sha256"]


def restore(entry, output, handson, from_assets, verify_only):
    target = output / entry["path"]
    if matches(target, entry):
        return
    if verify_only:
        raise ValueError(f"Missing or mismatched asset: {target}")
    source = None
    if "xz" in entry:
        source = HERE / entry["xz"]
    elif "handson_path" in entry:
        source = handson / entry["handson_path"]
    elif from_assets is not None:
        source = from_assets / entry["path"]
    if source is not None and not source.is_file():
        raise FileNotFoundError(f"Source for {target.name} is missing: {source}")

    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent, suffix=".part", delete=False) as tmp:
        temporary = Path(tmp.name)
    try:
        if "xz" in entry:
            with lzma.open(source, "rb") as compressed, temporary.open("wb") as sink:
                shutil.copyfileobj(compressed, sink, length=BLOCK)
        elif source is not None:
            shutil.copyfile(source, temporary)
        else:
            for attempt in range(3):
                try:
                    with urlopen(entry["url"], timeout=60) as response, temporary.open("wb") as sink:
                        shutil.copyfileobj(response, sink, length=BLOCK)
                    break
                except (URLError, TimeoutError, ConnectionError):
                    if attempt == 2:
                        raise
                    time.sleep(2 ** attempt)
        if not matches(temporary, entry):
            raise ValueError(f"Size or SHA-256 mismatch for {entry['path']} from {source or entry['url']}")
        temporary.chmod(0o644)
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--handson", type=Path, default=HERE.parent / "HandsOn",
                        help="Restored HandsOn checkout containing the original task textures")
    parser.add_argument("--scene-dir", type=Path,
                        help="Destination for handson_station.usdc and assets/ (default: this script's directory)")
    parser.add_argument("--output", type=Path,
                        help="Override the assets/ destination. The station is written to its parent unless --scene-dir is set")
    parser.add_argument("--from-assets", type=Path,
                        help="Read NVIDIA files from an existing scene/assets mirror for offline restoration")
    parser.add_argument("--verify-only", action="store_true",
                        help="Check every file in the destination without writing or downloading")
    parser.add_argument("--workers", type=int, default=6, help="Parallel files to restore")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    scene = args.scene_dir or (args.output.parent if args.output else HERE)
    assets = args.output or scene / "assets"
    manifest = json.loads((HERE / "assets-manifest.json").read_text())
    restore(manifest["station"], scene, args.handson, None, args.verify_only)
    entries = manifest["files"]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        tasks = [pool.submit(restore, entry, assets, args.handson, args.from_assets, args.verify_only)
                 for entry in entries]
        for task in tasks:
            task.result()
    print(f"Verified {scene / manifest['station']['path']} and {len(entries)} assets in {assets}")


if __name__ == "__main__":
    main()
