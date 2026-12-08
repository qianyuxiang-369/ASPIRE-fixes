#!/usr/bin/env python3
"""Download and extract RoboCasa365 assets, including split NVIDIA Lightwheel zips."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import zipfile

from huggingface_hub import HfApi, hf_hub_download


def extract_zip_parallel(zip_path: Path, dest_dir: Path, workers: int = 12) -> None:
    """Extract ``zip_path`` into ``dest_dir`` using multiple worker threads."""
    with zipfile.ZipFile(zip_path, "r") as zf:
        infos = zf.infolist()
        dirs = {
            dest_dir / Path(info.filename)
            if info.is_dir()
            else (dest_dir / Path(info.filename)).parent
            for info in infos
        }
        for directory in sorted(dirs):
            directory.mkdir(parents=True, exist_ok=True)
        files = [info.filename for info in infos if not info.is_dir()]

    def worker(chunk: list[str]) -> None:
        with zipfile.ZipFile(zip_path, "r") as zf:
            for name in chunk:
                out = dest_dir / name
                if not out.exists() or out.stat().st_size == 0:
                    with zf.open(name) as src, open(out, "wb") as dst:
                        shutil.copyfileobj(src, dst)

    chunks = [files[idx::workers] for idx in range(workers)]
    with ThreadPoolExecutor(max_workers=workers) as executor:
        list(executor.map(worker, chunks))


def main() -> None:
    import robocasa

    assets_root = Path(robocasa.__path__[0]) / "models" / "assets"
    textures_dir = assets_root
    fixtures_dir = assets_root / "fixtures"
    objects_dir = assets_root / "objects"
    lw_objects_dir = objects_dir / "lightwheel"
    objects_dir.mkdir(parents=True, exist_ok=True)
    lw_objects_dir.mkdir(parents=True, exist_ok=True)

    core_archives = (
        ("textures.zip", textures_dir),
        ("generative_textures.zip", textures_dir),
        ("fixtures.zip", assets_root),
        ("objaverse.zip", objects_dir),
        ("aigen_objs.zip", objects_dir),
    )
    for filename, dest in core_archives:
        zip_path = Path(
            hf_hub_download(
                repo_id="robocasa/robocasa-assets",
                repo_type="dataset",
                filename=filename,
                revision="main",
            )
        )
        extract_zip_parallel(zip_path, dest)

    api = HfApi()
    repo_files = api.list_repo_files(
        repo_id="nvidia/PhysicalAI-Kitchen-Assets", repo_type="dataset"
    )
    for prefix, dest in (
        ("fixtures_lightwheel/", fixtures_dir),
        ("objects_lightwheel/", lw_objects_dir),
    ):
        zips = [path for path in repo_files if path.startswith(prefix) and path.endswith(".zip")]
        for path in zips:
            zip_path = Path(
                hf_hub_download(
                    repo_id="nvidia/PhysicalAI-Kitchen-Assets",
                    repo_type="dataset",
                    filename=path,
                    revision="main",
                )
            )
            extract_zip_parallel(zip_path, dest)


if __name__ == "__main__":
    main()
