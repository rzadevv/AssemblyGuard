"""Download the FR3 model from MuJoCo Menagerie and check it."""

import argparse
import shutil
import subprocess
from hashlib import file_digest, sha256
from pathlib import Path
from tempfile import TemporaryDirectory

REPOSITORY = 'https://github.com/google-deepmind/mujoco_menagerie.git'
REVISION = '526cc497b73413ecd990200b926be9357c6e6b26'
ASSET_DIR = Path(__file__).resolve().parents[1] / 'assets' / 'franka_fr3'
EXPECTED_DIGEST = 'ea40e0f06f7ab1554a926332e64c7c97dbf0bb0cd53980c7e6d65c59f6141ffe'


def verify_assets(directory: Path) -> None:
    manifest = sha256()
    for path in sorted(directory.rglob('*')):
        if path.is_file():
            with path.open('rb') as stream:
                digest = file_digest(stream, 'sha256').hexdigest()
            name = path.relative_to(directory).as_posix()
            manifest.update(f'{digest}  {name}\n'.encode())
    if manifest.hexdigest() != EXPECTED_DIGEST:
        raise ValueError(f'{directory} does not match the pinned FR3 assets')


def fetch_checkout(directory: Path) -> None:
    commands = [
        ['init', '--quiet'],
        ['remote', 'add', 'origin', REPOSITORY],
        ['fetch', '--quiet', '--depth=1', '--filter=blob:none', 'origin', REVISION],
        ['sparse-checkout', 'set', 'franka_fr3'],
        ['checkout', '--quiet', '--detach', 'FETCH_HEAD'],
    ]
    for command in commands:
        subprocess.run(['git', *command], cwd=directory, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--menagerie', type=Path, help='Reuse an existing Menagerie checkout.')
    args = parser.parse_args()
    try:
        if ASSET_DIR.exists():
            verify_assets(ASSET_DIR)
        else:
            ASSET_DIR.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=ASSET_DIR.parent) as workdir:
                checkout = args.menagerie
                if checkout is None:
                    checkout = Path(workdir)
                    fetch_checkout(checkout)
                source = checkout / 'franka_fr3'
                verify_assets(source)
                staged = Path(workdir) / 'verified-fr3'
                shutil.copytree(source, staged)
                staged.rename(ASSET_DIR)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f'FR3 asset setup failed: {error}\n')
    print(f'Verified FR3 assets from Menagerie {REVISION} in {ASSET_DIR}')


if __name__ == '__main__':
    main()
