"""只核验发布文件和下载附件；不导入算法、不启动仿真、不修改存档。"""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def validate(root, entries):
    root = Path(root).resolve()
    errors = []
    for item in entries:
        relative = Path(item['path'])
        path = root / relative
        if relative.is_absolute() or '..' in relative.parts or not path.resolve().is_relative_to(root):
            errors.append(dict(path=str(relative), reason='path escapes verification directory'))
        elif not path.is_file() or path.is_symlink():
            errors.append(dict(path=str(relative), reason='missing file or symbolic link'))
        elif path.stat().st_size != item['bytes'] or digest(path) != item['sha256']:
            errors.append(dict(path=str(relative), reason='size or SHA256 mismatch'))
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets', type=Path, help='已下载的发布附件目录；不自动下载或解压')
    args = parser.parse_args()
    manifest = json.loads((ROOT / 'publication-files.json').read_text())
    errors = validate(ROOT, manifest['files'])
    checked = len(manifest['files'])
    if args.assets:
        assets = json.loads((ROOT / 'assets.json').read_text())
        errors.extend(validate(args.assets, assets['parts']))
        checked += len(assets['parts'])
    print(json.dumps(dict(all_checks_passed=not errors, checked_files=checked, errors=errors,
                          simulations_started=0, algorithms_imported=0, files_written=0), ensure_ascii=False))
    raise SystemExit(0 if not errors else 1)


if __name__ == '__main__':
    main()
