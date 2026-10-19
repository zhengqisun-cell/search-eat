"""Read-only verification of the published source and evidence; no imports of runtime."""
import ast
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    manifest = json.loads((ROOT / 'publication-manifest.json').read_text())
    for item in manifest['files']:
        path = ROOT / item['path']
        assert path.is_file() and not path.is_symlink(), item['path']
        data = path.read_bytes()
        assert len(data) == item['bytes'], item['path']
        assert hashlib.sha256(data).hexdigest() == item['sha256'], item['path']
        if path.suffix == '.py':
            ast.parse(data, filename=item['path'])
    source = json.loads((ROOT / 'source-manifest.json').read_text())
    assert len(source['files']) == 57
    assert sum(row['sha256'] == row['stable_baseline_sha256'] for row in source['files']) == 55
    actual = sorted(str(p.relative_to(ROOT)) for p in ROOT.rglob('*')
                    if p.is_file() and p.name != 'publication-manifest.json')
    assert actual == sorted(row['path'] for row in manifest['files'])
    print(json.dumps(dict(all_checks_passed=True, published_files=len(actual),
        source_files=57, unchanged_from_stable=55, simulations_started=0)))


if __name__ == '__main__':
    main()
