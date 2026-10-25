#!/usr/bin/env python3
"""Check source integrity, allowed file types, JSON, and Python syntax without loading patient data."""

import hashlib
import json
from pathlib import Path


def main():
    root = Path(__file__).resolve().parent
    expected = {}
    for line in (root / 'SHA256SUMS').read_text(encoding='utf-8').splitlines():
        digest, name = line.split('  ', 1)
        path = Path(name)
        if path.is_absolute() or '..' in path.parts or name in expected:
            raise ValueError("Unsafe or duplicate manifest path")
        expected[name] = digest
    actual = {p.relative_to(root).as_posix() for p in root.rglob('*')
              if p.is_file() and not ({'.git', '__pycache__'} & set(p.relative_to(root).parts))}
    if actual != set(expected) | {'SHA256SUMS'}:
        raise ValueError("Files differ from the manifest; check missing files or newly generated local artifacts")
    syntax_count = 0
    allowed = {'.py', '.md', '.json', '.txt', '.yml', '.sh'}
    for name, digest in expected.items():
        path = root / name
        if path.is_symlink() or (path.suffix not in allowed and path.name not in {'SHA256SUMS', '.gitignore'}):
            raise ValueError("Disallowed file type or symlink in package: " + name)
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError("SHA-256 mismatch: " + name)
        text = raw.decode('utf-8')
        if path.suffix == '.py':
            compile(text, name, 'exec')
            syntax_count += 1
        elif path.suffix == '.json':
            json.loads(text)
    manifest = json.loads((root / 'PACKAGE_MANIFEST.json').read_text(encoding='utf-8'))
    rows = manifest['files']
    named = {row['path'] for row in rows}
    if len(named) != len(rows) or named != actual - {'PACKAGE_MANIFEST.json', 'SHA256SUMS'}:
        raise ValueError("Package inventory differs from actual files")
    for row in rows:
        path = root / row['path']
        if row['sha256'] != expected[row['path']] or row['bytes'] != path.stat().st_size:
            raise ValueError("Package inventory metadata mismatch: " + row['path'])
    print(json.dumps({'status': 'PASS', 'files': len(expected),
                      'python_sources': syntax_count, 'validation_scope': 'source_integrity_and_syntax'},
                     ensure_ascii=False))


if __name__ == '__main__':
    main()
