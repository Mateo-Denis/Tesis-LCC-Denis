"""Write SHA-256 hashes for evaluation code, data, the new test, and adapter."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Iterable, List


ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
PROCESSED = ROOT / "data" / "processed"
ADAPTER = ROOT / "models" / "runs" / "M_modular"
OUTPUT = HERE / "sha256_manifest.json"

DATA_FILES = (
    "records.jsonl",
    "sft_modular_train.jsonl",
    "eval_extract.jsonl",
    "eval_formalize.jsonl",
    "eval_prove.jsonl",
    "modular_data_splits.json",
)
PROTOCOL_DATA_FILES = (
    "few_shot_manifest.json",
    "prove_test_seed43.jsonl",
    "prove_test_seed43_manifest.json",
    "ergotts_manual_review_sample_seed43.jsonl",
    "training_environment_versions.json",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def entries(paths: Iterable[Path]) -> List[Dict[str, object]]:
    result = []
    for path in sorted(paths, key=lambda item: item.as_posix()):
        if not path.is_file():
            raise FileNotFoundError(f"Required hash input is missing: {path}")
        resolved = path.resolve()
        try:
            relative = resolved.relative_to(ROOT.resolve()).as_posix()
        except ValueError as exc:
            raise ValueError(f"Hash input is outside the workspace: {path}") from exc
        result.append(
            {
                "path": relative,
                "size_bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            }
        )
    return result


def main() -> None:
    scripts = sorted(HERE.glob("*.py"))
    data_paths = [PROCESSED / filename for filename in DATA_FILES]
    protocol_data_paths = [HERE / filename for filename in PROTOCOL_DATA_FILES]
    adapter_paths = [
        path
        for path in ADAPTER.rglob("*")
        if path.is_file()
    ]
    manifest = {
        "algorithm": "SHA-256",
        "scope": {
            "scripts": entries(scripts),
            "training_and_evaluation_data": entries(data_paths),
            "protocol_and_test_data": entries(protocol_data_paths),
            "adapter_package": entries(adapter_paths),
        },
    }
    OUTPUT.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(
        json.dumps(
            {
                "manifest": str(OUTPUT),
                "files_hashed": sum(
                    len(group) for group in manifest["scope"].values()
                ),
                "adapter_files": len(manifest["scope"]["adapter_package"]),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
