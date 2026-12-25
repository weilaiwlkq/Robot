"""Pin the portable experiment. Regenerate explicitly after reviewed changes."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    paths = {ROOT / name for name in ("runner.py", "metrics_logger.py", "experiment.py",
                                      "evaluate.py", "payload_eval.py")}
    for directory in ("source", "backend", "configs"):
        paths.update(p for p in (ROOT / directory).rglob("*") if p.suffix in {
            ".py", ".c", ".yml", ".yaml", ".xml", ".png"})
    hashes = {p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sorted(paths)}
    (ROOT / "source-manifest.json").write_text(json.dumps(hashes, indent=2) + "\n")
    print("Pinned", len(hashes), "files")


if __name__ == "__main__":
    main()
