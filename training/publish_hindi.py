"""Publish models/whisper-small-hi on Hugging Face as a public model, with its card.

hf auth login                       # a token with write access; type it only there
python training/publish_hindi.py    # shows the account and files, then asks
"""

from __future__ import annotations

from pathlib import Path

from huggingface_hub import HfApi

FOLDER = Path(__file__).resolve().parent.parent / "models" / "whisper-small-hi"
FILES = (
    "config.json",
    "model.bin",
    "preprocessor_config.json",
    "tokenizer.json",
    "vocabulary.json",
)


def main() -> int:
    if missing := [name for name in FILES if not (FOLDER / name).exists()]:
        raise SystemExit(f"{FOLDER} lacks {', '.join(missing)}. Run training/merge_hindi.py first.")
    api = HfApi()
    repo = f"{api.whoami()['name']}/{FOLDER.name}"
    card = (Path(__file__).parent / "MODEL_CARD.md").read_text(encoding="utf-8")
    print(f"Public model: https://huggingface.co/{repo}\nFiles: README.md, {', '.join(FILES)}")
    if input("Publish? Type yes: ").strip().lower() != "yes":
        return 1
    api.create_repo(repo, private=False, exist_ok=True)
    api.upload_file(
        path_or_fileobj=card.replace("REPO_ID", repo).encode(),
        path_in_repo="README.md",
        repo_id=repo,
    )
    api.upload_folder(folder_path=FOLDER, repo_id=repo, allow_patterns=list(FILES))
    print("Published.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
