"""Hugging Face upload/download helpers for the private corpus repo.

The token comes from the HF_TOKEN environment variable (a Kaggle secret)
and is never printed or logged.
"""
from __future__ import annotations

import os
from pathlib import Path

REPO_TYPE = "dataset"
_MISSING = ("EntryNotFoundError", "RepositoryNotFoundError")


def token() -> str:
    tok = os.environ.get("HF_TOKEN", "")
    if not tok:
        raise RuntimeError(
            "HF_TOKEN is not set (add it as a Kaggle secret with write access "
            "to the corpus dataset repo)")
    return tok


def is_missing(err: Exception) -> bool:
    """True for 'no such repo or file' only; a bad token is not 'missing'."""
    return isinstance(err, FileNotFoundError) or type(err).__name__ in _MISSING


def preflight(repo_id: str) -> None:
    """Fail in seconds instead of after hours of streaming: the token must
    work and the private dataset repo must already exist."""
    from huggingface_hub import HfApi
    try:
        HfApi(token=token()).dataset_info(repo_id)
    except Exception as e:
        if is_missing(e):
            raise RuntimeError(
                f"dataset repo '{repo_id}' does not exist: create it first on "
                "huggingface.co (New dataset, Private)") from e
        raise RuntimeError(
            f"cannot read dataset repo '{repo_id}' with HF_TOKEN ({type(e).__name__}); "
            "check the Kaggle secret and that the token can write to it") from e


def upload_file(local: str | Path, repo_id: str, path_in_repo: str) -> None:
    from huggingface_hub import upload_file
    upload_file(path_or_fileobj=str(local), path_in_repo=path_in_repo,
                repo_id=repo_id, repo_type=REPO_TYPE, token=token())


def download_file(repo_id: str, filename: str, local_dir: str | Path) -> Path:
    from huggingface_hub import hf_hub_download
    p = hf_hub_download(repo_id=repo_id, filename=filename, repo_type=REPO_TYPE,
                        token=token(), local_dir=str(local_dir))
    return Path(p)


def pull_file(repo_id: str, filename: str, local_dir: str | Path) -> bool:
    """download_file, but False instead of an error when the file is not on
    the hub yet (the first session of a build)."""
    try:
        download_file(repo_id, filename, local_dir)
        return True
    except Exception as e:
        if is_missing(e):
            return False
        raise


def download_prefixes(repo_id: str, prefixes: list[str], local_dir: str | Path) -> None:
    """Download everything under the given path prefixes (e.g. 'cccc/')."""
    from huggingface_hub import snapshot_download
    snapshot_download(repo_id=repo_id, repo_type=REPO_TYPE, token=token(),
                      local_dir=str(local_dir),
                      allow_patterns=[f"{p}*" for p in prefixes])
