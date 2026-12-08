"""One small storage layer for local directories and Google Cloud Storage.

Paths are either local directories or ``gs://bucket/prefix``. GCS access uses Application
Default Credentials, which also honours ``GOOGLE_APPLICATION_CREDENTIALS`` (a service-account
key file). Every write is atomic per object: GCS object writes are atomic, and local writes go
through a temporary file and ``os.replace``.
"""

from __future__ import annotations

import io
import json
import os
import tempfile
from typing import Iterable

import pandas as pd


def is_gcs(path: str) -> bool:
    return path.startswith("gs://")


def split_gcs(path: str) -> tuple[str, str]:
    """Split ``gs://bucket/a/b`` into ``("bucket", "a/b")``."""
    if not is_gcs(path):
        raise ValueError(f"not a gs:// path: {path!r}")
    rest = path[len("gs://"):]
    bucket, _, prefix = rest.partition("/")
    if not bucket:
        raise ValueError(f"missing bucket in {path!r}")
    return bucket, prefix.strip("/")


def join(root: str, rel: str) -> str:
    rel = rel.strip("/")
    if not rel:
        return root.rstrip("/")
    return root.rstrip("/") + "/" + rel


class Store:
    """Read and write files under one root (a local directory or a gs:// prefix)."""

    def __init__(self, root: str):
        self.root = root.rstrip("/")
        self._bucket = None
        if is_gcs(self.root):
            self.bucket_name, self.prefix = split_gcs(self.root)
        else:
            self.bucket_name, self.prefix = None, None
            os.makedirs(self.root, exist_ok=True)

    # -- low level -------------------------------------------------------------------------
    def _gcs_bucket(self):
        if self._bucket is None:
            from google.cloud import storage  # imported lazily: not needed for local runs

            self._bucket = storage.Client().bucket(self.bucket_name)
        return self._bucket

    def _key(self, rel: str) -> str:
        rel = rel.strip("/")
        return f"{self.prefix}/{rel}" if self.prefix else rel

    def _local(self, rel: str) -> str:
        return os.path.join(self.root, rel.strip("/"))

    def url(self, rel: str = "") -> str:
        return join(self.root, rel)

    def write_bytes(self, rel: str, data: bytes) -> None:
        if self.bucket_name:
            self._gcs_bucket().blob(self._key(rel)).upload_from_string(data)
            return
        path = self._local(rel)
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=os.path.dirname(path) or ".", prefix=".tmp-")
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(data)
            os.replace(tmp, path)
        except BaseException:
            if os.path.exists(tmp):
                os.remove(tmp)
            raise

    def read_bytes(self, rel: str) -> bytes:
        if self.bucket_name:
            return self._gcs_bucket().blob(self._key(rel)).download_as_bytes()
        with open(self._local(rel), "rb") as f:
            return f.read()

    def exists(self, rel: str) -> bool:
        if self.bucket_name:
            return self._gcs_bucket().blob(self._key(rel)).exists()
        return os.path.exists(self._local(rel))

    def list(self, rel_prefix: str = "") -> list[str]:
        """Relative paths of all files under ``rel_prefix`` (recursive), sorted."""
        if self.bucket_name:
            base = self._key(rel_prefix)
            base = base + "/" if base and not base.endswith("/") else base
            cut = len(self.prefix) + 1 if self.prefix else 0
            names = [b.name[cut:] for b in self._gcs_bucket().list_blobs(prefix=base)]
            return sorted(n for n in names
                          if n and not n.endswith("/") and not n.rsplit("/", 1)[-1].startswith("."))
        start = self._local(rel_prefix)
        if not os.path.exists(start):
            return []
        out = []
        for dirpath, _, files in os.walk(start):
            for name in files:
                if name.startswith("."):  # temp files, and macOS "._*" metadata from tar
                    continue
                full = os.path.join(dirpath, name)
                out.append(os.path.relpath(full, self.root).replace(os.sep, "/"))
        return sorted(out)

    # -- typed helpers ---------------------------------------------------------------------
    def write_json(self, rel: str, obj) -> None:
        self.write_bytes(rel, json.dumps(obj, indent=2, sort_keys=True, default=str).encode())

    def read_json(self, rel: str):
        return json.loads(self.read_bytes(rel))

    def write_parquet(self, rel: str, df: pd.DataFrame) -> None:
        buf = io.BytesIO()
        df.to_parquet(buf, index=False)
        self.write_bytes(rel, buf.getvalue())

    def read_parquet(self, rel: str, columns: Iterable[str] | None = None) -> pd.DataFrame:
        """Read one parquet file, or every ``*.parquet`` file under a directory prefix."""
        cols = list(columns) if columns is not None else None
        if rel.endswith(".parquet") and self.exists(rel):
            return pd.read_parquet(io.BytesIO(self.read_bytes(rel)), columns=cols)
        files = [p for p in self.list(rel) if p.endswith(".parquet")]
        if not files:
            raise FileNotFoundError(f"no parquet files under {self.url(rel)}")
        parts = [pd.read_parquet(io.BytesIO(self.read_bytes(p)), columns=cols) for p in files]
        return pd.concat(parts, ignore_index=True)
