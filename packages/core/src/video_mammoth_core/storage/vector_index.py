from __future__ import annotations

import logging
import math
import os
import shutil
from hashlib import file_digest
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Literal, Self
from uuid import UUID

import faiss
import numpy as np
from pydantic import Field, ValidationError, model_validator

from ..contracts import Contract

if TYPE_CHECKING:
    from .embeddings import ChannelInfo, EmbeddingCollection

LOG = logging.getLogger(__name__)

INDEX_DIRECTORY = "indexes"
MANIFEST_FILENAME = "manifest.json"

type IndexTier = Literal["hnsw_flat", "hnsw_sq8", "ivf_rabitq"]

_TRAIN_BATCH_CAP = 65_536
_ADD_BATCH_ROWS = 16_384


class IndexBuildConfig(Contract):
    """Thresholds and FAISS parameters controlling per-channel index selection."""

    exact_max_rows: int = Field(default=4_096, ge=0)
    hnsw_flat_max_rows: int = Field(default=50_000, ge=0)
    hnsw_sq8_max_rows: int = Field(default=250_000, ge=0)
    hnsw_m: int = Field(default=32, ge=4, le=128)
    ef_construction: int = Field(default=200, ge=16)
    rabitq_bits: int = Field(default=4, ge=1, le=8)

    @model_validator(mode="after")
    def validate_thresholds(self) -> Self:
        if not (
            self.exact_max_rows <= self.hnsw_flat_max_rows <= self.hnsw_sq8_max_rows
        ):
            raise ValueError(
                "Thresholds must satisfy exact_max_rows <= hnsw_flat_max_rows <= hnsw_sq8_max_rows."
            )
        return self


class ChannelIndexInfo(Contract):
    """Metadata and checksum for one channel's FAISS sidecar file."""

    channel: str = Field(min_length=1)
    tier: IndexTier
    factory: str = Field(min_length=1)
    path: str = Field(min_length=1)
    rows: int = Field(gt=0)
    dimensions: int = Field(gt=0)
    nlist: int | None = Field(default=None, gt=0)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class VectorIndexManifest(Contract):
    """Manifest binding a collection's FAISS sidecar files to its exact identity."""

    schema_version: Literal[1] = 1
    collection_id: UUID
    faiss_version: str = Field(min_length=1)
    metric: Literal["inner_product"] = "inner_product"
    entries: tuple[ChannelIndexInfo, ...] = ()


def build_vector_indexes(
    collection_directory: str | Path,
    collection: EmbeddingCollection,
    *,
    config: IndexBuildConfig | None = None,
) -> VectorIndexManifest:
    """Build or atomically replace the FAISS sidecar directory for a collection."""
    if collection.normalization != "l2":
        raise ValueError("FAISS inner-product indexes require L2-normalized vectors.")

    settings = config or IndexBuildConfig()
    root = Path(collection_directory).expanduser().resolve(strict=True)
    target = root / INDEX_DIRECTORY

    with TemporaryDirectory(dir=root, prefix=f".{INDEX_DIRECTORY}-") as temporary:
        staging = Path(temporary)
        entries: list[ChannelIndexInfo] = []

        for info in collection.channels:
            entry = _build_channel_index(
                root,
                staging,
                info,
                dimensions=collection.dimensions,
                config=settings,
            )
            if entry is not None:
                entries.append(entry)

        manifest = VectorIndexManifest(
            collection_id=collection.collection_id,
            faiss_version=faiss.__version__,
            entries=tuple(entries),
        )
        write_text_file(staging / MANIFEST_FILENAME, manifest.model_dump_json(indent=2))
        _replace_directory(staging, target)

    return manifest


class VectorIndexStore:
    """Lazy, checksum-verified FAISS reader with transparent fallback to exact scan."""

    def __init__(
        self,
        collection_directory: Path,
        collection: EmbeddingCollection,
        *,
        verify_checksums: bool = True,
    ) -> None:
        self._index_root = collection_directory / INDEX_DIRECTORY
        self._collection = collection
        self._verify_checksums = verify_checksums
        self._entries: dict[str, ChannelIndexInfo] = {}
        self._loaded: dict[str, faiss.Index] = {}
        self._disabled: set[str] = set()
        self.manifest: VectorIndexManifest | None = None

        self._load_manifest()

    def has_index(self, channel: str) -> bool:
        """Return True when a usable FAISS sidecar entry exists for this channel."""
        return channel in self._entries and channel not in self._disabled

    def search(
        self,
        channel: str,
        query_vector: np.ndarray,
        k: int,
    ) -> np.ndarray | None:
        """Return up to k candidate row indices, or None to fall back to exact scan."""
        if not self.has_index(channel):
            return None

        entry = self._entries[channel]
        index = self._get_index(entry)
        if index is None:
            return None

        limit = min(max(1, k), entry.rows)
        query = np.ascontiguousarray(query_vector, dtype=np.float32).reshape(1, -1)
        params = _search_params(entry, limit)

        _, raw_indices = index.search(query, limit, params=params)
        valid = raw_indices[0]
        return np.unique(valid[valid >= 0].astype(np.int64, copy=False))

    def clear_cache(self) -> None:
        """Release lazily loaded FAISS indexes from memory."""
        self._loaded.clear()

    def _load_manifest(self) -> None:
        manifest_path = self._index_root / MANIFEST_FILENAME
        if not manifest_path.is_file():
            return

        try:
            manifest = VectorIndexManifest.model_validate_json(
                manifest_path.read_text(encoding="utf-8")
            )
        except (OSError, ValueError, ValidationError) as exc:
            LOG.warning("Ignoring unreadable FAISS manifest %s: %s", manifest_path, exc)
            return

        if manifest.collection_id != self._collection.collection_id:
            LOG.warning(
                "Ignoring FAISS manifest with mismatched collection_id (%s != %s).",
                manifest.collection_id,
                self._collection.collection_id,
            )
            return

        expected_rows = {info.channel: info.rows for info in self._collection.channels}
        entries: dict[str, ChannelIndexInfo] = {}
        for entry in manifest.entries:
            if (
                expected_rows.get(entry.channel) != entry.rows
                or entry.dimensions != self._collection.dimensions
            ):
                LOG.warning(
                    "Ignoring mismatched FAISS entry for channel %r.",
                    entry.channel,
                )
                continue
            entries[entry.channel] = entry

        self.manifest = manifest
        self._entries = entries

    def _get_index(self, entry: ChannelIndexInfo) -> faiss.Index | None:
        cached = self._loaded.get(entry.channel)
        if cached is not None:
            return cached

        try:
            index_root = self._index_root.resolve(strict=True)
            path = (index_root / entry.path).resolve(strict=True)
            if not path.is_relative_to(index_root):
                raise ValueError("Index path escapes the indexes directory.")

            if self._verify_checksums and sha256_file(path) != entry.sha256:
                raise ValueError(f"Index checksum mismatch: {entry.path}")

            index = faiss.read_index(str(path))
            if index.ntotal != entry.rows or index.d != entry.dimensions:
                raise ValueError(
                    f"Index shape mismatch for {entry.channel}: "
                    f"got ({index.ntotal}, {index.d}), expected ({entry.rows}, {entry.dimensions})."
                )
        except (OSError, RuntimeError, ValueError) as exc:
            LOG.warning(
                "Falling back to exact scan for channel %r after FAISS load error: %s",
                entry.channel,
                exc,
            )
            self._disabled.add(entry.channel)
            return None

        self._loaded[entry.channel] = index
        return index


def _build_channel_index(
    collection_root: Path,
    staging_root: Path,
    info: ChannelInfo,
    *,
    dimensions: int,
    config: IndexBuildConfig,
) -> ChannelIndexInfo | None:
    plan = _choose_plan(info.rows, dimensions, config)
    if plan is None:
        return None

    tier, factory, nlist = plan
    vectors_path = (collection_root / info.vectors_path).resolve(strict=True)
    vectors = np.load(vectors_path, mmap_mode="r", allow_pickle=False)
    try:
        index = faiss.index_factory(dimensions, factory, faiss.METRIC_INNER_PRODUCT)
        if hasattr(index, "hnsw"):
            index.hnsw.efConstruction = config.ef_construction

        if not index.is_trained:
            sample = _sample_training_vectors(vectors, info.rows, nlist)
            index.train(sample)

        for start in range(0, info.rows, _ADD_BATCH_ROWS):
            stop = min(start + _ADD_BATCH_ROWS, info.rows)
            batch = np.ascontiguousarray(vectors[start:stop], dtype=np.float32)
            index.add(batch)
    finally:
        close_memmap(vectors)

    relative = f"{Path(info.vectors_path).parent.as_posix()}.faiss"
    output_path = staging_root / relative
    output_path.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(output_path))
    fsync_file(output_path)

    return ChannelIndexInfo(
        channel=info.channel,
        tier=tier,
        factory=factory,
        path=relative,
        rows=info.rows,
        dimensions=dimensions,
        nlist=nlist,
        sha256=sha256_file(output_path),
    )


def _choose_plan(
    rows: int,
    dimensions: int,
    config: IndexBuildConfig,
) -> tuple[IndexTier, str, int | None] | None:
    if rows <= config.exact_max_rows:
        return None

    if rows <= config.hnsw_flat_max_rows:
        return ("hnsw_flat", f"HNSW{config.hnsw_m},Flat", None)

    if rows <= config.hnsw_sq8_max_rows:
        return ("hnsw_sq8", f"HNSW{config.hnsw_m},SQ8", None)

    nlist = _choose_nlist(rows)
    return (
        "ivf_rabitq",
        f"RR{dimensions},IVF{nlist},RaBitQ{config.rabitq_bits}",
        nlist,
    )


def _choose_nlist(rows: int) -> int:
    # Target ~4*sqrt(N) centroids while guaranteeing enough training vectors per list.
    heuristic = round(4.0 * math.sqrt(rows))
    max_supported = max(1, rows // 39)
    return max(1, min(4_096, heuristic, max_supported))


def _sample_training_vectors(
    vectors: np.ndarray,
    rows: int,
    nlist: int | None,
) -> np.ndarray:
    target = _TRAIN_BATCH_CAP if nlist is None else max(_TRAIN_BATCH_CAP, nlist * 64)
    if rows <= target:
        return np.ascontiguousarray(vectors, dtype=np.float32)

    rng = np.random.default_rng(0)
    chosen = np.sort(rng.choice(rows, size=target, replace=False))
    return np.ascontiguousarray(vectors[chosen], dtype=np.float32)


def _search_params(
    entry: ChannelIndexInfo,
    limit: int,
) -> faiss.SearchParameters:
    if entry.tier in ("hnsw_flat", "hnsw_sq8"):
        ef_search = max(128, min(entry.rows, limit * 2))
        return faiss.SearchParametersHNSW(efSearch=ef_search)

    nlist = entry.nlist or 1
    scaled = math.ceil(nlist * (limit / entry.rows) * 4)
    nprobe = min(nlist, max(32, nlist // 8, scaled))
    ivf_params = faiss.IVFRaBitQSearchParameters(nprobe=nprobe, qb=8)
    return faiss.SearchParametersPreTransform(index_params=ivf_params)


def sha256_file(path: Path) -> str:
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def fsync_file(path: Path) -> None:
    with path.open("rb") as handle:
        os.fsync(handle.fileno())


def write_text_file(path: Path, text: str) -> None:
    with path.open("x", encoding="utf-8") as output:
        output.write(text)
        output.flush()
        os.fsync(output.fileno())


def close_memmap(array: object) -> None:
    if isinstance(array, np.memmap):
        if array.mode != "r":
            array.flush()
        mmap = getattr(array, "_mmap", None)
        if mmap is not None:
            mmap.close()


def _replace_directory(staging: Path, target: Path) -> None:
    if not target.exists():
        staging.rename(target)
        return

    backup = target.parent / f".{target.name}-old-{os.getpid()}"
    if backup.exists():
        shutil.rmtree(backup)

    target.rename(backup)
    try:
        staging.rename(target)
    except Exception:
        if not target.exists() and backup.exists():
            backup.rename(target)
        raise
    else:
        shutil.rmtree(backup, ignore_errors=True)
