from __future__ import annotations

import json
import os
from collections.abc import Generator, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal, NamedTuple, Self
from uuid import UUID, uuid4

import numpy as np
import torch
from numpy.lib.format import open_memmap
from pydantic import Field
from video_mammoth_models.contracts import ModelIdentity

from ..contracts import (
    Contract,
    EmbeddingBatch,
    EmbeddingPrompts,
    PreparedEvidence,
)
from ..indexing.segments import get_referenced_cues
from .vector_index import (
    IndexBuildConfig,
    VectorIndexManifest,
    VectorIndexStore,
    build_vector_indexes,
    close_memmap,
    fsync_file,
    sha256_file,
    write_text_file,
)

_VERIFY_BATCH_ROWS = 4_096


class ModelSpec(Contract):
    model_identity: ModelIdentity
    dimensions: int = Field(gt=0)
    normalization: Literal["l2", "none"]


class ChannelInfo(Contract):
    channel: str = Field(min_length=1)
    vectors_path: str = Field(min_length=1)
    ids_path: str = Field(min_length=1)
    rows: int = Field(gt=0)
    vectors_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    ids_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class EmbeddingCollection(ModelSpec):
    schema_version: Literal[3] = 3
    collection_id: UUID
    configuration_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    preparation_id: UUID
    prompts: EmbeddingPrompts
    dtype: Literal["float32"] = "float32"
    channels: tuple[ChannelInfo, ...] = Field(min_length=1)

    @property
    def chunks(self) -> tuple[ChannelInfo, ...]:
        """Compatibility alias for callers expecting chunk descriptors."""
        return self.channels


class StoredChunk(NamedTuple):
    channel: str
    ids: torch.Tensor
    vectors: torch.Tensor


@dataclass(slots=True)
class _ChannelWriter:
    vectors_path: Path
    relative_vectors: str
    relative_ids: str
    memmap: np.memmap


@dataclass(slots=True)
class _ChannelArrays:
    info: ChannelInfo
    ids: np.ndarray
    vectors: np.ndarray


@contextmanager
def embedding_writer(
    directory: str | Path,
    *,
    evidence: PreparedEvidence,
    prompts: EmbeddingPrompts,
    chunk_rows: int = 4096,
    build_indexes: bool = True,
    index_config: IndexBuildConfig | None = None,
) -> Generator[EmbeddingWriter]:
    _integer(chunk_rows, minimum=1)

    destination = Path(directory).expanduser().resolve()
    if destination.exists():
        raise FileExistsError(f"Output already exists: {destination}")

    expected = _source_ids(evidence, prompts)
    destination.parent.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(
        dir=destination.parent,
        prefix=f".{destination.name}-",
    ) as temporary:
        writer = EmbeddingWriter(
            Path(temporary),
            destination,
            evidence.preparation_id,
            prompts,
            expected,
            build_indexes=build_indexes,
            index_config=index_config,
        )
        try:
            yield writer
        finally:
            writer.close()


def open_embeddings(
    directory: str | Path,
    *,
    evidence: PreparedEvidence,
    cache_bytes: int = 256 * 1024 * 1024,
    verify: bool = False,
    verify_indexes: bool = True,
) -> EmbeddingStore:
    return EmbeddingStore(
        directory,
        evidence=evidence,
        cache_bytes=cache_bytes,
        verify=verify,
        verify_indexes=verify_indexes,
    )


def rebuild_vector_indexes(
    directory: str | Path,
    *,
    evidence: PreparedEvidence,
    config: IndexBuildConfig | None = None,
    verify: bool = True,
) -> VectorIndexManifest:
    """Rebuild the FAISS sidecar indexes from the canonical .npy vectors on disk."""
    with open_embeddings(
        directory,
        evidence=evidence,
        verify=verify,
        verify_indexes=False,
    ) as store:
        return build_vector_indexes(
            store.directory,
            store.metadata,
            config=config,
        )


class EmbeddingWriter:
    def __init__(
        self,
        staging: Path,
        destination: Path,
        preparation_id: UUID,
        prompts: EmbeddingPrompts,
        expected: dict[str, tuple[int, ...]],
        *,
        build_indexes: bool = True,
        index_config: IndexBuildConfig | None = None,
    ) -> None:
        self.staging = staging
        self.destination = destination
        self.preparation_id = preparation_id
        self.prompts = prompts
        self.expected = expected
        self.build_indexes = build_indexes
        self.index_config = index_config
        self.closed = False

        self._spec: ModelSpec | None = None
        self._counts = dict.fromkeys(expected, 0)
        self._writers: dict[str, _ChannelWriter] = {}
        self._folders = _folders(prompts)
        self._instructions = {
            **{prompt.name: prompt.instruction for prompt in prompts.visual},
            "subtitles": prompts.subtitle_instruction,
        }

    def append(self, batch: EmbeddingBatch) -> None:
        if self.closed:
            raise RuntimeError("The writer is closed.")

        if batch.preparation_id != self.preparation_id:
            raise ValueError("Batch belongs to a different preparation.")

        channel = batch.channel
        if channel not in self.expected:
            raise ValueError(f"Unknown channel: {channel}")

        if batch.instruction != self._instructions[channel]:
            raise ValueError("Batch instruction does not match its channel.")

        start = self._counts[channel]
        end = start + len(batch.source_ids)

        if batch.source_ids != self.expected[channel][start:end]:
            raise ValueError("Batch IDs are missing, repeated, or out of order.")

        spec = ModelSpec(
            model_identity=batch.result.model_identity,
            dimensions=batch.result.dimensions,
            normalization=batch.result.normalization,
        )

        if self._spec is not None and spec != self._spec:
            raise ValueError("Model metadata changed during embedding.")
        self._spec = spec

        vectors = np.asarray(
            [item.vector for item in batch.result.embeddings],
            dtype=np.float32,
        )
        _check_vectors(vectors, len(batch.source_ids), spec)

        target = self._writers.get(channel)
        if target is None:
            target = self._open_channel_writer(channel, spec.dimensions)
            self._writers[channel] = target

        target.memmap[start:end] = vectors
        self._counts[channel] = end

    def finish(self) -> EmbeddingCollection:
        if self.closed:
            raise RuntimeError("The writer is closed.")

        if self._spec is None or any(
            self._counts[name] != len(ids) for name, ids in self.expected.items()
        ):
            raise ValueError("The collection does not cover all expected evidence.")

        channels = tuple(
            self._finalize_channel(channel, expected_ids)
            for channel, expected_ids in self.expected.items()
            if expected_ids
        )

        collection = EmbeddingCollection(
            **self._spec.model_dump(),
            collection_id=uuid4(),
            configuration_id=_configuration_id(self.prompts, self._spec),
            preparation_id=self.preparation_id,
            prompts=self.prompts,
            channels=channels,
        )
        write_text_file(
            self.staging / "metadata.json", collection.model_dump_json(indent=2)
        )

        if self.build_indexes and self._spec.normalization == "l2":
            build_vector_indexes(
                self.staging,
                collection,
                config=self.index_config,
            )

        if self.destination.exists():
            raise FileExistsError(f"Output already exists: {self.destination}")

        self.staging.rename(self.destination)
        self.closed = True
        return collection

    def close(self) -> None:
        for handle in self._writers.values():
            close_memmap(handle.memmap)
        self._writers.clear()
        self.closed = True

    def _open_channel_writer(self, channel: str, dimensions: int) -> _ChannelWriter:
        folder = self._folders[channel]
        relative_vectors = f"{folder}/vectors.npy"
        relative_ids = f"{folder}/ids.npy"

        vectors_path = self.staging / relative_vectors
        vectors_path.parent.mkdir(parents=True, exist_ok=True)

        total_rows = len(self.expected[channel])
        memmap = open_memmap(
            vectors_path,
            mode="w+",
            dtype=np.float32,
            shape=(total_rows, dimensions),
        )
        return _ChannelWriter(
            vectors_path=vectors_path,
            relative_vectors=relative_vectors,
            relative_ids=relative_ids,
            memmap=memmap,
        )

    def _finalize_channel(
        self,
        channel: str,
        expected_ids: tuple[int, ...],
    ) -> ChannelInfo:
        handle = self._writers.pop(channel)
        close_memmap(handle.memmap)
        fsync_file(handle.vectors_path)

        ids_path = self.staging / handle.relative_ids
        ids = np.asarray(expected_ids, dtype=np.int64)
        with ids_path.open("xb") as output:
            np.save(output, ids, allow_pickle=False)
            output.flush()
            os.fsync(output.fileno())

        return ChannelInfo(
            channel=channel,
            vectors_path=handle.relative_vectors,
            ids_path=handle.relative_ids,
            rows=len(expected_ids),
            vectors_sha256=sha256_file(handle.vectors_path),
            ids_sha256=sha256_file(ids_path),
        )


class EmbeddingStore:
    def __init__(
        self,
        directory: str | Path,
        *,
        evidence: PreparedEvidence,
        cache_bytes: int = 256 * 1024 * 1024,
        verify: bool = False,
        verify_indexes: bool = True,
    ) -> None:
        _integer(cache_bytes, minimum=0)

        self.directory = Path(directory).expanduser().resolve(strict=True)
        self.metadata = EmbeddingCollection.model_validate_json(
            (self.directory / "metadata.json").read_text(encoding="utf-8")
        )

        metadata = self.metadata
        if metadata.preparation_id != evidence.preparation_id:
            raise ValueError("Collection belongs to a different preparation.")

        if metadata.configuration_id != _configuration_id(metadata.prompts, metadata):
            raise ValueError("Configuration identity does not match metadata.")

        self._expected = _source_ids(evidence, metadata.prompts)
        folders = _folders(metadata.prompts)
        seen: set[str] = set()
        self._channels: dict[str, _ChannelArrays] = {}

        try:
            for info in metadata.channels:
                if info.channel not in self._expected or info.channel in seen:
                    raise ValueError(f"Unknown or duplicate channel: {info.channel}")

                expected_ids = self._expected[info.channel]
                if info.rows != len(expected_ids):
                    raise ValueError(
                        f"Channel {info.channel!r} row count does not match prepared evidence."
                    )

                folder = folders[info.channel]
                if (
                    info.vectors_path != f"{folder}/vectors.npy"
                    or info.ids_path != f"{folder}/ids.npy"
                ):
                    raise ValueError(
                        f"Unexpected file path for channel {info.channel!r}."
                    )

                self._channels[info.channel] = self._open_channel(info, expected_ids)
                seen.add(info.channel)

            expected_nonempty = {name for name, ids in self._expected.items() if ids}
            if seen != expected_nonempty:
                raise ValueError(
                    "Collection metadata has incomplete or excess coverage."
                )
        except Exception:
            for entry in self._channels.values():
                close_memmap(entry.vectors)
            self._channels.clear()
            raise

        self._index_store = VectorIndexStore(
            self.directory,
            self.metadata,
            verify_checksums=verify_indexes,
        )

        if verify:
            self.verify_checksums()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    @property
    def channels(self) -> tuple[str, ...]:
        """Non-empty channel names stored in this collection."""
        return tuple(self._channels)

    def row_count(self, channel: str) -> int:
        self._require_known_channel(channel)
        entry = self._channels.get(channel)
        return 0 if entry is None else entry.info.rows

    def source_ids(self, channel: str) -> np.ndarray:
        """Return read-only int64 source IDs aligned to row positions 0..N-1."""
        self._require_known_channel(channel)
        entry = self._channels.get(channel)
        if entry is None:
            return np.empty(0, dtype=np.int64)
        return entry.ids

    def vectors(self, channel: str) -> np.ndarray:
        """Return the read-only memory-mapped float32 matrix of shape (N, D)."""
        self._require_known_channel(channel)
        entry = self._channels.get(channel)
        if entry is None:
            return np.empty((0, self.metadata.dimensions), dtype=np.float32)
        return entry.vectors

    def get_vectors(
        self,
        channel: str,
        row_indices: np.ndarray | Sequence[int],
    ) -> np.ndarray:
        """Fetch exact float32 vectors for the requested row indices via mmap."""
        matrix = self.vectors(channel)
        indices = np.asarray(row_indices, dtype=np.int64)
        if indices.ndim != 1:
            raise ValueError("row_indices must be a 1-D sequence.")
        if indices.size == 0:
            return np.empty((0, self.metadata.dimensions), dtype=np.float32)

        selected = np.ascontiguousarray(matrix[indices], dtype=np.float32)
        if not np.isfinite(selected).all():
            raise ValueError(
                f"Vectors for channel {channel!r} contain non-finite values."
            )
        return selected

    def has_vector_index(self, channel: str) -> bool:
        self._require_known_channel(channel)
        return self._index_store.has_index(channel)

    def search_channel_index(
        self,
        channel: str,
        query_vector: np.ndarray,
        k: int,
    ) -> np.ndarray | None:
        """Query the channel's FAISS sidecar, or return None for exact scan."""
        self._require_known_channel(channel)
        return self._index_store.search(channel, query_vector, k)

    def verify_checksums(self, channels: Sequence[str] | None = None) -> None:
        """Verify SHA-256 digests and vector invariants for the selected channels."""
        for channel in self._select_channels(channels):
            entry = self._channels.get(channel)
            if entry is None:
                continue

            info = entry.info
            ids_path = self._resolve_inside(info.ids_path)
            vectors_path = self._resolve_inside(info.vectors_path)

            if sha256_file(ids_path) != info.ids_sha256:
                raise ValueError(f"IDs checksum mismatch: {info.ids_path}")
            if sha256_file(vectors_path) != info.vectors_sha256:
                raise ValueError(f"Vectors checksum mismatch: {info.vectors_path}")

            for start in range(0, info.rows, _VERIFY_BATCH_ROWS):
                stop = min(start + _VERIFY_BATCH_ROWS, info.rows)
                _check_vectors(entry.vectors[start:stop], stop - start, self.metadata)

    def iter_chunks(
        self,
        channels: Sequence[str] | None = None,
        *,
        chunk_rows: int = 4096,
    ) -> Iterator[StoredChunk]:
        """Stream channel data as CPU PyTorch chunks for compatibility with callers."""
        _integer(chunk_rows, minimum=1)

        for channel in self._select_channels(channels):
            entry = self._channels.get(channel)
            if entry is None:
                continue

            for start in range(0, entry.info.rows, chunk_rows):
                stop = min(start + chunk_rows, entry.info.rows)
                ids_np = np.array(entry.ids[start:stop], dtype=np.int64, copy=True)
                vecs_np = np.array(
                    entry.vectors[start:stop], dtype=np.float32, copy=True
                )
                _check_vectors(vecs_np, stop - start, self.metadata)

                yield StoredChunk(
                    channel,
                    torch.from_numpy(ids_np),
                    torch.from_numpy(vecs_np),
                )

    def clear_cache(self) -> None:
        """Release cached FAISS indexes from RAM."""
        self._index_store.clear_cache()

    def close(self) -> None:
        """Release cached indexes and close underlying memory maps."""
        self.clear_cache()
        for entry in self._channels.values():
            close_memmap(entry.vectors)
        self._channels.clear()

    def _open_channel(
        self,
        info: ChannelInfo,
        expected_ids: tuple[int, ...],
    ) -> _ChannelArrays:
        ids_path = self._resolve_inside(info.ids_path)
        vectors_path = self._resolve_inside(info.vectors_path)

        ids = np.load(ids_path, allow_pickle=False)
        expected = np.asarray(expected_ids, dtype=np.int64)
        if (
            not isinstance(ids, np.ndarray)
            or ids.dtype != np.int64
            or ids.shape != (info.rows,)
            or not np.array_equal(ids, expected)
        ):
            raise ValueError(
                f"Channel {info.channel!r} IDs do not match prepared evidence."
            )
        ids.setflags(write=False)

        vectors = np.load(vectors_path, mmap_mode="r", allow_pickle=False)
        if (
            not isinstance(vectors, np.ndarray)
            or vectors.dtype != np.float32
            or vectors.shape != (info.rows, self.metadata.dimensions)
            or not vectors.flags.c_contiguous
        ):
            close_memmap(vectors)
            raise ValueError(
                f"Expected a contiguous float32 matrix of shape "
                f"({info.rows}, {self.metadata.dimensions}) for channel {info.channel!r}."
            )

        return _ChannelArrays(info=info, ids=ids, vectors=vectors)

    def _resolve_inside(self, relative: str) -> Path:
        path = (self.directory / relative).resolve(strict=True)
        if not path.is_relative_to(self.directory):
            raise ValueError(f"Path escapes the collection directory: {relative}")
        return path

    def _require_known_channel(self, channel: str) -> None:
        if channel not in self._expected:
            raise ValueError(f"Unknown channel: {channel}")

    def _select_channels(self, channels: Sequence[str] | None) -> tuple[str, ...]:
        if isinstance(channels, str):
            raise TypeError("Provide a list of channel names.")

        if channels is None:
            return tuple(self._expected)

        selected = set(channels)
        if not selected or selected - self._expected.keys():
            raise ValueError("Select one or more configured channels.")

        return tuple(name for name in self._expected if name in selected)


def _source_ids(
    evidence: PreparedEvidence,
    prompts: EmbeddingPrompts,
) -> dict[str, tuple[int, ...]]:
    frames = tuple(frame.frame_id for frame in evidence.frames)

    if len(set(frames)) != len(frames):
        raise ValueError("Source frame IDs must be unique.")

    cues = tuple(cue.cue_id for cue in get_referenced_cues(evidence))

    return {
        **{prompt.name: frames for prompt in prompts.visual},
        "subtitles": cues,
    }


def _folders(
    prompts: EmbeddingPrompts,
) -> dict[str, str]:
    # Arbitrary channel names never become filesystem paths.
    return {
        **{prompt.name: f"visual/{i:03d}" for i, prompt in enumerate(prompts.visual)},
        "subtitles": "subtitles",
    }


def _configuration_id(
    prompts: EmbeddingPrompts,
    spec: ModelSpec,
) -> str:
    value = {
        "prompts": prompts.model_dump(mode="json"),
        "model_identity": spec.model_identity.model_dump(mode="json"),
        "dimensions": spec.dimensions,
        "normalization": spec.normalization,
        "dtype": "float32",
    }

    canonical = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return sha256(canonical.encode("utf-8")).hexdigest()


def _check_vectors(
    value: np.ndarray,
    rows: int,
    spec: ModelSpec,
) -> None:
    if (
        not isinstance(value, np.ndarray)
        or value.dtype != np.float32
        or value.shape != (rows, spec.dimensions)
        or not value.flags.c_contiguous
    ):
        raise ValueError("Expected a contiguous CPU float32 vector matrix.")

    if not np.isfinite(value).all():
        raise ValueError("Vectors contain non-finite values.")

    if spec.normalization == "l2":
        norms = np.linalg.norm(value, axis=1)
        if not np.allclose(norms, 1.0, rtol=1e-4, atol=1e-6):
            raise ValueError("Vectors are not L2 normalized.")


def _integer(value: int, *, minimum: int) -> None:
    if type(value) is not int or value < minimum:
        raise ValueError(f"Expected an integer >= {minimum}.")
