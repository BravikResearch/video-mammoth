from collections import defaultdict
from collections.abc import Mapping
from typing import Literal

import numpy as np
from video_mammoth_models.contracts import (
    EmbeddingClient,
    EmbeddingItem,
    EmbeddingRequest,
    EmbeddingResult,
    Text,
)

from ..contracts import (
    ClipCandidate,
    EmbeddingPrompts,
    PreparedClip,
    PreparedEvidence,
    SearchRequest,
    SearchResult,
    SourceMatch,
    SubtitleCue,
    VideoFrame,
)
from ..storage.embeddings import EmbeddingCollection, EmbeddingStore

type ChannelScores = dict[str, dict[int, float]]

_OVERSAMPLE_FACTOR = 64
_MIN_SHORTLIST = 256
_EXPAND_FACTOR = 4
_EXACT_BATCH_ROWS = 16_384
_EXACT_FULL_DICT_LIMIT = 16_384


async def search_index(
    request: SearchRequest,
    *,
    evidence: PreparedEvidence,
    store: EmbeddingStore,
    client: EmbeddingClient,
    general_instruction: str,
) -> SearchResult:
    metadata = store.metadata

    if metadata.preparation_id != evidence.preparation_id:
        raise ValueError("Evidence and embeddings belong to different preparations.")

    if metadata.normalization != "l2":
        raise ValueError("Search currently requires L2-normalized embeddings.")

    channels = _select_channels(request.channels, metadata.prompts, store)
    instruction = _resolve_instruction(
        request,
        metadata.prompts,
        general_instruction,
        available_channels=store.channels,
    )

    response = await _embed_query(client, request.query, instruction, metadata)
    query_vector = np.asarray(response.embeddings[0].vector, dtype=np.float32)

    scores = _score_channels(
        store,
        evidence,
        query_vector,
        channels,
        request.top_k,
    )
    candidates = _rank_clips(evidence, scores, request.top_k)

    return SearchResult(
        preparation_id=evidence.preparation_id,
        collection_id=metadata.collection_id,
        request=request,
        instruction=instruction,
        channels=channels,
        model_identity=response.model_identity,
        candidates=candidates,
    )


def _select_channels(
    requested: tuple[str, ...] | None,
    prompts: EmbeddingPrompts,
    store: EmbeddingStore,
) -> tuple[str, ...]:
    configured = tuple(prompt.name for prompt in prompts.visual) + ("subtitles",)
    available = tuple(name for name in configured if store.row_count(name) > 0)
    if not available:
        raise ValueError("The embedding collection has no searchable channels.")

    if requested is None:
        return available

    unknown = set(requested) - set(configured)
    if unknown:
        raise ValueError(f"Unknown search channels: {sorted(unknown)}")

    unavailable = [name for name in requested if name not in available]
    if unavailable:
        raise ValueError(
            f"Search channels have no indexed items: {unavailable}. "
            f"Available channels: {list(available)}"
        )

    return tuple(name for name in available if name in requested)


def _resolve_instruction(
    request: SearchRequest,
    prompts: EmbeddingPrompts,
    general_instruction: str,
    *,
    available_channels: tuple[str, ...] = (),
) -> str:
    if request.instruction is not None:
        return request.instruction

    if request.style == "general":
        if not isinstance(general_instruction, str) or not general_instruction.strip():
            raise ValueError("general_instruction must be nonblank text.")

        return general_instruction

    if request.style == "subtitles":
        if available_channels and "subtitles" not in available_channels:
            raise ValueError(
                "Search style 'subtitles' is unavailable because no subtitles are indexed."
            )
        return prompts.subtitle_query_instruction

    for prompt in prompts.visual:
        if prompt.name == request.style:
            return prompt.query_instruction

    raise ValueError(f"Unknown search style: {request.style!r}")


async def _embed_query(
    client: EmbeddingClient,
    query: str,
    instruction: str,
    metadata: EmbeddingCollection,
) -> EmbeddingResult:
    request = EmbeddingRequest(
        items=(EmbeddingItem(id="query", parts=(Text(text=query),)),),
        purpose="query",
        instruction=instruction,
    )
    result = await client.embed(request)
    result.validate_for(request)

    if result.dimensions != metadata.dimensions:
        raise ValueError("Query and saved vectors have different dimensions.")

    if result.normalization != metadata.normalization:
        raise ValueError("Query and saved vectors use different normalization.")

    saved = metadata.model_identity
    returned = result.model_identity

    if returned.requested != saved.requested:
        raise ValueError("Query and saved vectors use different model IDs.")

    for name in ("returned", "revision"):
        old = getattr(saved, name)
        new = getattr(returned, name)
        if old is not None and new is not None and old != new:
            raise ValueError(f"Query model {name} differs from the saved collection.")

    return result


def _score_channels(
    store: EmbeddingStore,
    evidence: PreparedEvidence,
    query_vector: np.ndarray,
    channels: tuple[str, ...],
    top_k: int,
) -> ChannelScores:
    frame_clips, cue_clips, frame_clip_count, cue_clip_count = _build_clip_lookups(
        evidence
    )
    scores: ChannelScores = {}

    for channel in channels:
        if store.row_count(channel) == 0:
            scores[channel] = {}
            continue

        if channel == "subtitles":
            source_to_clips = cue_clips
            target_clips = min(top_k, cue_clip_count)
        else:
            source_to_clips = frame_clips
            target_clips = min(top_k, frame_clip_count)

        channel_scores: dict[int, float] | None = None
        if store.has_vector_index(channel):
            channel_scores = _score_indexed_channel(
                store,
                channel,
                query_vector,
                source_to_clips,
                top_k,
                target_clips,
            )

        if channel_scores is None:
            channel_scores = _score_exact_channel(
                store,
                channel,
                query_vector,
                source_to_clips,
                top_k,
                target_clips,
            )

        scores[channel] = channel_scores

    return scores


def _score_indexed_channel(
    store: EmbeddingStore,
    channel: str,
    query_vector: np.ndarray,
    source_to_clips: Mapping[int, tuple[int, ...]],
    top_k: int,
    target_clips: int,
) -> dict[int, float] | None:
    """Two-stage search: FAISS shortlist with clip-flood expansion, then exact float32 rerank."""
    total_rows = store.row_count(channel)
    source_ids = store.source_ids(channel)
    limit = _initial_shortlist(total_rows, top_k)

    while True:
        row_indices = store.search_channel_index(channel, query_vector, limit)
        if row_indices is None:
            return None

        if (
            limit >= total_rows
            or _count_distinct_clips(source_ids, row_indices, source_to_clips)
            >= target_clips
        ):
            break

        limit = min(total_rows, limit * _EXPAND_FACTOR)

    if row_indices.size == 0:
        return {}

    exact_scores = store.get_vectors(channel, row_indices) @ query_vector
    return _scores_dict(source_ids[row_indices], exact_scores)


def _score_exact_channel(
    store: EmbeddingStore,
    channel: str,
    query_vector: np.ndarray,
    source_to_clips: Mapping[int, tuple[int, ...]],
    top_k: int,
    target_clips: int,
) -> dict[int, float]:
    """Exact inner-product scan over the memory-mapped float32 matrix."""
    vectors = store.vectors(channel)
    source_ids = store.source_ids(channel)
    total_rows = vectors.shape[0]

    all_scores = np.empty(total_rows, dtype=np.float32)
    for start in range(0, total_rows, _EXACT_BATCH_ROWS):
        stop = min(start + _EXACT_BATCH_ROWS, total_rows)
        batch = vectors[start:stop]
        if not np.isfinite(batch).all():
            raise ValueError(
                f"Vectors for channel {channel!r} contain non-finite values."
            )
        all_scores[start:stop] = batch @ query_vector

    if total_rows <= _EXACT_FULL_DICT_LIMIT:
        return _scores_dict(source_ids, all_scores)

    limit = _initial_shortlist(total_rows, top_k)
    while True:
        if limit >= total_rows:
            return _scores_dict(source_ids, all_scores)

        top_rows = np.argpartition(all_scores, -limit)[-limit:]
        if _count_distinct_clips(source_ids, top_rows, source_to_clips) >= target_clips:
            return _scores_dict(source_ids[top_rows], all_scores[top_rows])

        limit = min(total_rows, limit * _EXPAND_FACTOR)


def _scores_dict(source_ids: np.ndarray, scores: np.ndarray) -> dict[int, float]:
    return dict(zip(source_ids.tolist(), scores.tolist(), strict=True))


def _build_clip_lookups(
    evidence: PreparedEvidence,
) -> tuple[dict[int, tuple[int, ...]], dict[int, tuple[int, ...]], int, int]:
    frame_map: defaultdict[int, list[int]] = defaultdict(list)
    cue_map: defaultdict[int, list[int]] = defaultdict(list)
    frame_clips = 0
    cue_clips = 0

    for clip in evidence.clips:
        if clip.frame_ids:
            frame_clips += 1
            for frame_id in clip.frame_ids:
                frame_map[frame_id].append(clip.clip_id)

        if clip.cue_ids:
            cue_clips += 1
            for cue_id in clip.cue_ids:
                cue_map[cue_id].append(clip.clip_id)

    return (
        {source_id: tuple(ids) for source_id, ids in frame_map.items()},
        {source_id: tuple(ids) for source_id, ids in cue_map.items()},
        frame_clips,
        cue_clips,
    )


def _initial_shortlist(total_rows: int, top_k: int) -> int:
    return min(total_rows, max(top_k * _OVERSAMPLE_FACTOR, _MIN_SHORTLIST))


def _count_distinct_clips(
    source_ids: np.ndarray,
    row_indices: np.ndarray,
    source_to_clips: Mapping[int, tuple[int, ...]],
) -> int:
    clips: set[int] = set()
    for source_id in source_ids[row_indices].tolist():
        clips.update(source_to_clips.get(source_id, ()))
    return len(clips)


def _rank_clips(
    evidence: PreparedEvidence,
    scores: ChannelScores,
    top_k: int,
) -> tuple[ClipCandidate, ...]:
    ranked: list[tuple[float, PreparedClip]] = []

    for clip in evidence.clips:
        score = _clip_score(clip, scores)
        if score is not None:
            ranked.append((score, clip))

    ranked.sort(key=lambda item: (-item[0], item[1].clip_id))

    frames = {frame.frame_id: frame for frame in evidence.frames}
    cues = {cue.cue_id: cue for cue in evidence.cues}

    return tuple(
        ClipCandidate(
            **clip.model_dump(),
            score=score,
            matches=_clip_matches(clip, scores, frames, cues),
        )
        for score, clip in ranked[:top_k]
    )


def _clip_score(
    clip: PreparedClip,
    scores: ChannelScores,
) -> float | None:
    best = None

    for channel, values in scores.items():
        source_ids = clip.cue_ids if channel == "subtitles" else clip.frame_ids

        for source_id in source_ids:
            score = values.get(source_id)
            if score is not None and (best is None or score > best):
                best = score

    return best


def _clip_matches(
    clip: PreparedClip,
    scores: ChannelScores,
    frames: Mapping[int, VideoFrame],
    cues: Mapping[int, SubtitleCue],
) -> tuple[SourceMatch, ...]:
    matches: list[SourceMatch] = []

    for channel, values in scores.items():
        source_ids = clip.cue_ids if channel == "subtitles" else clip.frame_ids

        for source_id in source_ids:
            score = values.get(source_id)
            if score is None:
                continue

            kind: Literal["frame", "cue"]
            if channel == "subtitles":
                cue = cues[source_id]
                kind = "cue"
                start = cue.start_seconds
                end = cue.end_seconds
            else:
                frame = frames[source_id]
                kind = "frame"
                start = frame.presentation_seconds
                end = start + frame.duration_seconds

            matches.append(
                SourceMatch(
                    channel=channel,
                    source_kind=kind,
                    source_id=source_id,
                    start_seconds=start,
                    end_seconds=end,
                    score=score,
                )
            )

    matches.sort(key=lambda match: (-match.score, match.channel, match.source_id))
    return tuple(matches)
