"""Temporary caller for the existing core; start the model servers separately.

uv run --all-packages python run.py --prepare --video /path/video.mp4 \
    --srt /path/video.srt --prepared memory/demo/prepared
uv run --all-packages python run.py --embed --prepared memory/demo/prepared
uv run --all-packages python run.py --ask "Your question" \
    --prepared memory/demo/prepared
"""

import argparse
import asyncio
import json
import logging
import sys
from pathlib import Path
from time import monotonic
from uuid import uuid4

import httpx
from pydantic import JsonValue
from video_mammoth_core.contracts import InvestigationLimits, RequestBudget
from video_mammoth_core.indexing.embed import embed_prepared, load_embedding_prompts
from video_mammoth_core.indexing.prepare import prepare_video
from video_mammoth_core.indexing.segments import get_referenced_cues
from video_mammoth_core.investigation.coordinator import investigate
from video_mammoth_core.media.video import probe_video
from video_mammoth_core.storage.embeddings import open_embeddings
from video_mammoth_core.storage.prepared import load_prepared
from video_mammoth_models.config import EndpointProfile, load_profiles
from video_mammoth_models.contracts import (
    EmbeddingRequest,
    EmbeddingResult,
    GenerationRequest,
    GenerationResult,
    Image,
    Text,
)
from video_mammoth_models.factory import ModelClients, create_model_clients

ROOT = Path(__file__).resolve().parent
LOG = logging.getLogger("run")


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stdout,
    )
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare", action="store_true", help="Sample and save evidence.")
    mode.add_argument("--embed", action="store_true", help="Embed saved evidence.")
    mode.add_argument("--ask", metavar="QUESTION", help="Run the full investigation.")
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--video", type=Path, help="Input video, needed for --prepare.")
    parser.add_argument("--srt", type=Path, help="Optional input subtitle file.")
    sampling = parser.add_mutually_exclusive_group()
    sampling.add_argument("--fps", type=float, help="Sample rate; default: 1 FPS.")
    sampling.add_argument(
        "--timestamps", type=float, nargs="+", help="Explicit ascending times in seconds."
    )
    parser.add_argument(
        "--collection", type=Path, help="Default: PREPARED/embeddings/default."
    )
    parser.add_argument("--models", type=Path, default=ROOT / "config/models.toml")
    parser.add_argument(
        "--prompts", type=Path, default=ROOT / "config/embedding_prompts.toml"
    )
    parser.add_argument("--batch-size", type=int, default=16, help="Embedding request size.")
    parser.add_argument("--chunk-rows", type=int, default=4096)
    parser.add_argument("--run-dir", type=Path, help="Default: a new sibling runs folder.")
    parser.add_argument("--max-steps", type=int, default=30)
    parser.add_argument("--max-model-calls", type=int, default=128)
    parser.add_argument("--max-seconds", type=float, default=3600.0)
    parser.add_argument(
        "--max-output-tokens", type=int, help="Default: the running VLM's output ceiling."
    )
    parser.add_argument("--max-frames", type=int, default=4, help="Images per evidence page.")
    args = parser.parse_args()
    if args.prepare and args.video is None:
        parser.error("--prepare requires --video.")
    args.prepared = args.prepared.expanduser().resolve()
    args.collection = (args.collection or args.prepared / "embeddings/default").expanduser().resolve()

    started = monotonic()
    if args.prepare:
        run_preparation(args)
    elif args.embed:
        asyncio.run(run_embedding(args))
    else:
        asyncio.run(run_investigation(args))
    LOG.info("Command finished in %.1f seconds.", monotonic() - started)


def run_preparation(args: argparse.Namespace) -> None:
    LOG.info("Inspecting video: %s", args.video)
    video = probe_video(args.video)
    LOG.info("Video metadata:\n%s", video.model_dump_json(indent=2))
    LOG.info("Subtitles: %s", args.srt or "none supplied")
    if args.timestamps is not None:
        times = tuple(args.timestamps)
        LOG.info("Sampling %d timestamps; saving frames in %s", len(times), args.prepared)
        evidence = prepare_video(video, times, args.prepared, subtitle_path=args.srt)
    else:
        fps = args.fps if args.fps is not None else 1.0
        LOG.info("Sampling at %g FPS; saving frames in %s", fps, args.prepared)
        evidence = prepare_video(
            video, None, args.prepared, fps=fps, subtitle_path=args.srt
        )
    LOG.info(
        "Prepared %d frames, %d cues, %d fixed clips. Preparation ID: %s",
        len(evidence.frames), len(evidence.cues), len(evidence.clips), evidence.preparation_id,
    )
    for frame in (evidence.frames[0], evidence.frames[-1]):
        LOG.info(
            "Frame %d: requested %.3fs, actual %.3fs → %s",
            frame.frame_id, frame.requested_seconds, frame.presentation_seconds, frame.image_path,
        )
    LOG.info("Saved manifest: %s", args.prepared / "manifest.json")


async def run_embedding(args: argparse.Namespace) -> None:
    LOG.info("Loading preparation: %s", args.prepared)
    evidence = load_prepared(args.prepared)
    prompts = load_embedding_prompts(args.prompts)
    cues = get_referenced_cues(evidence)
    total = len(evidence.frames) * len(prompts.visual) + len(cues)
    channel_names = [item.name for item in prompts.visual]
    if cues:
        channel_names.append("subtitles")
    LOG.info("Channels: %s", ", ".join(channel_names))
    LOG.info("Embedding %d vectors into %s", total, args.collection)
    profiles = load_profiles(args.models)
    health = server_health(profiles.embeddings)
    if not 1 <= args.batch_size <= health["settings"]["max_request_items"]:
        raise ValueError("--batch-size must fit the embedding server's max_request_items.")
    async with create_model_clients(profiles) as clients:
        trace = TraceClients(clients)
        collection = await embed_prepared(
            evidence, trace, prompts=prompts, output_directory=args.collection,
            request_batch_size=args.batch_size, chunk_rows=args.chunk_rows,
        )
    LOG.info("Published collection %s (%d dimensions).", collection.collection_id, collection.dimensions)
    LOG.info("Reloading and verifying saved vector channels...")
    with open_embeddings(args.collection, evidence=evidence, verify=True) as store:
        counts = {channel: store.row_count(channel) for channel in store.channels}
        for channel in store.channels:
            LOG.info(
                "Verified %s: vectors %s (indexed=%s)",
                channel,
                tuple(store.vectors(channel).shape),
                store.has_vector_index(channel),
            )
    LOG.info("Validated %d saved vectors across %d channels: %s", sum(counts.values()), len(counts), counts)
    LOG.info("Saved metadata: %s", args.collection / "metadata.json")


async def run_investigation(args: argparse.Namespace) -> None:
    LOG.info("Loading prepared evidence and saved embedding collection...")
    evidence = load_prepared(args.prepared)
    with open_embeddings(args.collection, evidence=evidence) as store:
        LOG.info("Loaded %d frames, %d cues, %d clips; collection %s", len(evidence.frames), len(evidence.cues), len(evidence.clips), store.metadata.collection_id)
        profiles = load_profiles(args.models)
        server_health(profiles.embeddings)
        vlm_info = inspect_vlm_server(profiles.vlm)
        count_tokens = vlm_info["token_counter"]
        try:
            max_output = vlm_info["max_output_tokens"]
            output_tokens = args.max_output_tokens if args.max_output_tokens is not None else max_output
            if output_tokens > max_output or args.max_frames > vlm_info["max_images"]:
                raise ValueError("Output tokens and page images must fit the VLM server limits.")
            budget = RequestBudget(
                max_frames=args.max_frames,
                max_pixels_per_frame=max(frame.width * frame.height for frame in evidence.frames),
                max_subtitle_chars=6000,
                context_window_tokens=vlm_info["context_tokens"],
                max_output_tokens=output_tokens,
                safety_tokens=256,
            )
            limits = InvestigationLimits(
                max_model_calls=args.max_model_calls, max_seconds=args.max_seconds,
            )
            directory = (args.run_dir or args.prepared.parent / "runs" / uuid4().hex).expanduser().resolve()
            LOG.info("Question: %s", args.ask)
            LOG.info("Run directory: %s", directory)
            LOG.info("Request budget: %s", budget.model_dump_json())
            LOG.info("Run limits: %d steps; %s", args.max_steps, limits.model_dump_json())
            async with create_model_clients(profiles) as clients:
                trace = TraceClients(clients, directory)
                try:
                    outcome = await investigate(
                        args.ask, evidence=evidence, store=store,
                        clients=ModelClients(vlm=trace, embeddings=trace),
                        run_directory=directory, budget=budget, max_steps=args.max_steps,
                        outline_directory=args.prepared / "overview",
                        outline_cache_identity=vlm_info["outline_cache_identity"],
                        count_tokens=count_tokens,
                        general_instruction="Retrieve video frames or subtitle cues relevant to the search query.",
                        limits=limits,
                    )
                finally:
                    trace.show_events()
        finally:
            if hasattr(count_tokens, "close"):
                count_tokens.close()
    LOG.info("Investigation status: %s", outcome["status"])
    print(json.dumps(outcome, ensure_ascii=False, indent=2), flush=True)
    LOG.info("Saved result: %s", directory / "result.json")
    LOG.info("Notebook/action/review journals: %s", directory)


def _get_json(url: str) -> dict[str, JsonValue]:
    response = httpx.get(url, timeout=10.0)
    response.raise_for_status()
    return response.json()


def server_health(profile: EndpointProfile) -> dict[str, JsonValue]:
    url = profile.base_url.removesuffix("/v1") + "/health"
    LOG.info("Checking local model server: %s", url)
    health = _get_json(url)
    if health["model"] != profile.model:
        raise ValueError(f"Model mismatch: client={profile.model}, server={health['model']}")
    LOG.info("Server %s: %s; settings=%s", health["model"], health["status"], health["settings"])
    return health


def inspect_vlm_server(profile: EndpointProfile) -> dict[str, object]:
    """Detect and inspect either the local Hugging Face VLM server or llama-server."""
    base = profile.base_url.removesuffix("/v1")
    url = base + "/health"
    LOG.info("Checking local VLM server: %s", url)
    health = _get_json(url)

    if "settings" in health:
        # Local Hugging Face VLM server (video-mammoth-vlm-server).
        from video_mammoth_vlm_server.config import VLMSettings
        from video_mammoth_vlm_server.counting import LocalTokenCounter

        if health["model"] != profile.model:
            raise ValueError(f"Model mismatch: client={profile.model}, server={health['model']}")
        LOG.info("HF VLM server %s: %s; settings=%s", health["model"], health["status"], health["settings"])
        settings = VLMSettings.model_validate(health["settings"])
        LOG.info("Loading the token-counting processor; model weights stay on the server...")
        return {
            "backend": "hf",
            "context_tokens": settings.context_tokens,
            "max_output_tokens": settings.max_output_tokens,
            "max_images": settings.max_images,
            "token_counter": LocalTokenCounter(settings),
            "outline_cache_identity": {"endpoint": profile.base_url, "settings": health["settings"]},
        }

    # OpenAI-compatible llama.cpp server (llama-server).
    if health.get("status") != "ok":
        raise RuntimeError(f"VLM server not ready: {health}")
    props = _get_json(base + "/props")
    models_data = _get_json(base + "/v1/models").get("data", [])
    served = models_data[0]["id"] if models_data else profile.model
    if served != profile.model:
        raise ValueError(
            f"Model mismatch: config/models.toml has {profile.model!r}, "
            f"but llama-server serves {served!r}. Pass --alias {profile.model} or update config/models.toml."
        )
    modalities = props.get("modalities") or {}
    if modalities.get("vision") is False:
        raise RuntimeError("llama-server has vision disabled. Start it with --mmproj <mmproj.gguf>.")
    gen = props.get("default_generation_settings") or {}
    n_ctx = int(gen.get("n_ctx") or 8192)
    LOG.info(
        "llama.cpp server %s: ready; n_ctx=%d, vision=%s",
        served,
        n_ctx,
        modalities.get("vision", "unknown"),
    )
    return {
        "backend": "llama.cpp",
        "context_tokens": n_ctx,
        "max_output_tokens": profile.max_output_tokens,
        "max_images": 32,
        "token_counter": LlamaServerTokenCounter(base),
        "outline_cache_identity": {
            "endpoint": profile.base_url,
            "backend": "llama.cpp",
            "model": served,
            "n_ctx": n_ctx,
        },
    }


class LlamaServerTokenCounter:
    """Count request tokens via llama-server's /tokenize endpoint plus conservative image budgets."""

    def __init__(self, base_url: str, *, tokens_per_image: int = 1024) -> None:
        self._client = httpx.Client(base_url=base_url.rstrip("/"), timeout=15.0)
        self.tokens_per_image = tokens_per_image
        self._text_cache: dict[str, int] = {}

    def close(self) -> None:
        self._client.close()

    def _count_text(self, text: str) -> int:
        cached = self._text_cache.get(text)
        if cached is not None:
            return cached
        response = self._client.post(
            "/tokenize",
            json={"content": text, "add_special": False},
        )
        response.raise_for_status()
        count = len(response.json().get("tokens", ()))
        if len(self._text_cache) > 512:
            self._text_cache.clear()
        self._text_cache[text] = count
        return count

    def __call__(self, request: GenerationRequest) -> int:
        total = 32  # Chat-template framing and generation prompt overhead.
        for message in request.messages:
            total += 8
            for part in message.parts:
                if isinstance(part, Text):
                    total += self._count_text(part.text)
                else:
                    total += self.tokens_per_image
        return total


class TraceClients:
    """Log calls and committed events while delegating to the existing clients."""

    def __init__(self, clients: ModelClients, directory: Path | None = None) -> None:
        self.clients = clients
        self.directory = directory
        self.offsets = {"events.jsonl": 0, "reviews.jsonl": 0}
        self.vlm_calls = 0
        self.embedding_calls = 0

    async def generate(self, request: GenerationRequest) -> GenerationResult:
        self.show_events()
        self.vlm_calls += 1
        stage = (request.json_schema or {}).get("title", "Video outline")
        images = sum(isinstance(part, Image) for message in request.messages for part in message.parts)
        LOG.info("VLM call %d: %s; %d images; output limit=%s", self.vlm_calls, stage, images, request.max_output_tokens)
        started = monotonic()
        result = await self.clients.vlm.generate(request)
        LOG.info("VLM %s: %s in %.1fs; input=%s, output=%s tokens", stage, result.status, monotonic() - started, result.usage.input_tokens, result.usage.output_tokens)
        LOG.info("Model output:\n%s", result.text or result.refusal)
        return result

    async def embed(self, request: EmbeddingRequest) -> EmbeddingResult:
        self.show_events()
        self.embedding_calls += 1
        LOG.info("Embedding call %d: %s; %d items; instruction=%s", self.embedding_calls, request.purpose, len(request.items), request.instruction)
        if request.purpose == "query":
            LOG.info("Search wording: %s", " ".join(part.text for item in request.items for part in item.parts if isinstance(part, Text)))
        started = monotonic()
        result = await self.clients.embeddings.embed(request)
        LOG.info("Received %d vectors × %d dimensions in %.1fs", len(result.embeddings), result.dimensions, monotonic() - started)
        return result

    def show_events(self) -> None:
        """Read only new committed lines; do not change the core's journals."""
        if self.directory is None:
            return
        for name, offset in self.offsets.items():
            path = self.directory / name
            if not path.exists():
                continue
            with path.open("rb") as source:
                source.seek(offset)
                while line := source.readline():
                    if not line.endswith(b"\n"):
                        break
                    event = json.loads(line)
                    self.offsets[name] = source.tell()
                    if name == "events.jsonl":
                        result = event["result"]
                        search = result.get("search")
                        if search is not None:
                            result = {
                                "status": result["status"],
                                "channels": search["channels"],
                                "candidates": [
                                    {"clip_id": item["clip_id"], "score": item["score"], "matches": item["matches"][:2]}
                                    for item in search["candidates"]
                                ],
                            }
                        LOG.info("Step %s | %s | %s", event["step_count"], event["action"]["tool"], json.dumps(result, ensure_ascii=False))
                    else:
                        LOG.info("Answer review | %s", json.dumps(event, ensure_ascii=False))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        LOG.info("Stopped by user. Any committed progress remains on disk.")
        raise SystemExit(130) from None
