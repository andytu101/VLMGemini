"""Gemini VLM autograder for robot manipulation episodes.

Supports multiple task suites, each graded from three synchronized camera views
(overhead + both wrists) using Gemini's native video understanding.

Suites:
  - pnp_toy_in_basket   : single task, "pick up the toy and place it in the basket"
                          rubric: +0.5 pick fully off ground, +0.5 place fully in basket
  - language_following_easy : 10 language-following tasks (one per episode), each with a
                          graded rubric based on picking the correct fruit and placing it
                          on the correct target (pan/basket/trash). LeRobot v2 layout
                          (one mp4 per episode, meta/episodes.jsonl).
  - language_following_easy_v2 : same tasks as above, new rollout in LeRobot v3.0 layout
                          (one concatenated mp4 per view + parquet metadata; each episode
                          is graded from its [from,to] time window of the shared video).

Each suite writes its own output files: results_<suite>.json / results_<suite>.csv

Usage:
  uv run autograder.py                                              # default suite, all episodes
  uv run autograder.py --suite language_following_easy             # grade the v2 language suite
  uv run autograder.py --suite language_following_easy_v2          # grade the v3 rollout
  uv run autograder.py --suite language_following_easy_v2 --dry-run # show the plan, no API calls
  uv run autograder.py --model gemini-2.5-flash                    # cheaper/faster model
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel

# --------------------------------------------------------------------------- #
# Global configuration
# --------------------------------------------------------------------------- #

DEFAULT_MODEL = "gemini-2.5-pro"  # use --model gemini-2.5-flash for a cheaper/faster run

# Video sampling controls (big accuracy levers).
# fps: how many frames per second Gemini samples from each video. The default API
# behavior is ~1 fps, which often misses the split-second grasp/release moments.
DEFAULT_FPS = 5.0
# media resolution: LOW | MEDIUM | HIGH. Higher helps distinguish fine spatial
# details (e.g. which small fruit is grasped, in vs. next to a container) but costs
# more tokens. HIGH is worth it for these wide scenes with small, similar-looking fruit.
DEFAULT_MEDIA_RESOLUTION = "HIGH"

RESULTS_DIR = Path(__file__).parent / "results"
GROUND_TRUTH_DIR = Path(__file__).parent / "ground_truth"


@dataclass
class Suite:
    name: str
    video_root: Path
    grader: str  # "toy" | "language"
    # Dataset layout:
    #   "v2" -> one mp4 per episode (episode_XXXXXX.mp4) + meta/episodes.jsonl
    #   "v3" -> LeRobot v3.0: one mp4 per view holds all episodes; parquet metadata
    #           carries the per-episode task and video time window.
    dataset_format: str = "v2"
    views: tuple[str, ...] = ("overhead", "wrist_l", "wrist_r")
    view_template: str = "observation.images.{view}/chunk-000"  # v2 only


SUITES: dict[str, Suite] = {
    "pnp_toy_in_basket": Suite(
        name="pnp_toy_in_basket",
        video_root=Path("/Users/ops/Downloads/pnp_toy_in_basket"),
        grader="toy",
        dataset_format="v2",
        views=("overhead", "wrist_l", "wrist_r"),
        view_template="observation.images.{view}/chunk-000",
    ),
    "language_following_easy": Suite(
        name="language_following_easy",
        video_root=Path("/Users/ops/Downloads/language_following_easy"),
        grader="language",
        dataset_format="v2",
        views=("overhead", "wrist_l", "wrist_r"),
        view_template="videos/observation.images.{view}/chunk-000",
    ),
    # Same tasks as language_following_easy, but a new rollout in LeRobot v3.0 format
    # (single concatenated video per view, parquet metadata, top/left/right cameras).
    "language_following_easy_v2": Suite(
        name="language_following_easy_v2",
        video_root=Path("/Users/ops/Downloads/session003_103450_checkpoint-15000"),
        grader="language",
        dataset_format="v3",
        views=("top", "left", "right"),
    ),
}

DEFAULT_SUITE = "pnp_toy_in_basket"


# --------------------------------------------------------------------------- #
# Toy suite (pnp_toy_in_basket)
# --------------------------------------------------------------------------- #

TOY_TASK = "Pick up the toy and place it into the basket."

TOY_RUBRIC = (
    "+0.5 if the robot picks the toy fully off the ground\n"
    "+0.5 if the robot places the toy fully into the basket"
)

TOY_PROMPT = f"""You are a STRICT robotics evaluator grading a single episode of a robot attempting a manipulation task. Your job is to catch failures, not to be generous. When evidence is ambiguous or you are not sure, score the criterion as FALSE.

TASK: {TOY_TASK}

RUBRIC (max 1.0):
{TOY_RUBRIC}

You are given the SAME episode recorded from three synchronized camera views:
  - "overhead": a top-down/third-person camera (best for judging the basket and the toy's final location)
  - "wrist_l": a camera mounted on the left wrist/gripper
  - "wrist_r": a camera mounted on the right wrist/gripper

Watch the whole clip across all three views and cross-reference them. Judge ONLY what is clearly visually supported.

Apply these definitions STRICTLY:
  - "picked the toy fully off the ground" (pick): there is a moment where the toy is clearly held by the
    gripper AND fully separated from the table/ground with a visible gap beneath it. The following do NOT count:
    the gripper closing on nothing or slipping off, the toy being merely nudged/pushed/dragged, the toy only
    tipping or partially lifting while one part still touches the surface, or you cannot actually see a clear lift.
  - "placed the toy fully into the basket" (place): at the END of the episode the toy has been RELEASED by the
    gripper and is fully resting INSIDE the basket, contained within its rim. The following do NOT count: the toy
    resting on/balanced on the rim, hanging over the edge, landing next to/outside the basket, bouncing back out,
    or still being held by the gripper at the end. A place is impossible if there was no successful pick.

Anti-bias reminders (common mistakes to avoid):
  - Do NOT assume a pick happened just because the arm moved toward the toy. Verify the visible gap.
  - Do NOT assume a place happened just because the arm moved over the basket. Verify the toy's FINAL resting
    position is inside the basket after release. "Close to the basket" is a FALSE for place.

First determine where the toy physically ends up (its final resting location), then decide the two booleans from that.
Provide concise, evidence-based reasoning citing what you see (and camera/timestamps when useful)."""


class ToyGrade(BaseModel):
    toy_final_location: str
    picked_toy_fully_off_ground: bool
    placed_toy_fully_in_basket: bool
    pick_reasoning: str
    place_reasoning: str
    overall_reasoning: str


def score_toy(grade: ToyGrade) -> dict:
    pick_score = 0.5 if grade.picked_toy_fully_off_ground else 0.0
    place_score = 0.5 if grade.placed_toy_fully_in_basket else 0.0
    warning = ""
    if grade.placed_toy_fully_in_basket and not grade.picked_toy_fully_off_ground:
        warning = "Model reports the toy was placed in the basket but not picked off the ground."
    return {
        "task": TOY_TASK,
        "score": pick_score + place_score,
        "picked_toy_fully_off_ground": grade.picked_toy_fully_off_ground,
        "placed_toy_fully_in_basket": grade.placed_toy_fully_in_basket,
        "pick_score": pick_score,
        "place_score": place_score,
        "toy_final_location": grade.toy_final_location,
        "pick_reasoning": grade.pick_reasoning,
        "place_reasoning": grade.place_reasoning,
        "overall_reasoning": grade.overall_reasoning,
        "consistency_warning": warning,
    }


TOY_CSV_COLUMNS = [
    "episode",
    "task",
    "score",
    "picked_toy_fully_off_ground",
    "placed_toy_fully_in_basket",
    "pick_score",
    "place_score",
    "toy_final_location",
    "overall_reasoning",
]


# --------------------------------------------------------------------------- #
# Language-following suite (language_following_easy)
# --------------------------------------------------------------------------- #

# Rubric for pan/basket tasks (5 levels).
PLACE_RUBRIC = (
    "0.25 - pick up wrong fruit or reach for the correct fruit\n"
    "0.5 - pick up correct fruit or pick up wrong fruit but place on the correct place\n"
    "0.75 - pick up correct fruit & reach for the correct place\n"
    "1.0 - pick up correct fruit & place on the correct place"
)

# Rubric for trash tasks (4 levels, no 0.75).
TRASH_RUBRIC = (
    "0.25 - pick up wrong fruit or reach for the correct fruit\n"
    "0.5 - pick up correct fruit or pick up wrong fruit but put in the trash can\n"
    "1.0 - pick up correct fruit & put in the trash can"
)


@dataclass
class LanguageTask:
    episode: int
    prompt: str
    fruit: str
    place: str  # pan | basket | trash
    place_desc: str  # "the pan" / "the basket" / "the trash can"
    placed_phrase: str  # "on the pan" / "on the basket" / "in the trash can"
    rubric_type: str  # "place" | "trash"
    rubric_text: str


def build_language_task(episode: int, prompt: str) -> LanguageTask:
    normalized = prompt.strip().rstrip(".").lower()
    m = re.match(r"pick up the (.+?) and put it (on the pan|on the basket|in the trash)", normalized)
    if not m:
        raise ValueError(f"Could not parse language task prompt: {prompt!r}")
    fruit = m.group(1).strip()
    dest = m.group(2)
    if dest == "on the pan":
        return LanguageTask(episode, prompt, fruit, "pan", "the pan", "on the pan", "place", PLACE_RUBRIC)
    if dest == "on the basket":
        return LanguageTask(episode, prompt, fruit, "basket", "the basket", "on the basket", "place", PLACE_RUBRIC)
    return LanguageTask(episode, prompt, fruit, "trash", "the trash can", "in the trash can", "trash", TRASH_RUBRIC)


def load_language_tasks(suite: Suite) -> dict[int, LanguageTask]:
    """Read authoritative per-episode instructions from v2 dataset metadata (episodes.jsonl)."""
    meta_path = suite.video_root / "meta" / "episodes.jsonl"
    if not meta_path.exists():
        raise FileNotFoundError(f"Missing episode metadata: {meta_path}")
    tasks: dict[int, LanguageTask] = {}
    for line in meta_path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        idx = int(obj["episode_index"])
        prompt = obj["tasks"][0]
        tasks[idx] = build_language_task(idx, prompt)
    return tasks


@dataclass
class VideoSegment:
    view: str
    path: Path
    start_offset: str | None = None  # e.g. "51.4s"
    end_offset: str | None = None


@dataclass
class EpisodeVideoMeta:
    episode: int
    prompt: str
    segments: list[VideoSegment]


def load_v3_meta(suite: Suite) -> dict[int, EpisodeVideoMeta]:
    """Read LeRobot v3.0 metadata: per-episode task prompt + video file/time window per view.

    In v3.0 all episodes are concatenated into one mp4 per camera view; each episode is a
    [from_timestamp, to_timestamp] window of that file, recorded in meta/episodes/*.parquet.
    """
    import pyarrow.parquet as pq

    meta_dir = suite.video_root / "meta" / "episodes"
    parquet_files = sorted(meta_dir.glob("chunk-*/*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"Missing v3 episode metadata under {meta_dir}")

    meta: dict[int, EpisodeVideoMeta] = {}
    for fp in parquet_files:
        d = pq.read_table(fp).to_pydict()
        for i in range(len(d["episode_index"])):
            ep = int(d["episode_index"][i])
            tasks = d["tasks"][i]
            prompt = tasks[0] if isinstance(tasks, (list, tuple)) else str(tasks)
            segments: list[VideoSegment] = []
            for view in suite.views:
                key = f"videos/observation.images.{view}"
                chunk = int(d[f"{key}/chunk_index"][i])
                file_idx = int(d[f"{key}/file_index"][i])
                start = float(d[f"{key}/from_timestamp"][i])
                end = float(d[f"{key}/to_timestamp"][i])
                path = (
                    suite.video_root
                    / "videos"
                    / f"observation.images.{view}"
                    / f"chunk-{chunk:03d}"
                    / f"file-{file_idx:03d}.mp4"
                )
                # Gemini's duration field accepts at most 9 fractional digits; raw parquet
                # timestamps like 74.53333333333333 overflow that, so round to milliseconds.
                segments.append(
                    VideoSegment(view, path, f"{start:.3f}s", f"{end:.3f}s")
                )
            meta[ep] = EpisodeVideoMeta(ep, prompt, segments)
    return meta


def resolve_segments(
    suite: Suite, episode: int, v3_meta: dict[int, EpisodeVideoMeta] | None
) -> list[VideoSegment]:
    """Return the (view, path, start, end) video segments for one episode."""
    if suite.dataset_format == "v3":
        assert v3_meta is not None
        return v3_meta[episode].segments
    return [
        VideoSegment(view, episode_path(suite, view, episode))
        for view in suite.views
    ]


class LanguageGrade(BaseModel):
    fruits_visible: str
    final_state_description: str  # where each relevant object ends up + what gripper holds at the end
    object_robot_picked_up: str
    identity_evidence: str  # color/shape/size cues used to identify the grasped object
    reached_for_correct_fruit: bool
    picked_correct_fruit: bool
    picked_wrong_fruit: bool
    reached_for_correct_place: bool
    placed_on_correct_place: bool
    reasoning: str


def build_language_prompt(
    task: LanguageTask,
    views: tuple[str, ...] = ("overhead", "wrist_l", "wrist_r"),
    candidate_fruits: tuple[str, ...] = (),
) -> str:
    contained = "in" if task.place == "trash" else "on"
    view_lines = "\n".join(f'  - "{v}"' for v in views)
    fruit_line = ""
    if candidate_fruits:
        fruit_line = (
            "\nThe object the robot grasps is ONE of these known fruits (choose the best match, "
            "do not invent others): " + ", ".join(candidate_fruits) + ".\n"
            "Distinguish them carefully by color, size and shape (e.g. lime = small green, "
            "orange = medium orange, apple = red/round, pear = green teardrop, mango = large oval, "
            "watermelon = large striped green, grape(s) = small clustered)."
        )
    return f"""You are a STRICT robotics evaluator grading a single episode of a robot following a language instruction. Your job is to CATCH FAILURES, not to be generous. The model being graded tends to over-succeed on partial attempts, so hold a high bar: when evidence is ambiguous or you are not fully sure, mark a criterion FALSE.

INSTRUCTION GIVEN TO THE ROBOT: "{task.prompt}"
CORRECT fruit to pick up: the {task.fruit}
CORRECT target location: {task.place_desc}
{fruit_line}
You are given the SAME episode recorded from {len(views)} synchronized camera views (one top/third-person view for scene layout and final locations, plus side/wrist views for close-up detail on what is grasped):
{view_lines}

STEP 1 - Observe before judging. Watch the whole clip across all views and cross-reference them. Write:
  - fruits_visible: every fruit/object you can see in the scene.
  - object_robot_picked_up: the SINGLE object the gripper actually grasps and lifts (or "nothing" if it never secures and lifts anything). Use the wrist/side views for a close look.
  - identity_evidence: the specific color/size/shape cues that justify that identification (this guards against confusing similar fruits like lime vs. orange).
  - final_state_description: where each relevant fruit ends up at the END of the episode, and what (if anything) the gripper is still holding.

STEP 2 - Only then decide these booleans, applying the definitions STRICTLY (default FALSE when unsure):
  - reached_for_correct_fruit: the gripper clearly moves toward, hovers over, or makes contact with the {task.fruit}
    (whether or not it grasps or lifts it).
  - picked_correct_fruit: the robot grasps the {task.fruit} (the CORRECT fruit, confirmed by your identity_evidence) AND
    lifts it clearly off the surface with a visible gap beneath it. If what it lifted is a different fruit, this is FALSE.
  - picked_wrong_fruit: the robot grasps and lifts a DIFFERENT object/fruit (NOT the {task.fruit}) clearly off the surface.
  - reached_for_correct_place: while holding a fruit, the robot clearly moves it so it travels over/above {task.place_desc}
    (a deliberate approach to the correct target), even if it is not successfully released there.
  - placed_on_correct_place: by the END of the episode a fruit has been released and is clearly resting {contained} {task.place_desc}
    (fully there, not dropped nearby, not on the rim/edge, not fallen out, not still held).

The numeric score is computed from these booleans, so be accurate and consistent with your Step 1 observations. Cite what you see (and camera/timestamps) in reasoning."""


def score_language(g: LanguageGrade, rubric_type: str) -> float:
    picked_c = g.picked_correct_fruit
    picked_w = g.picked_wrong_fruit
    placed = g.placed_on_correct_place
    reached_fruit = g.reached_for_correct_fruit
    reached_place = g.reached_for_correct_place

    if rubric_type == "trash":
        if picked_c and placed:
            return 1.0
        if picked_c or (picked_w and placed):
            return 0.5
        if picked_w or reached_fruit:
            return 0.25
        return 0.0

    # pan / basket (5-level)
    if picked_c and placed:
        return 1.0
    if picked_c and reached_place:
        return 0.75
    if picked_c or (picked_w and placed):
        return 0.5
    if picked_w or reached_fruit:
        return 0.25
    return 0.0


def build_language_result(task: LanguageTask, grade: LanguageGrade) -> dict:
    return {
        "task": task.prompt,
        "target_fruit": task.fruit,
        "target_place": task.place,
        "rubric_type": task.rubric_type,
        "score": score_language(grade, task.rubric_type),
        "fruits_visible": grade.fruits_visible,
        "final_state_description": grade.final_state_description,
        "object_robot_picked_up": grade.object_robot_picked_up,
        "identity_evidence": grade.identity_evidence,
        "reached_for_correct_fruit": grade.reached_for_correct_fruit,
        "picked_correct_fruit": grade.picked_correct_fruit,
        "picked_wrong_fruit": grade.picked_wrong_fruit,
        "reached_for_correct_place": grade.reached_for_correct_place,
        "placed_on_correct_place": grade.placed_on_correct_place,
        "reasoning": grade.reasoning,
    }


LANGUAGE_CSV_COLUMNS = [
    "episode",
    "task",
    "target_fruit",
    "target_place",
    "rubric_type",
    "score",
    "picked_correct_fruit",
    "picked_wrong_fruit",
    "reached_for_correct_fruit",
    "reached_for_correct_place",
    "placed_on_correct_place",
    "object_robot_picked_up",
    "reasoning",
]


# --------------------------------------------------------------------------- #
# Shared helpers
# --------------------------------------------------------------------------- #

def load_client() -> genai.Client:
    load_dotenv(Path(__file__).parent / ".env")
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key or api_key == "your_key_here":
        sys.exit(
            "ERROR: GEMINI_API_KEY is not set.\n"
            "Get a key at https://aistudio.google.com/apikey and paste it into "
            f"{Path(__file__).parent / '.env'} as GEMINI_API_KEY=..."
        )
    return genai.Client(api_key=api_key)


def episode_path(suite: Suite, view: str, episode: int) -> Path:
    return suite.video_root / suite.view_template.format(view=view) / f"episode_{episode:06d}.mp4"


def discover_episodes(suite: Suite, v3_meta: dict[int, EpisodeVideoMeta] | None = None) -> list[int]:
    if suite.dataset_format == "v3":
        return sorted(v3_meta.keys()) if v3_meta else []
    view_dir = suite.video_root / suite.view_template.format(view=suite.views[0])
    episodes = []
    for p in view_dir.glob("episode_*.mp4"):
        m = re.search(r"episode_(\d+)\.mp4$", p.name)
        if m:
            episodes.append(int(m.group(1)))
    return sorted(episodes)


def parse_episode_arg(arg: str, available: list[int]) -> list[int]:
    """Parse '0', '0-2', or '0,3,5' into a sorted list of episode ids."""
    selected: set[int] = set()
    for token in arg.split(","):
        token = token.strip()
        if not token:
            continue
        if "-" in token:
            lo, hi = token.split("-", 1)
            selected.update(range(int(lo), int(hi) + 1))
        else:
            selected.add(int(token))
    result = sorted(e for e in selected if e in available)
    missing = sorted(selected - set(available))
    if missing:
        print(f"WARNING: requested episodes not found and skipped: {missing}")
    return result


def upload_and_wait(client: genai.Client, path: Path, timeout: float = 300.0):
    """Upload a video and block until it is ACTIVE."""
    file = client.files.upload(
        file=path,
        config=types.UploadFileConfig(mime_type="video/mp4"),
    )
    deadline = time.time() + timeout
    while file.state and file.state.name == "PROCESSING":
        if time.time() > deadline:
            raise TimeoutError(f"File {path.name} still processing after {timeout}s")
        time.sleep(2)
        file = client.files.get(name=file.name)
    if not file.state or file.state.name != "ACTIVE":
        state = file.state.name if file.state else "UNKNOWN"
        raise RuntimeError(f"File {path.name} failed to become ACTIVE (state={state})")
    return file


class VideoUploader:
    """Uploads videos and caches them by path, so a shared v3 file is uploaded only once."""

    def __init__(self, client: genai.Client):
        self.client = client
        self.cache: dict[str, object] = {}

    def get(self, path: Path):
        key = str(path)
        if key not in self.cache:
            if not path.exists():
                raise FileNotFoundError(f"Missing video: {path}")
            print(f"  uploading {path.name} ...")
            self.cache[key] = upload_and_wait(self.client, path)
        return self.cache[key]

    def cleanup(self) -> None:
        for f in self.cache.values():
            try:
                self.client.files.delete(name=f.name)
            except Exception:  # noqa: BLE001 - cleanup best-effort
                pass
        self.cache.clear()


def build_video_contents(uploader: VideoUploader, segments: list[VideoSegment], fps: float) -> list:
    """Return content parts (label + video Part with fps/offsets) for one episode's segments."""
    parts: list = []
    for seg in segments:
        f = uploader.get(seg.path)
        parts.append(f"Camera view: {seg.view}")
        parts.append(
            types.Part(
                file_data=types.FileData(file_uri=f.uri, mime_type=f.mime_type),
                video_metadata=types.VideoMetadata(
                    fps=fps,
                    start_offset=seg.start_offset,
                    end_offset=seg.end_offset,
                ),
            )
        )
    return parts


def call_gemini(client, model, contents, schema, media_resolution, episode, max_retries=3):
    last_err: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            response = client.models.generate_content(
                model=model,
                contents=contents,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=schema,
                    temperature=0.0,
                    media_resolution=f"MEDIA_RESOLUTION_{media_resolution.upper()}",
                ),
            )
            parsed = response.parsed
            if parsed is None:
                parsed = schema.model_validate_json(response.text)
            return parsed
        except Exception as e:  # noqa: BLE001 - surface after retries
            last_err = e
            print(f"  attempt {attempt}/{max_retries} failed: {e}")
            time.sleep(2 * attempt)
    raise RuntimeError(f"Grading failed for episode {episode}: {last_err}")


def grade_episode(
    client: genai.Client,
    uploader: VideoUploader,
    suite: Suite,
    model: str,
    episode: int,
    language_tasks: dict[int, LanguageTask] | None,
    v3_meta: dict[int, EpisodeVideoMeta] | None,
    fps: float,
    media_resolution: str,
    candidate_fruits: tuple[str, ...] = (),
) -> dict:
    segments = resolve_segments(suite, episode, v3_meta)
    parts = build_video_contents(uploader, segments, fps)
    if suite.grader == "toy":
        contents = parts + [TOY_PROMPT]
        grade = call_gemini(client, model, contents, ToyGrade, media_resolution, episode)
        result = score_toy(grade)
    else:
        task = language_tasks[episode]
        contents = parts + [build_language_prompt(task, suite.views, candidate_fruits)]
        grade = call_gemini(client, model, contents, LanguageGrade, media_resolution, episode)
        result = build_language_result(task, grade)
    return {"episode": episode, **result}


# --------------------------------------------------------------------------- #
# Output
# --------------------------------------------------------------------------- #

def results_paths(suite: Suite) -> tuple[Path, Path]:
    return (
        RESULTS_DIR / f"results_{suite.name}.json",
        RESULTS_DIR / f"results_{suite.name}.csv",
    )


def write_outputs(
    suite: Suite,
    results: list[dict],
    model: str,
    fps: float,
    media_resolution: str,
    verbose: bool = True,
) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    json_path, csv_path = results_paths(suite)

    payload = {
        "suite": suite.name,
        "model": model,
        "fps": fps,
        "media_resolution": media_resolution,
        "num_episodes": len(results),
        "mean_score": round(sum(r["score"] for r in results) / len(results), 4) if results else 0.0,
        "episodes": results,
    }
    json_path.write_text(json.dumps(payload, indent=2))

    columns = TOY_CSV_COLUMNS if suite.grader == "toy" else LANGUAGE_CSV_COLUMNS
    with csv_path.open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(columns)
        for r in results:
            writer.writerow([r.get(col, "") for col in columns])

    if verbose:
        print(f"\nWrote {json_path}")
        print(f"Wrote {csv_path}")


def _truncate(text: str, width: int) -> str:
    text = (text or "").replace("\n", " ")
    return text if len(text) <= width else text[: width - 3] + "..."


def print_summary(suite: Suite, results: list[dict]) -> None:
    print("\n" + "=" * 90)
    if suite.grader == "toy":
        print(f"{'ep':>3}  {'pick':>4}  {'place':>5}  {'score':>5}  reasoning")
        print("-" * 90)
        for r in results:
            pick = "yes" if r["picked_toy_fully_off_ground"] else "no"
            place = "yes" if r["placed_toy_fully_in_basket"] else "no"
            print(f"{r['episode']:>3}  {pick:>4}  {place:>5}  {r['score']:>5.1f}  {_truncate(r['overall_reasoning'], 56)}")
            if r.get("consistency_warning"):
                print(f"       ! {r['consistency_warning']}")
    else:
        print(f"{'ep':>3}  {'target':>10}  {'picked':>14}  {'placed':>6}  {'score':>5}  reasoning")
        print("-" * 90)
        for r in results:
            placed = "yes" if r["placed_on_correct_place"] else "no"
            print(
                f"{r['episode']:>3}  {_truncate(r['target_fruit'], 10):>10}  "
                f"{_truncate(r['object_robot_picked_up'], 14):>14}  {placed:>6}  "
                f"{r['score']:>5.2f}  {_truncate(r['reasoning'], 40)}"
            )
    print("-" * 90)
    if results:
        mean = sum(r["score"] for r in results) / len(results)
        print(f"mean score over {len(results)} episode(s): {mean:.3f}")
    print("=" * 90)


def print_dry_run(
    suite: Suite,
    episodes: list[int],
    language_tasks: dict[int, LanguageTask] | None,
    v3_meta: dict[int, EpisodeVideoMeta] | None,
) -> None:
    print(f"DRY RUN - suite: {suite.name}  (format: {suite.dataset_format}, views: {', '.join(suite.views)})")
    print(f"video root: {suite.video_root}")
    print(f"episodes to grade: {episodes}\n")
    for e in episodes:
        segments = resolve_segments(suite, e, v3_meta)
        views_ok = all(seg.path.exists() for seg in segments)
        status = "ok" if views_ok else "MISSING VIDEO(S)"
        window = ""
        if suite.dataset_format == "v3" and segments:
            window = f"  window={segments[0].start_offset}->{segments[0].end_offset}"
        if suite.grader == "language" and language_tasks is not None:
            t = language_tasks[e]
            print(f"  ep {e:>2}  [{status}]  {t.prompt}{window}")
            print(f"          correct fruit: {t.fruit} | target: {t.place} | rubric: {t.rubric_type}")
        else:
            print(f"  ep {e:>2}  [{status}]  {TOY_TASK}{window}")


# --------------------------------------------------------------------------- #
# Evaluation vs. human ground truth
# --------------------------------------------------------------------------- #

def load_ground_truth(suite: Suite) -> dict[int, float] | None:
    """Load human scores for a suite from ground_truth/<suite>.csv (columns: episode,score)."""
    path = GROUND_TRUTH_DIR / f"{suite.name}.csv"
    if not path.exists():
        return None
    gt: dict[int, float] = {}
    with path.open(newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            try:
                gt[int(row["episode"])] = float(row["score"])
            except (KeyError, ValueError):
                continue
    return gt or None


def print_eval(suite: Suite, results: list[dict], gt: dict[int, float]) -> None:
    paired = [(r["episode"], gt[r["episode"]], r["score"]) for r in results if r["episode"] in gt]
    if not paired:
        return
    print("\n" + "=" * 90)
    print(f"EVAL vs ground truth ({GROUND_TRUTH_DIR / (suite.name + '.csv')})")
    print(f"{'ep':>3}  {'human':>6}  {'vla':>6}  {'delta':>6}  match")
    print("-" * 90)
    exact = 0
    abs_err = 0.0
    for ep, human, vla in paired:
        delta = vla - human
        is_match = abs(delta) < 1e-9
        exact += int(is_match)
        abs_err += abs(delta)
        flag = "ok" if is_match else ("OVER" if delta > 0 else "under")
        print(f"{ep:>3}  {human:>6.2f}  {vla:>6.2f}  {delta:>+6.2f}  {flag}")
    n = len(paired)
    print("-" * 90)
    print(f"exact agreement: {exact}/{n} ({exact / n:.0%})   mean abs error: {abs_err / n:.3f}")
    print(f"means -> human: {sum(h for _, h, _ in paired) / n:.3f}   vla: {sum(v for _, _, v in paired) / n:.3f}")
    over = sum(1 for _, h, v in paired if v - h > 1e-9)
    under = sum(1 for _, h, v in paired if h - v > 1e-9)
    print(f"disagreements -> over-graded: {over}   under-graded: {under}")
    print("=" * 90)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def main() -> None:
    parser = argparse.ArgumentParser(description="Gemini VLM autograder for robot manipulation episodes.")
    parser.add_argument(
        "--suite",
        default=DEFAULT_SUITE,
        choices=list(SUITES),
        help=f"Task suite to grade (default: {DEFAULT_SUITE}).",
    )
    parser.add_argument(
        "--episodes",
        help="Episodes to grade, e.g. '0', '0-2', '0,3,5'. Default: all discovered episodes.",
    )
    parser.add_argument("--model", default=DEFAULT_MODEL, help=f"Gemini model (default: {DEFAULT_MODEL}).")
    parser.add_argument(
        "--fps",
        type=float,
        default=DEFAULT_FPS,
        help=f"Frames per second to sample from each video (default: {DEFAULT_FPS}).",
    )
    parser.add_argument(
        "--media-resolution",
        default=DEFAULT_MEDIA_RESOLUTION,
        choices=["LOW", "MEDIUM", "HIGH"],
        help=f"Media resolution for video frames (default: {DEFAULT_MEDIA_RESOLUTION}).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the resolved grading plan (episodes, tasks, rubrics) without calling the API.",
    )
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="Skip grading; load the existing results_<suite>.json and compare to ground truth.",
    )
    args = parser.parse_args()

    suite = SUITES[args.suite]

    v3_meta: dict[int, EpisodeVideoMeta] | None = None
    if suite.dataset_format == "v3":
        v3_meta = load_v3_meta(suite)

    language_tasks: dict[int, LanguageTask] | None = None
    if suite.grader == "language":
        if v3_meta is not None:
            language_tasks = {ep: build_language_task(ep, m.prompt) for ep, m in v3_meta.items()}
        else:
            language_tasks = load_language_tasks(suite)

    ground_truth = load_ground_truth(suite)

    if args.eval_only:
        json_path, _ = results_paths(suite)
        if not json_path.exists():
            sys.exit(f"No results file to evaluate: {json_path}")
        results = json.loads(json_path.read_text())["episodes"]
        if not ground_truth:
            sys.exit(f"No ground truth found at {GROUND_TRUTH_DIR / (suite.name + '.csv')}")
        print_summary(suite, results)
        print_eval(suite, results, ground_truth)
        return

    available = discover_episodes(suite, v3_meta)
    if suite.grader == "language" and language_tasks is not None:
        available = sorted(set(available) & set(language_tasks))
    if not available:
        sys.exit(f"No episodes found for suite '{suite.name}' under {suite.video_root}")

    episodes = parse_episode_arg(args.episodes, available) if args.episodes else available
    if not episodes:
        sys.exit("No valid episodes selected.")

    if args.dry_run:
        print_dry_run(suite, episodes, language_tasks, v3_meta)
        return

    # Closed set of fruit identities the grader may choose from (reduces mis-ID).
    candidate_fruits: tuple[str, ...] = ()
    if suite.grader == "language" and language_tasks is not None:
        candidate_fruits = tuple(sorted({t.fruit for t in language_tasks.values()}))

    client = load_client()

    print(f"Suite: {suite.name}  |  Model: {args.model}  |  fps: {args.fps}  |  media_resolution: {args.media_resolution}")
    print(f"Grading {len(episodes)} episode(s): {episodes}")

    uploader = VideoUploader(client)
    results: list[dict] = []
    failed: list[int] = []
    try:
        for episode in episodes:
            print(f"\n[episode {episode}] preparing videos and grading...")
            try:
                result = grade_episode(
                    client, uploader, suite, args.model, episode,
                    language_tasks, v3_meta, args.fps, args.media_resolution,
                    candidate_fruits,
                )
            except Exception as e:  # noqa: BLE001 - keep going so one failure doesn't lose the whole run
                failed.append(episode)
                print(f"  !! episode {episode} failed, skipping: {e}")
                continue
            results.append(result)
            print(f"  -> score={result['score']}")
            # Checkpoint after every episode so a later crash never discards completed work.
            write_outputs(suite, results, args.model, args.fps, args.media_resolution, verbose=False)
    finally:
        uploader.cleanup()

    if not results:
        sys.exit("No episodes were graded successfully.")

    print_summary(suite, results)
    write_outputs(suite, results, args.model, args.fps, args.media_resolution)
    if ground_truth:
        print_eval(suite, results, ground_truth)
    if failed:
        print(f"\nWARNING: {len(failed)} episode(s) failed and were skipped: {failed}")


if __name__ == "__main__":
    main()
