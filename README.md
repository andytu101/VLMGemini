# AutoGrader — Gemini VLM robot-manipulation grader

Uses Google's Gemini as a vision-language judge to autograde robot manipulation
episodes. Each episode is graded from **all three synchronized camera views**
(`overhead`, `wrist_l`, `wrist_r`). Videos are uploaded to Gemini's File API and
judged with native video understanding (no frame extraction / `ffmpeg` needed).

## Task suites

The grader supports multiple **suites**, selected with `--suite`. Each suite writes
its own output files so runs never overwrite each other:
`results/results_<suite>.json` and `results/results_<suite>.csv`.

### `pnp_toy_in_basket` (default)
Single task: **Pick up the toy and place it into the basket.**

Rubric (max 1.0):
- `+0.5` if the robot picks the toy **fully off the ground**
- `+0.5` if the robot places the toy **fully into the basket**

Data: `/Users/ops/Downloads/pnp_toy_in_basket/observation.images.<view>/chunk-000/episode_XXXXXX.mp4`

### `language_following_easy`
10 language-following tasks, one per episode. The per-episode instruction is read
from the dataset metadata (`meta/episodes.jsonl`) so the graded "correct fruit"
matches what the robot was actually told to do.

Rubric depends on the target:

**Pan / basket tasks (episodes 0-5), max 1.0:**
- `0.25` pick up wrong fruit, or reach for the correct fruit
- `0.5` pick up correct fruit, or pick up wrong fruit but place on the correct place
- `0.75` pick up correct fruit & reach for the correct place
- `1.0` pick up correct fruit & place on the correct place

**Trash tasks (episodes 6-9), max 1.0 (no 0.75 level):**
- `0.25` pick up wrong fruit, or reach for the correct fruit
- `0.5` pick up correct fruit, or pick up wrong fruit but put in the trash can
- `1.0` pick up correct fruit & put in the trash can

Data: `/Users/ops/Downloads/language_following_easy/videos/observation.images.<view>/chunk-000/episode_XXXXXX.mp4`

Scores are computed deterministically in code from booleans Gemini returns (which
fruit it picked, whether it reached/placed at the target), so grading is auditable.

## 1. Prerequisites

- [`uv`](https://docs.astral.sh/uv/). If you need it: `curl -LsSf https://astral.sh/uv/install.sh | sh`
- A Gemini API key.

### Get a Gemini API key

1. Go to [Google AI Studio → API keys](https://aistudio.google.com/apikey).
2. Create an API key and paste it into `.env`:

```
GEMINI_API_KEY=your_actual_key_here
```

`.env` is git-ignored so your key stays local. Note: `gemini-2.5-pro` requires
billing enabled; the free tier only covers models like `gemini-2.5-flash` (and is
capped at ~20 requests/day).

## 2. Run

```bash
# Preview the grading plan without spending any API quota
uv run autograder.py --suite language_following_easy --dry-run

# Grade the toy suite (default), all episodes
uv run autograder.py

# Grade the language-following suite
uv run autograder.py --suite language_following_easy

# Smoke test a single episode
uv run autograder.py --suite language_following_easy --episodes 0

# Grade a range or a set
uv run autograder.py --suite language_following_easy --episodes 0-5
uv run autograder.py --suite language_following_easy --episodes 0,3,7

# Cheaper/faster model
uv run autograder.py --suite language_following_easy --model gemini-2.5-flash
```

Defaults: `--model gemini-2.5-pro`, `--fps 5`, `--media-resolution MEDIUM`.
The fps and resolution knobs are accuracy levers — higher fps helps catch
split-second grasp/release moments; higher resolution helps fine spatial calls.

## 3. Output

A summary table + mean score prints to the terminal, and results are written to
(and re-written after every episode, so partial runs are never lost):

- `results/results_<suite>.json` — full detail: model/fps/resolution, mean score,
  and per-episode booleans, computed score, and reasoning.
- `results/results_<suite>.csv` — one row per episode.

To view results:

```bash
open results/results_language_following_easy.csv
cat results/results_language_following_easy.json
```

## 4. How it works

1. For each episode, upload its 3 view videos via the Gemini File API and wait
   until each is `ACTIVE`.
2. Send all three videos (labeled by camera, sampled at `--fps`) plus a strict,
   suite-specific rubric prompt in a single request, using structured JSON output.
3. Convert the returned booleans into rubric scores deterministically in code.
4. Clean up uploaded files, checkpointing results after each episode.
