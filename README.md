# Office Task OpenEnv

Office Task OpenEnv is a real-world office-operations simulation for evaluating agent behavior in customer support workflows.

## Motivation

Many real support workflows require incremental progress, not one-shot answers. This environment models practical tasks where an agent must classify incoming requests, provide useful replies, and escalate when needed.

## Environment API

The environment implements `reset()`, `state()`, and `step(action)`.

- `reset()` returns the initial `Observation`.
- `state()` returns the current `Observation`.
- `step(action)` returns `(observation, reward, done, info)`.

## Observation Space

`Observation` fields:

- `current_text: str` - current user message/task context.
- `step_count: int` - number of executed steps in current episode.
- `remaining_steps: int` - remaining steps before forced termination.
- `score: float` - cumulative score clamped to `[0.0, 1.0]`.

## Action Space

`Action` fields:

- `action_type: str` - one of `classify`, `reply`, `escalate`, `ignore`.
- `content: Optional[str]` - optional free-text action payload.

## Tasks

Difficulty progression:

- Easy: spam classification (`classify`, keyword `spam`)
- Medium: refund response (`reply`, keyword `refund`)
- Hard: angry customer handling (`reply` + `escalate`, keyword `manager`)

## Reward and Grading

Per-step reward includes:

- Positive signal for expected actions.
- Positive signal for relevant content keyword usage.
- Small time penalty to discourage unnecessary loops.

Final task score is deterministic and bounded in `[0.0, 1.0]`, combining action coverage and content quality.

## Setup

1. Create and activate a virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Set inference environment variables:

```bash
set API_BASE_URL=<openai-compatible-endpoint>
set MODEL_NAME=<model-id>
set HF_TOKEN=<api-key>
```

`OPENAI_API_KEY` is also supported as a fallback if `HF_TOKEN` is not set.

## Run Baseline Inference

```bash
python inference.py
```

Logs are emitted in strict `[START]`, `[STEP]`, `[END]` structured format for evaluator parsing.

## Optional Local UI

```bash
python app.py
```

## Docker

```bash
docker build -t office-task-openenv .
docker run --rm office-task-openenv
```

## Expected Baseline Output

The script runs all three tasks (`easy`, `medium`, `hard`) and prints one `[END]` summary per task including success status, steps, score, and reward trajectory.