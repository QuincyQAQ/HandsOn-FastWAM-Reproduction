"""Run native t25 in the face-to-face ward using FastWAM HTTP or verified command replay."""
import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REFERENCE = HERE / "reference"
TASK = "t25_place_cup_on_plate"
CHECKPOINT = "9d8532d0ad8b62596ba070f7f663c9e58d67a059523b7fe4c21ea7028bedf46f"
COMMAND_HASH = "b14db79bf2792f65045231c65e102f137a4973cce685ef64d05589e74e2e370b"
CHUNK = 16
REFERENCE_LENGTH = 161


def read_json(path):
    return json.loads(path.read_text())


def commands(content):
    return np.asarray([json.loads(line)["action"] for line in content.splitlines()], dtype=np.float32)


class RecordedCommands:
    def __init__(self, cfg):
        meta = read_json(REFERENCE / "RESULT.json")
        prompt = read_json(REFERENCE / "PROMPT.json")
        if (meta["task"] != TASK or meta["seed"] != 0 or not meta["success"]
                or meta["policy_metadata"]["checkpoint_sha256"] != CHECKPOINT
                or cfg["task"] != TASK or cfg["prompt"] != prompt["prompt"]):
            raise ValueError("FastWAM reference identity or prompt differs")
        archive = (REFERENCE / "steps.jsonl").read_bytes()
        if hashlib.sha256(archive).hexdigest() != COMMAND_HASH:
            raise ValueError("Reference command log hash differs")
        self.actions = commands(archive)
        if self.actions.shape != (REFERENCE_LENGTH, 52) or not np.isfinite(self.actions).all():
            raise ValueError("Incomplete reference trajectory")

    def start(self):
        return dict(model="replay_of_fastwam", live_inference=False, seed=0,
                    reference_sha256=COMMAND_HASH, checkpoint_sha256=CHECKPOINT)

    def predict(self, state, images, index, seed):
        start = CHUNK * index
        chunk = self.actions[start:start + CHUNK]
        if not len(chunk):
            raise RuntimeError("Reference actions exhausted")
        # The transport must return 16 actions. The native rollout budget ends
        # at the last recorded action and never applies the shape-padding rows.
        return np.concatenate((chunk, np.repeat(chunk[-1:], CHUNK - len(chunk), axis=0)))

    def close(self):
        pass


def verify(output, replay):
    error = output / "ERROR.json"
    if error.exists():
        raise RuntimeError(f"Native simulation failed: {read_json(error)['error']} ({error})")
    result = read_json(output / "RESULT.json")
    scene = read_json(output / "BEDSIDE_SCENE.json")
    steps = result["steps"]
    if not scene["native_physics_unchanged"]:
        raise RuntimeError("Ward geometry changed native physics")
    for name in ["BEDSIDE_RECORDING.json", "DETAIL_RECORDING.json"]:
        receipt = read_json(output / name)
        if receipt["frame_steps"] != result["frame_steps"] or receipt["exit_code"]:
            raise RuntimeError("Observer recording disagrees with the native steps")
    native = result["native_return"]
    info = dict(task=TASK, seed=result["seed"], steps=steps, success=result["success"],
                native_terminated=native["terminated"], native_reward=native["reward"],
                policy="replay_of_fastwam" if replay else "live_fastwam", live_inference=not replay,
                checkpoint_sha256=CHECKPOINT, native_physics_unchanged=True, observer="bedside.mp4",
                detail="task-detail.mp4", agent_scheduler=False, navigation=False)
    info["render_samples_per_pixel"] = read_json(output / "RENDERING.json")["room"]["profile"]["spp"]
    if replay:
        source = [json.loads(line) for line in (REFERENCE / "steps.jsonl").read_bytes().splitlines()]
        executed = [json.loads(line) for line in (output / "policy_000/steps.jsonl").read_bytes().splitlines()]
        if steps != REFERENCE_LENGTH or len(source) != steps or len(executed) != steps:
            raise RuntimeError(f"Expected the full {REFERENCE_LENGTH}-step reference episode, received {steps} steps")
        if any(row["action"] != ref["action"] for row, ref in zip(executed, source)):
            raise RuntimeError("Native executor received different FastWAM commands")
        for row, ref in zip(executed, source):
            if (row["step"] != ref["step"] or row["native"]["info"]["succeed"] != ref["native"]["info"]["succeed"]
                    or any(row["native"][k] != ref["native"][k] for k in ("reward", "terminated", "truncated"))):
                raise RuntimeError(f"Native task result differs from the original at control step {row['step']}")
        info.update(reference_action_count=REFERENCE_LENGTH, all_executed_actions_match=True,
                    all_native_rewards_and_termination_flags_match=True, action_file_sha256=COMMAND_HASH)
    for filename, phase in [("STATE_CONTRACT.json", "initial"), ("FINAL_STATE.json", "final")]:
        state = read_json(output / filename)
        bodies = state["objects"]
        mug = np.array(bodies["025_mug"]["pose_xyzw"][0][:3])
        plate = np.array(bodies["tray"]["pose_xyzw"][0][:3])
        info[phase] = dict(mug_xyz_m=mug.tolist(), plate_xyz_m=plate.tolist(),
                           horizontal_center_distance_m=float(np.linalg.norm((mug - plate)[:2])))
        if replay:
            ref = read_json(REFERENCE / filename)
            info[phase]["reference_eef52_max_abs_delta"] = float(np.max(np.abs(
                np.asarray(state["state"]) - ref["state"])))
            info[phase]["reference_mug_center_delta_m"] = float(np.linalg.norm(
                mug - ref["objects"]["025_mug"]["pose_xyzw"][0][:3]))
            info[phase]["reference_plate_center_delta_m"] = float(np.linalg.norm(
                plate - ref["objects"]["tray"]["pose_xyzw"][0][:3]))
    (output / "ACTION_CHECK.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info, ensure_ascii=False, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--replay", action="store_true", help="Replay the saved seed-0 FastWAM commands")
    mode.add_argument("--policy-url", help="Live FastWAM HTTP endpoint")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--scene", type=Path, default=ROOT / "scene/bedside-face-to-face.usda")
    parser.add_argument("--output", type=Path, required=True, help="New episode directory")
    parser.add_argument("--record-stride", type=int, choices=(1, 2, 4, 8, 16), default=4)
    parser.add_argument("--samples-per-pixel", type=int, choices=(1, 4, 8, 16, 32), default=32,
                        help="RTX samples per pixel (default 32). Lower values speed up preview rendering.")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    opt = parser.parse_args()
    if opt.replay and opt.seed != 0:
        parser.error("The archived FastWAM actions were recorded for seed 0")
    output = opt.output.resolve()
    scene = opt.scene.resolve(strict=True)
    if not opt.worker:
        if output.exists():
            parser.error("Choose a new episode directory")
        # Kit may exit Python when the worker closes the simulator. Check the
        # receipts in this parent after the movie writers have finished.
        subprocess.run([sys.executable, str(Path(__file__).resolve()),
                        *sys.argv[1:], "--worker"], check=True)
        verify(output, opt.replay)
        return
    from handson.evaluation import policy, rollout
    from handson.evaluation.native import run_episode
    from ward import scene_in_native_task

    formal_write = rollout.write_new

    def write_protocol(path, value):
        if path.name == "PROTOCOL.json":
            value = dict(value, no_future_states_or_reference_actions=not opt.replay,
                         live_policy_inference=not opt.replay, agent_scheduler=False,
                         reference_actions="archived_fastwam" if opt.replay else None,
                         samples_per_pixel=opt.samples_per_pixel)
            if opt.samples_per_pixel != 32:
                for name in ("cadence", "recording_cadence"):
                    value[name] = dict(value[name], renderer_quality_changes=True)
        formal_write(path, value)

    with ExitStack() as contexts:
        contexts.enter_context(scene_in_native_task(scene, opt.samples_per_pixel))
        contexts.enter_context(patch.object(rollout, "write_new", write_protocol))
        if opt.replay:
            contexts.enter_context(patch.dict(policy.TRANSPORTS, {"recorded_fastwam": RecordedCommands}))
            params = dict(transport="recorded_fastwam")
        else:
            meta = read_json(REFERENCE / "RESULT.json")["policy_metadata"]
            keys = ("model", "step", "checkpoint_sha256", "state_dim", "action_dim",
                    "state_semantics", "action_semantics", "side_order", "coordinate_frame",
                    "action_horizon", "control_hz", "history_frames", "render_stride")
            params = dict(transport="http_physical_eef52", endpoint=opt.policy_url, front_wire_key="front",
                          required_metadata={k: meta[k] for k in keys})
        run_episode(TASK, output, seed=opt.seed, policy=params, render_stride=CHUNK,
                    record_stride=opt.record_stride, max_policy_steps=REFERENCE_LENGTH if opt.replay else 405,
                    execution_settings=dict(action_horizon=CHUNK, history_frames=1, history_stride=CHUNK))


if __name__ == "__main__":
    main()
