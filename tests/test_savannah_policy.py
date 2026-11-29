"""franka_sim.policies.savannah: savannah checkpoints as franka_sim policies.

Needs savannah (and torch) in the environment, so it's skipped in franka_sim's own venv. Run it
from savannah's, where franka_sim is installed:

    cd ~/savannah && uv run pytest ~/programming/python/franka_sim/tests/test_savannah_policy.py

The checkpoints are tiny and untrained (a dummy vision backbone): this tests the plumbing, not a
policy. It reads the two datasets' Hub metadata (no episode data).
"""

from functools import partial
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("savannah.pretrained")

import torch  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402
from savannah.factory import build_policy, build_task  # noqa: E402
from savannah.pretrained import save_pretrained  # noqa: E402

import franka_sim  # noqa: E402
from franka_sim.benchmark import evaluate, policy_observation  # noqa: E402
from franka_sim.policies.savannah import SavannahPolicy, eval_defaults, make  # noqa: E402

ACTION_HORIZON, OBS_HORIZON = 8, 2

DELTA = {  # hammer_nails_long, 2-6 nails, delta_ee_pose: the only export with delta labels
    "repo_id": "suhrudhsarathy/franka_sim_hammer_nails_long_2-6",
    "env_name": "hammer_nails_long",
    "cameras": ["front", "wrist"],
    "action_key": "action.delta_ee_pose",
    "action_dim": 7,
    "task_kwargs": {"num_nails": [2, 6]},
}
MASK = {  # hammer_nails with the target mask, ee_pose
    "repo_id": "suhrudhsarathy/franka_sim_hammer_nails",
    "env_name": "hammer_nails",
    "cameras": ["front", "wrist", "target_mask"],
    "action_key": "action.ee_pose",
    "action_dim": 8,
    "task_kwargs": {},
}


def run_config(spec: dict):
    cams = len(spec["cameras"])
    return OmegaConf.create({
        "name": f"tiny_{spec['env_name']}",
        "model": {
            "_target_": "savannah.models.dit_cross_attn.DITCrossAttnPolicy",
            "embed_dim": 32, "time_embed_dim": 8, "state_embed_dim": 8,
            "decoder_num_blocks": 1, "decoder_num_attn_heads": 2, "decoder_feedforward_dim": 64,
            "state_dim": 8, "num_obs": OBS_HORIZON, "action_dim": spec["action_dim"],
            "action_horizon": ACTION_HORIZON, "num_cameras": cams, "use_rope": True,
            "language_encoder": None,
            "vision_encoder": {
                "_target_": "savannah.models.encoders.VisionEncoder",
                "backbone": {"_target_": "savannah.models.backbones.DummyVisionBackbone", "out_channels": 16},
                "embed_dim": 32, "num_cameras": cams, "num_obs": OBS_HORIZON,
            },
            "objective": {"_target_": "savannah.objectives.FlowMatchingObjective", "inference_steps": 2},
        },
        "task": {
            "_target_": "savannah.tasks.franka_sim.FrankaSimTask",
            "state_dim": 8, "action_dim": spec["action_dim"], "task_kwargs": spec["task_kwargs"],
            "config": {
                "_target_": "savannah.data.dataset.DataSetConfig",
                "repo_id": spec["repo_id"], "env_name": spec["env_name"], "fps": 20,
                "cameras": spec["cameras"], "action_key": spec["action_key"], "image_size": 32,
                "obs_horizon": OBS_HORIZON, "action_horizon": ACTION_HORIZON, "num_workers": 0,
            },
        },
    })


def save_checkpoint(root, spec: dict) -> str:
    cfg = run_config(spec)
    task = build_task(cfg, torch.device("cpu"))
    policy = build_policy(cfg)
    return str(save_pretrained(root / spec["env_name"] / "best_model", cfg, task, policy.state_dict()).parent)


@pytest.fixture(scope="module")
def delta_ckpt(tmp_path_factory):
    return save_checkpoint(tmp_path_factory.mktemp("ckpt"), DELTA)


@pytest.fixture(scope="module")
def mask_ckpt(tmp_path_factory):
    return save_checkpoint(tmp_path_factory.mktemp("ckpt"), MASK)


def delta_env(num_envs=2):
    return franka_sim.make("hammer_nails_long", num_envs=num_envs, action_mode="delta_ee_pose",
                           cameras=("front", "wrist"), image_size=(256, 256), max_episode_steps=8,
                           task_kwargs={"num_nails": (2, 6)})


def test_eval_defaults_come_from_the_checkpoint(delta_ckpt, mask_ckpt):
    assert eval_defaults(delta_ckpt) == {
        "tasks": ["hammer_nails_long"], "action_mode": "delta_ee_pose", "cameras": ["front", "wrist"],
        "mask_camera": None, "image_size": (256, 256), "task_kwargs": {"num_nails": (2, 6)},
        "obs_mode": "vision",
    }
    d = eval_defaults(mask_ckpt)
    assert (d["action_mode"], d["cameras"], d["mask_camera"]) == ("ee_pose", ["front", "wrist"], "top")


def test_benchmark_runs_a_savannah_checkpoint(delta_ckpt):
    d = eval_defaults(delta_ckpt)
    r = evaluate("hammer_nails_long", partial(make, pretrained=delta_ckpt, device="cpu"), episodes=3,
                 num_envs=2, cameras=d["cameras"], image_size=d["image_size"], action_mode=d["action_mode"],
                 max_episode_steps=8, task_kwargs=d["task_kwargs"])
    assert r.episodes == 3 and 0.0 <= r.success_rate <= 1.0
    assert set(r.per_count_success) == {2, 3, 4}  # episodes cycle through the recorded counts


def test_benchmark_with_the_target_mask(mask_ckpt):
    d = eval_defaults(mask_ckpt)
    r = evaluate("hammer_nails", partial(make, pretrained=mask_ckpt, device="cpu"), episodes=2, num_envs=2,
                 cameras=d["cameras"], image_size=d["image_size"], mask_camera=d["mask_camera"],
                 action_mode=d["action_mode"], max_episode_steps=5)
    assert r.episodes == 2


def test_replans_every_execute_steps_in_one_batch(delta_ckpt):
    env = delta_env()
    policy = SavannahPolicy(env, delta_ckpt, device="cpu", execute_steps=4)
    batch_sizes = []
    real = policy.model.compute_action

    def counted(batch):
        batch_sizes.append(batch["observation.state"].shape[0])
        return real(batch)

    policy.model.compute_action = counted
    try:
        raw, _ = env.reset(seed=0)
        obs = policy_observation(env, raw)
        policy.reset(np.arange(2), obs)
        for _ in range(8):
            actions = policy.act(obs)
            assert actions.shape == (2, 7) and actions.dtype == np.float32
            raw, *_ = env.step(actions)
            obs = policy_observation(env, raw)
        assert batch_sizes == [2, 2]  # both envs together, every 4 steps

        # A reset env replans on its own at the next step; the other keeps its chunk.
        raw, _ = env.reset(seed=1, env_ids=[0])
        obs = policy_observation(env, raw)
        policy.reset([0], obs)
        policy.act(obs)
        assert batch_sizes == [2, 2, 2]  # env 1's chunk also ran out at step 8 -> both replan
        policy.reset([1], obs)
        policy.act(obs)
        assert batch_sizes[-1] == 1
    finally:
        policy.model.compute_action = real
        env.close()


def test_interrupt_drops_the_chunk_but_keeps_history(delta_ckpt):
    env = delta_env()
    policy = SavannahPolicy(env, delta_ckpt, device="cpu", execute_steps=4)
    raw, _ = env.reset(seed=0)
    obs = policy_observation(env, raw)
    policy.reset(np.arange(2), obs)
    policy.act(obs)
    assert len(policy._queue[0]) == 3 and len(policy._history[0]) == 1
    policy.interrupt([0], obs)
    assert len(policy._queue[0]) == 0 and len(policy._history[0]) == 1
    assert len(policy._queue[1]) == 3
    env.close()


def test_state_uses_the_observed_gripper_command(delta_ckpt):
    env = delta_env(num_envs=1)
    policy = SavannahPolicy(env, delta_ckpt, device="cpu")
    raw, _ = env.reset(seed=0)
    obs = policy_observation(env, raw)
    obs["gripper_command"] = np.array([[0.75]])  # e.g. set by a human during a takeover
    o = policy._env_obs(obs, 0)
    assert o["gripper_command"].tolist() == [0.75]
    env.close()


def env_spec(**overrides):
    """What a remote factory gets instead of the env (franka_sim.dagger.remote.EnvSpec's fields)."""
    spec = {"task": "hammer_nails_long", "action_mode": "delta_ee_pose", "action_dim": 7, "num_envs": 2,
            "cameras": ["front", "wrist"], "image_size": [256, 256], "control_dt": 0.05}
    return SimpleNamespace(**{**spec, **overrides})


def test_builds_from_an_env_spec(delta_ckpt):
    policy = make(env_spec(), pretrained=delta_ckpt, device="cpu")
    assert policy.action_mode == "delta_ee_pose" and policy.num_envs == 2


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"action_mode": "ee_pose", "action_dim": 8}, "--action-mode delta_ee_pose"),
        ({"cameras": ["front"]}, "--cameras front wrist"),
        ({"image_size": [128, 128]}, "--image-size 256 256"),
    ],
)
def test_mismatched_env_fails_with_the_fix(delta_ckpt, overrides, match):
    with pytest.raises(ValueError, match=match):
        make(env_spec(**overrides), pretrained=delta_ckpt, device="cpu")


def test_missing_mask_fails_with_the_fix(mask_ckpt):
    spec = env_spec(task="hammer_nails", action_mode="ee_pose", action_dim=8)
    policy = make(spec, pretrained=mask_ckpt, device="cpu")
    with pytest.raises(ValueError, match="--mask-camera top"):
        policy.reset([0, 1], {"ee_pos": np.zeros((2, 3))})


def test_rerun_is_identical(delta_ckpt):
    def run():
        return evaluate("hammer_nails_long", partial(make, pretrained=delta_ckpt, device="cpu", seed=0),
                        episodes=2, num_envs=2, cameras=("front", "wrist"), image_size=(256, 256),
                        action_mode="delta_ee_pose", max_episode_steps=6,
                        task_kwargs={"num_nails": (2, 6)}).to_dict()

    a, b = run(), run()
    a.pop("seconds"), b.pop("seconds")
    assert a == b
