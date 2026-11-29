"""franka_sim.evaluate: the benchmark CLI (also scripts/evaluate.py)."""

import json
import sys
import types
from functools import partial

import pytest

from franka_sim.evaluate import main
from franka_sim.factories import FACTORY_ALIASES, load_factory
from franka_sim.policies import make_policy


def test_scripted_run_writes_results(tmp_path):
    out = tmp_path / "eval.json"
    payload = main(["--policy", "scripted", "--tasks", "reach", "--episodes", "2", "--num-envs", "2",
                    "--image-size", "64", "64", "--max-episode-steps", "5", "--out", str(out)])
    on_disk = json.loads(out.read_text())
    assert on_disk == json.loads(json.dumps(payload))
    assert on_disk["meta"]["obs_mode"] == "privileged" and on_disk["meta"]["action_mode"] == "ee_pose"
    assert on_disk["meta"]["settings_from_policy"] == []
    [r] = on_disk["results"]
    assert r["task"] == "reach" and r["episodes"] == 2


@pytest.fixture
def policy_with_defaults(monkeypatch):
    """A module ``fake_policies`` whose factory (the scripted expert) carries eval_defaults."""
    calls = []

    def make(env, **kwargs):
        return make_policy(env)

    def eval_defaults(**policy_kwargs):
        calls.append(policy_kwargs)
        return {"tasks": ["reach"], "action_mode": "ee_pose", "obs_mode": "privileged", "cameras": [],
                "image_size": (64, 64), "task_kwargs": {}}

    make.eval_defaults = eval_defaults
    module = types.ModuleType("fake_policies")
    module.make = make
    monkeypatch.setitem(sys.modules, "fake_policies", module)
    return calls


def test_policy_defaults_fill_unset_flags(tmp_path, policy_with_defaults):
    out = tmp_path / "eval.json"
    payload = main(["--policy", "fake_policies:make", "--policy-kwargs", '{"ckpt": "run1"}',
                    "--episodes", "1", "--num-envs", "1", "--max-episode-steps", "3", "--out", str(out)])
    assert policy_with_defaults == [{"ckpt": "run1"}]  # called with the policy kwargs
    meta = payload["meta"]
    assert [r["task"] for r in payload["results"]] == ["reach"]
    assert (meta["action_mode"], meta["obs_mode"], meta["image_size"]) == ("ee_pose", "privileged", [64, 64])
    assert "tasks" in meta["settings_from_policy"] and "action_mode" in meta["settings_from_policy"]


def test_explicit_flags_override_policy_defaults(tmp_path, policy_with_defaults):
    payload = main(["--policy", "fake_policies:make", "--tasks", "reach", "--image-size", "32", "32",
                    "--episodes", "1", "--num-envs", "1", "--max-episode-steps", "3",
                    "--out", str(tmp_path / "e.json")])
    assert payload["meta"]["image_size"] == [32, 32]
    assert "image_size" not in payload["meta"]["settings_from_policy"]


def test_factory_specs():
    assert isinstance(load_factory("scripted"), partial)
    assert FACTORY_ALIASES["savannah"] == "franka_sim.policies.savannah:make"
    # Loading the alias imports only the adapter module, never savannah itself.
    factory = load_factory("savannah", {"pretrained": "x"})
    assert factory.func.__module__ == "franka_sim.policies.savannah"
    assert hasattr(factory.func, "eval_defaults")
    with pytest.raises(ValueError, match="policy must be"):
        load_factory("nonsense")
