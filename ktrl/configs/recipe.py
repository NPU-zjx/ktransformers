"""Resolve an offline KTRL plan from YAML and the model's config.json."""

import json
import math
import shutil
import os
import sys
from pathlib import Path

import yaml

from ktrl.trainer.precision_gate import digest
from ktrl.workers.rollout.sglang.config import plan_rollout

from .fields import fields, integer, path_from, require
from .placement import role_placements


REPO = Path(__file__).resolve().parents[2]


class RecipeLoader(yaml.SafeLoader):
    """Reject ambiguous YAML keys before they can replace a placement setting."""

    def construct_mapping(self, node, deep=False):
        seen = set()
        for key, _ in node.value:
            name = self.construct_object(key)
            if not isinstance(name, str) or name in seen:
                raise ValueError(f"line {key.start_mark.line + 1}: invalid or duplicate key {name!r}")
            seen.add(name)
        return super().construct_mapping(node, deep=deep)



ARCHITECTURE_SPECS = {
    "Qwen3_5MoeForConditionalGeneration": {
        "auto_model_cls": "AutoModelForImageTextToText",
        "wrap_classes": ["Qwen3_5MoeDecoderLayer", "Qwen3_5MoeVisionBlock"],
        "expert_module_names": ("Qwen3_5MoeExperts",),
        "needs_vlm_conv3d_patch": True,
    },
    "Qwen3MoeForCausalLM": {
        "auto_model_cls": "AutoModelForCausalLM",
        "wrap_classes": ["Qwen3MoeDecoderLayer"],
        "expert_module_names": ("Qwen3MoeExperts",),
        "needs_vlm_conv3d_patch": False,
    },
}


def architecture_spec(architecture: str) -> dict:
    if architecture not in ARCHITECTURE_SPECS:
        raise ValueError(f"Unsupported KTRL architecture: {architecture!r}")
    spec = ARCHITECTURE_SPECS[architecture]
    return {
        "auto_model_cls": spec["auto_model_cls"],
        "wrap_classes": list(spec["wrap_classes"]),
        "expert_module_names": tuple(spec["expert_module_names"]),
        "needs_vlm_conv3d_patch": spec["needs_vlm_conv3d_patch"],
    }


def read_model(config, recipe_dir):
    label = "actor_rollout_ref.model"
    fields(config, label, ("path", "dtype"))
    path = path_from(config.get("path"), f"{label}.path", recipe_dir)
    metadata = path / "config.json"
    try:
        raw = json.loads(metadata.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"{metadata}: {error}") from error
    supported = ("Qwen3_5MoeForConditionalGeneration", "Qwen3MoeForCausalLM")
    archs = raw.get("architectures") if isinstance(raw, dict) else None
    matched = [a for a in supported if isinstance(archs, list) and a in archs]
    if not matched:
        raise ValueError(f"{metadata}: KTRL currently requires one of {supported}")
    architecture = matched[0]
    if architecture == "Qwen3_5MoeForConditionalGeneration":
        text = raw.get("text_config")
        if not isinstance(text, dict):
            raise ValueError(f"{metadata}: missing text_config")
        prefix = "text_config."
    else:
        text = raw
        prefix = ""
    count = integer(text.get("num_experts"), f"{prefix}num_experts")
    return {
        "path": str(path),
        "metadata": str(metadata),
        "architecture": architecture,
        "dtype": require(config.get("dtype", "bfloat16"), f"{label}.dtype", ("bfloat16",)),
        "text_layers": integer(text.get("num_hidden_layers"), f"{prefix}num_hidden_layers"),
        "routed_experts_per_moe_layer": count,
        "experts_per_token": integer(text.get("num_experts_per_tok"), f"{prefix}num_experts_per_tok", 1, count),
    }


def optional_role(config, label):
    fields(config, label, ("enabled", "strategy"))
    enabled = config.get("enabled", False)
    if type(enabled) is not bool:
        raise ValueError(f"{label}.enabled must be true or false")
    strategy = require(config.get("strategy", "fsdp2"), f"{label}.strategy", ("fsdp2",))
    if enabled:
        raise ValueError(f"{label}.enabled=true is unsupported by KTRL online GRPO")
    return {"enabled": enabled, "strategy": strategy}


def plan_inputs(config, recipe_dir):
    fields(config, "data", ("train_file", "validation_file", "prompts_per_step", "responses_per_prompt", "max_response_tokens", "max_prompt_tokens", "context_length", "seed", "overlong_buffer_tokens"))
    train_file = config.get("train_file")
    if train_file is not None:
        train_file = path_from(train_file, "data.train_file", recipe_dir)
        if not train_file.is_file():
            raise ValueError(f"data.train_file: missing file {train_file}")
    validation_file = config.get("validation_file")
    if validation_file is not None:
        validation_file = path_from(validation_file, "data.validation_file", recipe_dir)
        if not validation_file.is_file():
            raise ValueError(f"data.validation_file: missing file {validation_file}")
    prompts = integer(config.get("prompts_per_step", 8), "data.prompts_per_step")
    answers = integer(config.get("responses_per_prompt", 4), "data.responses_per_prompt", 2)
    response = integer(config.get('max_response_tokens',8192),'data.max_response_tokens')
    prompt = integer(config.get('max_prompt_tokens',1024),'data.max_prompt_tokens')
    context = integer(config.get('context_length',9216),'data.context_length',prompt+response)
    return {"train_file": str(train_file) if train_file else None,
            "validation_file": str(validation_file) if validation_file else None, "prompts_per_step": prompts,
            "responses_per_prompt": answers, "responses_per_update": prompts * answers,
            'max_response_tokens':response,'max_prompt_tokens':prompt,'context_length':context,
            'seed':integer(config.get('seed',42),'data.seed',0),
            'overlong_buffer_tokens':integer(config.get('overlong_buffer_tokens',0),'data.overlong_buffer_tokens',0,response)}


REWARD_FIELDS = {
    "auto": (),
    "sql_execution": ("database_root", "timeout_seconds", "max_rows", "max_result_bytes", "float_abs_tol", "float_rel_tol"),
    "custom": ("path", "function", "kwargs"),
}


def plan_reward(config, recipe_dir):
    fields(config, "reward", ("name", *(key for keys in REWARD_FIELDS.values() for key in keys)))
    name = require(config.get("name", "auto"), "reward.name", tuple(REWARD_FIELDS))
    unused = set(config) - {"name", *REWARD_FIELDS[name]}
    if unused:
        raise ValueError(f"reward.name={name} does not use {', '.join(sorted(unused))}")
    if name == "auto":
        return {"name": name}
    if name == "custom":
        return {"name": name, **plan_extension(config, "reward", recipe_dir, "function")}
    root = path_from(config.get("database_root"), "reward.database_root", recipe_dir)
    if not root.is_dir():
        raise ValueError(f"reward.database_root: missing directory {root}")
    def number(key, default, positive=False):
        value = config.get(key, default)
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0 or (positive and value == 0):
            raise ValueError(f"reward.{key} must be finite and {'positive' if positive else 'nonnegative'}")
        return value
    timeout = number("timeout_seconds", 2.0, True)
    if timeout > 60:
        raise ValueError("reward.timeout_seconds must be <= 60")
    return {"name": name, "database_root": str(root), "timeout_seconds": timeout,
            "max_rows": integer(config.get("max_rows", 100000), "reward.max_rows", 1, 1000000),
            "max_result_bytes": integer(config.get("max_result_bytes", 8388608), "reward.max_result_bytes", 1, 134217728),
            "float_abs_tol": number("float_abs_tol", 1e-6), "float_rel_tol": number("float_rel_tol", 1e-6)}


def profile_windows(preset):
    windows = {"lightweight": "formal rollout, actor update, weight publication and resource sampling"}
    if preset == "full":
        windows.update({
            "torch": "separate short prefill/decode and actor microbatch windows",
            "nsys": "separate bounded generation, actor and weight-publication timelines",
            "ncu": "one selected GPU hotspot per bounded diagnostic",
        })
    return {"preset": preset, "planned_windows": windows}


def plan_runtime(config, recipe_dir):
    fields(config, "runtime", ("python", "rollout_python", "actor_pythonpath", "rollout_pythonpath",
                               "library_paths", "rollout_library_paths",
                               "cuda_visible_devices", "require_precision_gate", "export_min_free_gib",
                               "final_probe_tokens", "actor_cuda_allocator_conf"))
    interpreter = config.get("python", sys.executable)
    if not isinstance(interpreter, str) or not interpreter.strip():
        raise ValueError("runtime.python must be a nonempty path")
    # Keep the venv entry point, which is often a symlink to a base interpreter.
    python = Path(os.path.abspath(recipe_dir / Path(interpreter).expanduser()))
    if not python.is_file():
        raise ValueError(f"runtime.python: missing interpreter {python}")
    rollout_interp = config.get("rollout_python")
    if rollout_interp is None:
        rollout_python = python
    else:
        if not isinstance(rollout_interp, str) or not rollout_interp.strip():
            raise ValueError("runtime.rollout_python must be a nonempty path")
        rollout_python = Path(os.path.abspath(recipe_dir / Path(rollout_interp).expanduser()))
        if not rollout_python.is_file():
            raise ValueError(f"runtime.rollout_python: missing interpreter {rollout_python}")
    paths = {}
    for key in ("actor_pythonpath", "rollout_pythonpath", "library_paths", "rollout_library_paths"):
        values = config.get(key, [])
        if not isinstance(values, list):
            raise ValueError(f"runtime.{key} must be a list of directories")
        directories = [path_from(value, f"runtime.{key}", recipe_dir) for value in values]
        if any(not directory.is_dir() for directory in directories):
            raise ValueError(f"runtime.{key} contains a missing directory")
        paths[key] = [str(directory) for directory in directories]
    inherited_devices = os.environ.get("CUDA_VISIBLE_DEVICES")
    devices = config.get("cuda_visible_devices", "" if inherited_devices == "-1" else inherited_devices)
    if devices is not None and devices != "":
        parts = devices.split(",") if isinstance(devices, str) else []
        if (not parts or len(set(parts)) != len(parts)
                or any(not part.isascii() or not (part.isdecimal() or part.startswith("GPU-"))
                       for part in parts)):
            raise ValueError("runtime.cuda_visible_devices must be comma-separated GPU indexes or UUIDs")
    gate = config.get("require_precision_gate", False)
    if type(gate) is not bool:
        raise ValueError("runtime.require_precision_gate must be true or false")
    actor_allocator = config.get("actor_cuda_allocator_conf")
    if actor_allocator is not None and (not isinstance(actor_allocator, str) or not actor_allocator.strip()):
        raise ValueError("runtime.actor_cuda_allocator_conf must be a nonempty string")
    return dict(actor_cuda_allocator_conf=actor_allocator,
                python=str(python), rollout_python=str(rollout_python),
                cuda_visible_devices=devices, require_precision_gate=gate,
                final_probe_tokens=integer(config.get("final_probe_tokens", 32), "runtime.final_probe_tokens", 2),
                export_min_free_gib=integer(config.get("export_min_free_gib", 0),
                                            "runtime.export_min_free_gib", 0), **paths)


def _read_recipe(config_path):
    path = Path(config_path).resolve()
    try:
        raw = yaml.load(path.read_text(encoding="utf-8"), Loader=RecipeLoader)
    except yaml.YAMLError as error:
        raise ValueError(f"{path}: {error}") from error
    cfg = fields(raw, "recipe", ("algorithm", "actor_rollout_ref", "expert_placement", "critic", "data", "trainer", "profiling", "runtime", "reward", "multiturn"))
    group = fields(cfg.get("actor_rollout_ref"), "actor_rollout_ref", ("model", "rollout", "actor", "ref"))
    return path, cfg, group


def load_rollout_config(config_path):
    """Select the inference role without requiring an actor or training dataset."""
    path, cfg, group = _read_recipe(config_path)
    model = read_model(group.get("model"), path.parent)
    placement, rollout_placement = role_placements(cfg, group, model)
    return plan_rollout(group.get("rollout", {}), model, path.parent, rollout_placement)


SEVENTASK_FIELDS = ("task", "split", "start_index", "shared_tasks_dir", "bundle", "bridge_python")


def plan_extension(cfg, label, recipe_dir, name_field="name"):
    """A class or function in a Python file outside ktrl. The hash lets a run notice that the file changed."""
    path = path_from(cfg.get("path"), f"{label}.path", recipe_dir)
    if not path.is_file():
        raise ValueError(f"{label}.path: missing file {path}")
    name, kwargs = cfg.get(name_field), cfg.get("kwargs")
    if not isinstance(name, str) or not name.isidentifier():
        raise ValueError(f"{label}.{name_field} must be the name of a class or function in {path}")
    if kwargs is not None and (not isinstance(kwargs, dict) or not all(isinstance(key, str) for key in kwargs)):
        raise ValueError(f"{label}.kwargs must be a mapping with text keys")
    return {"path": str(path), name_field: name, "kwargs": kwargs or {}, "sha256": digest(path)}


def _plan_multiturn(raw, recipe_dir):
    cfg = fields(
        raw,
        "multiturn",
        (
            "enabled",
            "environment",
            "task",
            "split",
            "start_index",
            "client_semaphore_cap",
            "observer_level",
            "formal_observer_dir",
            "shared_tasks_dir",
            "bundle",
            "bridge_python",
            "trace_dir",
            "disable_kt_phase_profile",
            "verify_param_change",
        ),
    )
    enabled = cfg.get("enabled", False)
    if type(enabled) is not bool:
        raise ValueError("multiturn.enabled must be boolean")
    if not enabled:
        return {"enabled": False}
    environment = None
    if cfg.get("environment") is not None:
        label = "multiturn.environment"
        environment = plan_extension(fields(cfg["environment"], label, ("path", "name", "kwargs")), label, recipe_dir)
        unused = [key for key in SEVENTASK_FIELDS if cfg.get(key) is not None]
        if unused:
            raise ValueError(f"multiturn.environment replaces the SevenTask environments, which use {', '.join(unused)}. "
                             "Pass settings through environment.kwargs")
    # A SevenTask data row names its own environment. task and start_index state what the data file
    # should contain and are compared with it before the service starts. split is a free note.
    task, split, start_index = cfg.get("task"), cfg.get("split"), cfg.get("start_index")
    if environment is None and (not isinstance(task, str) or not task.strip()):
        raise ValueError("multiturn.task must be a nonempty string")
    if split is not None and (not isinstance(split, str) or not split.strip()):
        raise ValueError("multiturn.split must be a nonempty string")
    if start_index is not None:
        integer(start_index, "multiturn.start_index", 0)
    sem_cap = integer(cfg.get("client_semaphore_cap", 32), "multiturn.client_semaphore_cap", 1, 1024)
    obs_level = require(cfg.get("observer_level", "formal"), "multiturn.observer_level", ("formal",))
    def _opt_path(key, must_be_dir=False, must_be_file=False):
        val = cfg.get(key)
        if val is None:
            return None
        p = path_from(val, f"multiturn.{key}", recipe_dir)
        if must_be_dir and not p.is_dir():
            raise ValueError(f"multiturn.{key}: missing directory {p}")
        if must_be_file and not p.is_file():
            raise ValueError(f"multiturn.{key}: missing file {p}")
        return str(p)
    disable_kt_phase = cfg.get("disable_kt_phase_profile", True)
    if disable_kt_phase is not True:
        raise ValueError("multiturn.disable_kt_phase_profile must be true: multi-turn rollout records no KT phase profile")
    verify_param_change = cfg.get("verify_param_change", False)
    if type(verify_param_change) is not bool:
        raise ValueError("multiturn.verify_param_change must be boolean")
    return {
        "enabled": True,
        "environment": environment,
        "task": task,
        "split": split,
        "start_index": start_index,
        "client_semaphore_cap": sem_cap,
        "observer_level": obs_level,
        "formal_observer_dir": _opt_path("formal_observer_dir", must_be_dir=True),
        "shared_tasks_dir": _opt_path("shared_tasks_dir", must_be_dir=True),
        "bundle": _opt_path("bundle", must_be_dir=True),
        "bridge_python": _opt_path("bridge_python", must_be_file=True),
        "trace_dir": str(path_from(cfg["trace_dir"], "multiturn.trace_dir", recipe_dir)) if cfg.get("trace_dir") else None,
        "disable_kt_phase_profile": disable_kt_phase,
        "verify_param_change": verify_param_change,
    }


def load_plan(config_path, *, steps=None, profiling=None):
    from ktrl.workers.engine.fsdp.config import plan_actor

    path, cfg, group = _read_recipe(config_path)
    algorithm = fields(
        cfg.get("algorithm", {}),
        "algorithm",
        (
            "adv_estimator",
            "rollout_correction",
            "clip_ratio_low",
            "clip_ratio_high",
            "clip_ratio_c",
            "norm_adv_by_std_in_grpo",
            "kl_in_reward",
            "kl_loss",
            "entropy_coeff",
        ),
    )
    estimator = require(algorithm.get("adv_estimator", "grpo"), "algorithm.adv_estimator", ("grpo",))
    correction = fields(algorithm.get("rollout_correction", {}), "algorithm.rollout_correction",
                        ("bypass_mode", "rollout_is", "rollout_is_threshold", "rollout_rs", "rollout_rs_threshold"))
    rollout_is = require(correction.get("rollout_is"), "algorithm.rollout_correction.rollout_is", (None, "token", "sequence"))
    bypass = correction.get("bypass_mode", False)
    if type(bypass) is not bool:
        raise ValueError("algorithm.rollout_correction.bypass_mode must be true or false")
    if bypass and rollout_is is not None:
        raise ValueError("PPO-clip bypass_mode already uses the rollout ratio; disable rollout_is")
    from ktrl.trainer.algorithm.rollout_correction import rejection_rules
    rejection = {}
    if rejection_rules(correction.get("rollout_rs"), correction.get("rollout_rs_threshold")):
        if bypass:
            raise ValueError("rollout_rs requires Actor recomputation")
        rejection = {k: correction[k] for k in ("rollout_rs", "rollout_rs_threshold")}
    threshold = correction.get("rollout_is_threshold", 2.0)
    if type(threshold) not in (int, float) or not 0 < threshold < float("inf"):
        raise ValueError("rollout_is_threshold must be finite and positive")

    def _finite_nonneg(val, label):
        if type(val) not in (int, float) or not math.isfinite(val) or val < 0:
            raise ValueError(f"{label} must be finite and nonnegative, got {val!r}")
        return float(val)

    clip_low = _finite_nonneg(algorithm.get("clip_ratio_low", 0.2), "algorithm.clip_ratio_low")
    clip_high = _finite_nonneg(algorithm.get("clip_ratio_high", 0.28), "algorithm.clip_ratio_high")
    clip_c = _finite_nonneg(algorithm.get("clip_ratio_c", 3.0), "algorithm.clip_ratio_c")
    if clip_c <= 1.0:
        raise ValueError("algorithm.clip_ratio_c must be greater than 1 for dual-clip PPO")
    norm_adv = algorithm.get("norm_adv_by_std_in_grpo", True)
    kl_in_reward = algorithm.get("kl_in_reward", False)
    kl_loss = algorithm.get("kl_loss", False)
    entropy_coeff = _finite_nonneg(algorithm.get("entropy_coeff", 0.0), "algorithm.entropy_coeff")
    for bkey, bval in (("norm_adv_by_std_in_grpo", norm_adv), ("kl_in_reward", kl_in_reward), ("kl_loss", kl_loss)):
        if type(bval) is not bool:
            raise ValueError(f"algorithm.{bkey} must be boolean")
    if kl_in_reward or kl_loss or entropy_coeff != 0.0:
        raise ValueError("KTRL online GRPO currently requires kl_in_reward=false, kl_loss=false, entropy_coeff=0.0")
    algorithm_params = {
        "clip_ratio_low": clip_low,
        "clip_ratio_high": clip_high,
        "clip_ratio_c": clip_c,
        "norm_adv_by_std_in_grpo": norm_adv,
        "kl_in_reward": kl_in_reward,
        "kl_loss": kl_loss,
        "entropy_coeff": entropy_coeff,
    }

    multiturn = _plan_multiturn(cfg.get("multiturn", {}), path.parent)
    model = read_model(group.get("model"), path.parent)
    placement, rollout_placement = role_placements(cfg, group, model)

    # Extract K4-0 rollout keys before delegating to untouched plan_rollout.
    raw_rollout = dict(group.get("rollout", {}) or {})
    rollout_k4_keys = (
        "max_running_requests",
        "max_total_tokens",
        "chunked_prefill_size",
        "attention_backend",
        "sampling_backend",
        "cuda_graph_bs",
        "enable_piecewise_cuda_graph",
        "piecewise_cuda_graph_tokens",
        "temperature",
        "top_p",
        "top_k",
        "enable_thinking",
        "disable_radix_cache",
    )
    rollout_extra = {k: raw_rollout.pop(k) for k in rollout_k4_keys if k in raw_rollout}
    rollout = plan_rollout(raw_rollout, model, path.parent, rollout_placement)
    if not rollout["calculate_log_probs"] and (bypass or rollout_is is not None or rejection):
        raise ValueError("bypass_mode, rollout_is and rollout_rs require calculate_log_probs=true")
    sargs = rollout["server_args"]
    if "disable_radix_cache" in rollout_extra:
        val = rollout_extra["disable_radix_cache"]
        if type(val) is not bool:
            raise ValueError("rollout.disable_radix_cache must be boolean")
        sargs["disable_radix_cache"] = val
    elif multiturn["enabled"]:
        sargs["disable_radix_cache"] = False
    if "max_running_requests" in rollout_extra:
        sargs["max_running_requests"] = integer(rollout_extra["max_running_requests"], "rollout.max_running_requests", 1)
    if "max_total_tokens" in rollout_extra and rollout_extra["max_total_tokens"] is not None:
        sargs["max_total_tokens"] = integer(rollout_extra["max_total_tokens"], "rollout.max_total_tokens", 1)
    if "chunked_prefill_size" in rollout_extra:
        sargs["chunked_prefill_size"] = integer(rollout_extra["chunked_prefill_size"], "rollout.chunked_prefill_size", 1)
    if "attention_backend" in rollout_extra and rollout_extra["attention_backend"] is not None:
        sargs["attention_backend"] = str(rollout_extra["attention_backend"])
    if "sampling_backend" in rollout_extra and rollout_extra["sampling_backend"] is not None:
        sargs["sampling_backend"] = str(rollout_extra["sampling_backend"])
    if "cuda_graph_bs" in rollout_extra and rollout_extra["cuda_graph_bs"] is not None:
        cg = rollout_extra["cuda_graph_bs"]
        if not isinstance(cg, list) or not cg or any(type(x) is not int or x < 1 for x in cg):
            raise ValueError("rollout.cuda_graph_bs must be a nonempty list of positive integers")
        sargs["cuda_graph_bs"] = list(cg)
    if "enable_piecewise_cuda_graph" in rollout_extra:
        val = rollout_extra["enable_piecewise_cuda_graph"]
        if type(val) is not bool:
            raise ValueError("rollout.enable_piecewise_cuda_graph must be boolean")
        sargs["enable_piecewise_cuda_graph"] = val
    if "piecewise_cuda_graph_tokens" in rollout_extra and rollout_extra["piecewise_cuda_graph_tokens"] is not None:
        pt = rollout_extra["piecewise_cuda_graph_tokens"]
        if not isinstance(pt, list) or not pt or any(type(x) is not int or x < 1 for x in pt):
            raise ValueError("rollout.piecewise_cuda_graph_tokens must be a nonempty list of positive integers")
        sargs["piecewise_cuda_graph_tokens"] = list(pt)
    rollout["temperature"] = _finite_nonneg(rollout_extra.get("temperature", 1.0), "rollout.temperature")
    if rollout["temperature"] == 0:
        raise ValueError("rollout.temperature must be positive; greedy rollout has no policy gradient")
    rollout["top_p"] = _finite_nonneg(rollout_extra.get("top_p", 1.0), "rollout.top_p")
    if not 0 < rollout["top_p"] <= 1:
        raise ValueError("rollout.top_p must be in (0, 1]")
    top_k = rollout_extra.get("top_k", -1)
    if type(top_k) is not int or (top_k != -1 and top_k < 1):
        raise ValueError("rollout.top_k must be -1 (disabled) or a positive integer")
    rollout["top_k"] = top_k
    enable_thinking = rollout_extra.get("enable_thinking", True)
    if type(enable_thinking) is not bool:
        raise ValueError("rollout.enable_thinking must be boolean")
    rollout["enable_thinking"] = enable_thinking

    # Extract K4-0 actor keys before delegating to untouched plan_actor.
    raw_actor = dict(group.get("actor", {}) or {})
    actor_k4_keys = (
        "weight_decay",
        "betas",
        "clip_grad",
        "lr_scheduler_type",
        "warmup_steps",
        "logprob_chunk_size",
        "keep_zero_advantage_steps",
        "disable_control_probe",
        "omp_num_threads",
    )
    actor_extra = {k: raw_actor.pop(k) for k in actor_k4_keys if k in raw_actor}
    actor = plan_actor(raw_actor, placement)
    if rollout_placement != placement and not actor["stream_cpu_expert_publication"]:
        raise ValueError("GPU expert rollout requires stream_cpu_expert_publication=true")
    actor["weight_decay"] = _finite_nonneg(actor_extra.get("weight_decay", 0.01), "actor.weight_decay")
    betas = actor_extra.get("betas", [0.9, 0.999])
    if not isinstance(betas, list) or len(betas) != 2 or any(type(b) not in (int, float) or not 0 <= b < 1 for b in betas):
        raise ValueError(f"actor.betas must be a 2-element list in [0, 1), got {betas!r}")
    actor["betas"] = [float(betas[0]), float(betas[1])]
    actor["clip_grad"] = _finite_nonneg(actor_extra.get("clip_grad", 1.0), "actor.clip_grad")
    if actor["clip_grad"] == 0:
        # Trainer skips clipping at zero, and the Actor needs the gradient norm it returns.
        raise ValueError("actor.clip_grad must be positive; use a large value to make clipping inactive")
    actor["lr_scheduler_type"] = require(actor_extra.get("lr_scheduler_type", "constant"), "actor.lr_scheduler_type", ("constant",))
    actor["warmup_steps"] = integer(actor_extra.get("warmup_steps", 0), "actor.warmup_steps", 0)
    if "logprob_chunk_size" in actor_extra and actor_extra["logprob_chunk_size"] is not None:
        actor["logprob_chunk_size"] = integer(actor_extra["logprob_chunk_size"], "actor.logprob_chunk_size", 1)
    else:
        actor["logprob_chunk_size"] = None
    keep_zero = actor_extra.get("keep_zero_advantage_steps", bool(multiturn["enabled"]))
    if type(keep_zero) is not bool:
        raise ValueError("actor.keep_zero_advantage_steps must be boolean")
    actor["keep_zero_advantage_steps"] = keep_zero
    disable_cp = actor_extra.get("disable_control_probe", bool(multiturn["enabled"]))
    if type(disable_cp) is not bool:
        raise ValueError("actor.disable_control_probe must be boolean")
    actor["disable_control_probe"] = disable_cp
    if "omp_num_threads" in actor_extra and actor_extra["omp_num_threads"] is not None:
        actor["omp_num_threads"] = integer(actor_extra["omp_num_threads"], "actor.omp_num_threads", 1, 256)
    else:
        actor["omp_num_threads"] = None
    for backend in (actor, rollout):
        if not (REPO / backend["native_source"]).is_file():
            raise ValueError(f"missing KT backend source: {REPO / backend['native_source']}")
    ref = optional_role(group.get("ref", {}), "actor_rollout_ref.ref")
    critic = optional_role(cfg.get("critic", {}), "critic")
    if multiturn["enabled"] and cfg.get("reward") is not None:
        raise ValueError("reward does not apply to multi-turn training, where the environment gives the reward")
    trainer = fields(cfg.get("trainer", {}), "trainer", (
        "steps", "gradient_accumulation_steps", "optimizer_schedule_steps", "save_freq",
        "keep_full_checkpoints", "export_final_hf", "resume_audit",
    ))
    resume_audit = trainer.get("resume_audit", False)
    if type(resume_audit) is not bool:
        raise ValueError("trainer.resume_audit must be boolean")
    if resume_audit and multiturn["enabled"]:
        raise ValueError("trainer.resume_audit requires the single-turn Actor's update logs")
    num_steps = integer(trainer.get("steps", 1) if steps is None else steps, "trainer.steps")
    inputs = plan_inputs(cfg.get('data', {}),path.parent)
    if multiturn["enabled"]:
        cap, running = multiturn["client_semaphore_cap"], sargs.get("max_running_requests", inputs["responses_per_update"])
        if cap < running:
            raise ValueError(f"multiturn.client_semaphore_cap={cap} must not be below rollout.max_running_requests={running}, "
                             "which defaults to the number of episodes per step")
    mini_prompts = actor["ppo_mini_batch_size"] or inputs["prompts_per_step"]
    if inputs["prompts_per_step"] % mini_prompts:
        raise ValueError("prompts_per_step must be divisible by actor.ppo_mini_batch_size")
    mini_responses = mini_prompts * inputs["responses_per_prompt"]
    if mini_responses % actor["world_size"]:
        raise ValueError("PPO minibatch responses must be divisible by Actor world_size")
    expected_gas = mini_responses // actor["world_size"]
    gas = integer(trainer.get("gradient_accumulation_steps", expected_gas), "trainer.gradient_accumulation_steps")
    if gas != expected_gas:
        raise ValueError("GAS must equal ppo_mini_batch_size * responses_per_prompt / world_size (microbatch=1)")
    actor["ppo_mini_batch_size"] = mini_prompts
    actor["minibatch_responses"] = mini_responses
    actor["minibatches_per_epoch"] = inputs["prompts_per_step"] // mini_prompts
    actor["optimizer_steps_per_rollout"] = actor["minibatches_per_epoch"] * actor["ppo_epochs"]
    required_updates = num_steps * actor["optimizer_steps_per_rollout"]
    profile = fields(cfg.get("profiling", {}), "profiling", ("preset",))
    preset = require(profile.get("preset", "full") if profiling is None else profiling,
                     "profiling.preset", ("light", "full"))
    runtime = plan_runtime(cfg.get("runtime", {}), path.parent)
    return {
        "mode": "dry-run",
        "orchestrator": "KTRL",
        "recipe": str(path),
        "algorithm": estimator,
        "algorithm_params": algorithm_params,
        "multiturn": multiturn,
        "reward": plan_reward(cfg.get("reward", {}), path.parent),
        "rollout_correction": {"bypass_mode": bypass, "rollout_is": rollout_is, "rollout_is_threshold": threshold, **rejection},
        "runtime": runtime,
        "model": model,
        "expert_placement": (placement if placement == rollout_placement else
                             {"actor": placement, "rollout": rollout_placement}),
        "active_roles": ["rollout", "actor"],
        "rollout": rollout,
        "actor": actor,
        "ref": ref,
        "critic": critic,
        "inputs": inputs,
        "gradient_accumulation_steps": gas,
        "optimizer_schedule_steps": integer(
            trainer.get("optimizer_schedule_steps", required_updates), "trainer.optimizer_schedule_steps", required_updates
        ),
        "keep_full_checkpoints": integer(trainer.get("keep_full_checkpoints", 1), "trainer.keep_full_checkpoints"),
        "save_freq": integer(trainer.get("save_freq", 0), "trainer.save_freq", 0),
        "export_final_hf": bool(trainer.get("export_final_hf", False)),
        "resume_audit": resume_audit,
        "max_updates": num_steps,
        "profiling": profile_windows(preset),
        "resources": {
            "planned_gpu_ranks": {"rollout": rollout["server_args"]["tp_size"], "actor": actor["world_size"]},
            "role_runtimes": "separate processes",
            "checkout_disk_free_bytes": shutil.disk_usage(REPO).free,
        },
    }
