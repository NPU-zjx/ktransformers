"""Start-up shared by the single-turn and multi-turn Actors: process group, first batch, model and Trainer.

Call the functions in this order. TrainingArguments has to exist before the model is loaded.
"""
import json
import os
from datetime import timedelta

import torch
import torch.distributed as dist
import transformers
from transformers import TrainingArguments

from ktrl.configs.recipe import architecture_spec
from ktrl.workers.engine.fsdp import checkpoint_context
from ktrl.workers.engine.fsdp.memory.cpu_residency import verify_packed_weight_allocator
from ktrl.workers.engine.fsdp.memory.residency import GPUStateParking, release_unused_router_weights

from .actor_batch import FixedRows, collate, validate_rows
from .actor_rounds import packed_page_mode


def init_distributed(plan):
    from ktrl.workers.engine.fsdp.hot_experts import configure_hot_experts
    configure_hot_experts(plan["actor"])
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", timeout=timedelta(minutes=75), device_id=torch.device("cuda", rank))
    world = dist.get_world_size()
    if world != plan["actor"]["world_size"]:
        raise ValueError(f"Actor has {world} ranks, expected {plan['actor']['world_size']}")
    return rank


def first_round(callback_cls, plan, batch_dir, folder, restore_from=None, resume_training=False, resident_rounds=None,
                **kwargs):
    """Read the first batch and return the callback that will run its rounds."""
    dataset = FixedRows(batch_dir)
    validate_rows(dataset, plan)
    start_step = json.loads((restore_from / "trainer_state.json").read_text())["global_step"] if resume_training else 0
    steps = plan["actor"]["optimizer_steps_per_rollout"]
    evidence = callback_cls(folder, dataset, start_step, **kwargs)
    evidence.plan = plan
    evidence.resume_checkpoint = restore_from
    evidence.resident_rounds = resident_rounds
    evidence.round_index = start_step // steps + 1
    evidence.target_step = start_step + steps
    dataset.configure(plan, evidence.round_index)
    (folder / "old_logp").mkdir(exist_ok=True)
    evidence.event("load_start")
    return evidence


def training_arguments(evidence, restore_from=None, save_strategy="steps"):
    """The Trainer settings. Warmup is not here: BaseGRPOTrainer builds its own scheduler from the plan."""
    plan = evidence.plan
    actor, inputs = plan["actor"], plan["inputs"]
    longest = inputs["context_length"] if evidence.resident_rounds else max(
        len(row["prompt"]) + len(row["response"]) for row in evidence.data.rows)
    kt = dict(actor["kt_config"], kt_skip_expert_loading=True, kt_lora_rank=0, kt_model_max_length=longest,
              kt_max_cache_depth=1)
    if restore_from:
        kt["kt_expert_checkpoint_path"] = str(restore_from)
    recompute = kt["kt_activation_policy"]["gpu"] == "recompute"
    return TrainingArguments(
        output_dir=str(evidence.out / "trainer"),
        per_device_train_batch_size=1,
        gradient_accumulation_steps=plan["gradient_accumulation_steps"],
        learning_rate=actor["learning_rate"],
        weight_decay=actor["weight_decay"],
        adam_beta1=actor["betas"][0],
        adam_beta2=actor["betas"][1],
        adam_epsilon=1e-8,
        optim="adamw_torch",
        max_grad_norm=actor["clip_grad"],
        lr_scheduler_type="constant",
        max_steps=plan["optimizer_schedule_steps"],
        logging_steps=1,
        save_strategy=save_strategy,
        save_steps=1,
        report_to="none",
        dataloader_num_workers=0,
        dataloader_pin_memory=False,
        remove_unused_columns=False,
        accelerator_config={"gradient_accumulation_kwargs": {"sync_each_batch": True}},
        bf16=True,
        seed=inputs["seed"],
        ignore_data_skip=True,
        gradient_checkpointing=recompute,
        gradient_checkpointing_kwargs={"use_reentrant": False, "context_fn": checkpoint_context} if recompute else None,
        fsdp="full_shard auto_wrap",
        fsdp_config={
            "version": 2,
            "cpu_ram_efficient_loading": True,
            "reshard_after_forward": True,
            "transformer_layer_cls_to_wrap": architecture_spec(plan["model"]["architecture"])["wrap_classes"],
        },
        kt_config=kt,
    )


def load_model(plan, restore_from=None):
    """Load the model on this rank's GPU; return it with the router cleanup and, on rank 0, the allocator proof."""
    shard_dtype = getattr(torch, plan["actor"]["gpu_shard_dtype"])
    model_cls = getattr(transformers, architecture_spec(plan["model"]["architecture"])["auto_model_cls"])
    model = model_cls.from_pretrained(
        str(restore_from or plan["model"]["path"]),
        dtype=shard_dtype if restore_from else torch.bfloat16,
        device_map={"": f"cuda:{torch.cuda.current_device()}"},
        attn_implementation="sdpa",
        local_files_only=True,
    )
    # LlamaFactory full tuning upcasts registered trainable parameters; native KT
    # owns its BF16 CPU expert buffers separately. Never upcast/migrate those buffers.
    for parameter in model.parameters():
        if parameter.requires_grad and parameter.numel():
            assert parameter.device.type == "cuda"
            parameter.data = parameter.data.to(shard_dtype)
    # A loop variable would otherwise retain the original full lm_head after
    # FSDP2 replaces module parameters with new DTensor Parameters.
    del parameter
    router_cleanup = release_unused_router_weights(model)
    if not model._kt_wrappers:
        raise RuntimeError("Actor model has no KT expert layers")
    error, allocator_proof = [None], None
    if dist.get_rank() == 0:
        try:
            allocator_proof = verify_packed_weight_allocator(model, expect_mode=packed_page_mode(plan))
        except BaseException as exc:
            error[0] = repr(exc)
    dist.broadcast_object_list(error, src=0)
    if error[0] is not None:
        raise RuntimeError(f"Initial packed weight allocator verification failed: {error[0]}")
    model.config.use_cache = False
    return model, router_cleanup, allocator_proof


def build_trainer(trainer_cls, evidence, model, args, save_model_only=False):
    from torch.distributed.fsdp import MixedPrecisionPolicy
    plan = evidence.plan
    trainer = trainer_cls(evidence.data, evidence, model=model, args=args, data_collator=collate,
                          rollout_correction=plan["rollout_correction"])
    plugin = trainer.accelerator.state.fsdp_plugin
    plugin.mixed_precision_policy = MixedPrecisionPolicy(
        param_dtype=torch.bfloat16,
        reduce_dtype=getattr(torch, plan["actor"]["mixed_precision_policy"]["reduce_dtype"]))
    evidence.trainer = trainer
    trainer.rollout_state_parking = GPUStateParking(
        slab_bytes=plan["actor"]["parking_slab_mib"] * 2**20,
        defer_optimizer=plan["actor"].get("defer_optimizer_restore", False))
    # Trainer initializes the FSDP plugin in sharded mode and rejects model-only
    # saves in that mode. Enable them after selecting the native full export.
    plugin.set_state_dict_type("FULL_STATE_DICT")
    trainer.args.save_only_model = save_model_only or bool(evidence.resident_rounds)
    return trainer
