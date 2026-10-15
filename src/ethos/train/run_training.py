import math
import os
import time
from itertools import islice
from pathlib import Path

import hydra
import torch as th
from loguru import logger
from omegaconf import DictConfig, OmegaConf
from torch.distributed import destroy_process_group, init_process_group
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler
from transformers import BertConfig, EncoderDecoderConfig, EncoderDecoderModel, GPT2Config

from ..datasets import TimelineDataset
from ..model import GPT2LMNoBiasModel
from ..utils import load_model_checkpoint, setup_torch
from .metrics import estimate_loss
from .utils import ModelType, configure_optimizers, estimate_mfu, get_lr, make_infinite_loader


class SkipOnceDistributedSampler(DistributedSampler):
    """HPO patch: DistributedSampler that skips the first `skip` indices in its first pass only.

    Used on resume so that the data order continues where the interrupted run stopped instead of
    starting from the beginning of the permutation again. With skip=0 it is identical to
    DistributedSampler.
    """

    def __init__(self, dataset, skip: int = 0, **kwargs):
        super().__init__(dataset, **kwargs)
        self.skip = skip

    def __iter__(self):
        it = super().__iter__()
        if self.skip:
            skip, self.skip = self.skip, 0
            it = islice(it, skip, None)
        return it


@hydra.main(version_base=None, config_path="../configs", config_name="training")
def main(cfg: DictConfig):
    """This training script can be run both on a single gpu in debug mode, and also in a larger
    training run with distributed data parallel (ddp).

    To run on a single GPU, example:
    $ ethos_train [args...]

    To run with DDP on 4 gpus on 1 node, example:

    $ torchrun --standalone --nproc_per_node=4 ethos_train [args...]

    To run with DDP on 4 gpus across 2 nodes, example:

    - Run on the first (master) node with example IP 123.456.123.456:

    $ torchrun --nproc_per_node=8 --nnodes=2 --node_rank=0 --master_addr=123.456.123.456
     --master_port=1234 ethos_train [args...]

    - Run on the worker node:

    $ torchrun --nproc_per_node=8 --nnodes=2 --node_rank=1 --master_addr=123.456.123.456
     --master_port=1234 ethos_train [args...]

    (If your cluster does not have Infiniband interconnect prepend NCCL_IB_DISABLE=1)
    """
    model_type = ModelType(cfg.model_type)

    device = cfg.device
    out_dir = Path(cfg.out_dir)
    # various inits, derived attributes, I/O setup
    ddp = int(os.environ.get("RANK", -1)) != -1  # is this a ddp run?
    if ddp:
        init_process_group(backend=cfg.backend)
        ddp_rank = int(os.environ["RANK"])
        ddp_local_rank = int(os.environ["LOCAL_RANK"])
        ddp_world_size = int(os.environ["WORLD_SIZE"])
        device = f"cuda:{ddp_local_rank}"
        th.cuda.set_device(device)
        master_process = ddp_rank == 0  # this process will do logging, checkpointing etc.
        seed_offset = ddp_rank  # each process gets a different seed
        # world_size number of processes will be training simultaneously, so we can scale
        # down the desired gradient accumulation iterations per process proportionally
        assert cfg.gradient_accumulation_steps % ddp_world_size == 0
        cfg.gradient_accumulation_steps //= ddp_world_size
    else:
        # if not ddp, we are running on a single gpu, and one process
        master_process = True
        seed_offset = 0

    tokens_per_iter = cfg.gradient_accumulation_steps * cfg.batch_size * cfg.n_positions

    if master_process:
        logger.info(f"Tokens per iteration per worker: {tokens_per_iter:,}")
        out_dir.mkdir(parents=True, exist_ok=True)
    # HPO patch: seeds are configurable; the defaults (42 and 0) reproduce the original behaviour.
    seed = cfg.get("seed", 42)
    data_seed = cfg.get("data_seed", 0)
    ctx = setup_torch(device, cfg.dtype, seed + seed_offset)

    train_dataset = TimelineDataset(
        cfg.data_fp,
        n_positions=cfg.n_positions,
        is_encoder_decoder=model_type == ModelType.ENC_DECODER,
    )
    vocab = train_dataset.vocab

    vocab_size = math.ceil(len(vocab) / 64) * 64

    train_dataset, val_dataset = train_dataset.train_test_split(cfg.val_size)
    # HPO patch: only the training sampler gets `data_seed`; the validation windows stay fixed.
    train_sampler = SkipOnceDistributedSampler(train_dataset, seed=data_seed) if ddp else None
    train_dataloader, val_dataloader = (
        DataLoader(
            dataset,
            batch_size=cfg.batch_size,
            shuffle=not ddp,
            sampler=sampler,
        )
        for dataset, sampler in [
            (train_dataset, train_sampler),
            (val_dataset, DistributedSampler(val_dataset) if ddp else None),
        ]
    )
    train_dataloader = make_infinite_loader(train_dataloader)

    eval_iters = len(val_dataset) // (cfg.batch_size * cfg.n_positions) + 1
    if master_process:
        logger.info(
            "Train dataset size: {:,}, Val dataset size: {:,} (eval_iters={})".format(
                len(train_dataset), len(val_dataset), eval_iters
            )
        )

    def get_batch() -> tuple[th.Tensor | tuple, th.Tensor]:
        x, y = next(train_dataloader)
        y = y.to(device, non_blocking=True)
        if isinstance(x, list):
            return (x[0].to(device, non_blocking=True), x[1].to(device, non_blocking=True)), y
        return x.to(device, non_blocking=True), y

    iter_num, best_val_loss, best_metric_score, optimizer_state, wandb_path = 0, 1e9, 0, None, None
    if cfg.resume:
        model_fp = out_dir / "recent_model.pt"
        logger.info(f"Resuming from the most recent model: {model_fp}")
        raw_model, checkpoint = load_model_checkpoint(model_fp, map_location=device)
        iter_num = checkpoint["iter_num"]
        best_val_loss = checkpoint["best_val_loss"]
        best_metric_score = checkpoint["best_metric_score"]
        optimizer_state = checkpoint["optimizer"]
        wandb_path = checkpoint["wandb_path"]
        if cfg.get("resume_skip_data", False):
            # HPO patch: continue the data order of the interrupted run. Before the step at
            # iteration iter_num, an uninterrupted run has drawn iter_num * grad_accum batches for
            # training and eval_iters batches for each of the iter_num / eval_interval evaluations
            # (estimate_loss also draws from the training loader). The first batch the resumed run
            # draws is the one the interrupted run would have used next.
            if not ddp:
                raise ValueError("resume_skip_data requires torchrun (DistributedSampler)")
            if iter_num % cfg.eval_interval != 0:
                raise ValueError(f"iter_num {iter_num} is not a multiple of eval_interval")
            rank_eval_iters = math.ceil(eval_iters / ddp_world_size)
            skip_batches = (iter_num // cfg.eval_interval) * rank_eval_iters + (
                iter_num * cfg.gradient_accumulation_steps
            )
            train_sampler.skip = skip_batches * cfg.batch_size
            if master_process:
                logger.info(f"Resume: skipping {skip_batches:,} batches of the training order")
    else:
        config = GPT2Config(
            vocab_size=vocab_size,
            n_positions=cfg.n_positions,
            n_embd=cfg.n_embd,
            n_layer=cfg.n_layer,
            n_head=cfg.n_head,
            n_inner=None,
            activation_function=cfg.activation,
            resid_pdrop=cfg.dropout,
            embd_pdrop=cfg.dropout,
            attn_pdrop=cfg.dropout,
            bias=False,
        )
        if model_type == ModelType.ENC_DECODER:
            encoder_config = BertConfig(
                vocab_size=vocab_size,
                hidden_size=cfg.n_embd,
                num_hidden_layers=1,
                num_attention_heads=cfg.n_head,
                intermediate_size=cfg.n_embd * 4,
                hidden_act=cfg.activation,
                hidden_dropout_prob=cfg.dropout,
                attention_probs_dropout_prob=cfg.dropout,
                max_position_embeddings=train_dataset.dataset.context_size,
                max_length=train_dataset.dataset.context_size,
                is_encoder_decoder=True,
                use_bfloat16=True,
            )
            config = EncoderDecoderConfig.from_encoder_decoder_configs(encoder_config, config)
            raw_model = EncoderDecoderModel(config=config)
        else:
            raw_model = GPT2LMNoBiasModel(config)

        if master_process:
            logger.info(f"Initializing a new model from scratch: {config}")
    logger.info(f"Model parameters: {raw_model.num_parameters() / 1e6:.2f}M")

    raw_model.to(device)
    # initialize a GradScaler. If enabled=False scaler is a no-op
    scaler = th.amp.GradScaler(enabled=(cfg.dtype == "float16"))
    # optimizer
    optimizer = configure_optimizers(
        raw_model, cfg.weight_decay, cfg.lr, (cfg.beta1, cfg.beta2), device
    )
    if optimizer_state is not None:
        optimizer.load_state_dict(optimizer_state)

    num_params = raw_model.num_parameters()
    if master_process:
        logger.info(f"Number of parameters: {num_params / 1e6:.2f}M")
        logger.info(("Not c" if cfg.no_compile else "C") + "ompiling the model...")
    model = th.compile(raw_model, disable=cfg.no_compile)

    if ddp:
        model = DDP(model, device_ids=[ddp_local_rank])

    # logging
    online_logger, wandb_run = None, None
    if cfg.wandb_log and master_process:
        import wandb

        cfg_dict = OmegaConf.to_container(cfg, resolve=True)
        dataset_name = Path(cfg.data_fp).parts[-2]
        cfg_dict.update(
            {
                "dataset": dataset_name,
                "vocab_size": len(vocab),
                "vocab_size_train": vocab_size,
                "model_num_params": num_params,
                "model_num_params_total": raw_model.num_parameters(exclude_embeddings=False),
            }
        )
        run_id = wandb_path.split("/")[-1] if wandb_path is not None else None
        wandb_run = wandb.init(
            project=cfg.wandb_project,
            name=cfg.wandb_run_name,
            config=cfg_dict,
            tags=[dataset_name],
            resume_from=f"{run_id}?_step={iter_num}" if run_id is not None else None,
        )
        online_logger = wandb

    # training loop
    X, Y = get_batch()  # fetch the very first batch
    t0 = time.time()
    local_iter_num = 0  # number of iterations in the lifetime of this process
    running_mfu = -1.0
    while True:
        # determine and set the learning rate for this iteration
        lr = get_lr(iter_num, cfg)
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr

        # evaluate the loss on train/val sets and write checkpoints
        if iter_num % cfg.eval_interval == 0:
            losses = estimate_loss(
                model,
                ctx,
                loaders=[("train", train_dataloader), ("val", val_dataloader)],
                eval_iters=eval_iters,
            )
            if ddp:
                for key in ["loss/train", "loss/val"]:
                    output = [None] * ddp_world_size
                    th.distributed.all_gather_object(output, losses[key])
                    losses[key] = sum(output) / ddp_world_size
            if cfg.get("eval_mode_loss", False):
                # HPO patch: ARES never calls model.eval(), so the loss above is computed with
                # dropout active. Additionally measure the validation loss without dropout (the
                # same fixed validation windows; the training loader is not touched).
                model.eval()
                eval_mode = estimate_loss(
                    model, ctx, loaders=[("val", val_dataloader)], eval_iters=eval_iters
                )
                model.train()
                if ddp:
                    output = [None] * ddp_world_size
                    th.distributed.all_gather_object(output, eval_mode["loss/val"])
                    eval_mode["loss/val"] = sum(output) / ddp_world_size
                losses["loss/val_eval_mode"] = eval_mode["loss/val"]
            if master_process:
                logger.info(
                    "step {}: train loss {:.4f}, val loss {:.4f}".format(
                        iter_num,
                        losses["loss/train"],
                        losses["loss/val"],
                    )
                )
                if "loss/val_eval_mode" in losses:
                    logger.info(
                        "step {}: val loss without dropout {:.4f}".format(
                            iter_num, losses["loss/val_eval_mode"]
                        )
                    )
                if iter_num > 0:
                    checkpoint = {
                        "iter_num": iter_num,
                        "model": raw_model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "best_val_loss": losses["loss/val"],
                        "best_metric_score": best_metric_score,
                        "model_config": raw_model.config,
                        "vocab": vocab.stoi,
                        "model_type": str(model_type),
                        "wandb_path": wandb_run.path if wandb_run is not None else None,
                    }
                    th.save(checkpoint, out_dir / "recent_model.pt")
                    logger.info("Saved the most recent model.")
                    if losses["loss/val"] < best_val_loss:
                        th.save(checkpoint, out_dir / "best_model.pt")
                        logger.info(
                            f"Saved the best model: {best_val_loss} => {losses['loss/val']}"
                        )
                        best_val_loss = losses["loss/val"]

                    if online_logger is not None:
                        epochs = iter_num * tokens_per_iter / len(train_dataset)
                        online_logger.log(
                            {
                                "other/iter": iter_num,
                                "other/lr": lr,
                                "other/mfu": running_mfu * 100,
                                "other/epochs": epochs,
                                **losses,
                            }
                        )

        # forward backward update, with optional gradient accumulation to simulate larger batch size
        # and using the GradScaler if data type is float16
        for micro_step in range(cfg.gradient_accumulation_steps):
            if ddp:
                # in DDP training we only need to sync gradients at the last micro step.
                # the official way to do this is with model.no_sync() context manager, but
                # I really dislike that this bloats the code and forces us to repeat code
                # looking at the source of that context manager, it just toggles this variable
                model.require_backward_grad_sync = micro_step == cfg.gradient_accumulation_steps - 1
            with ctx:
                if isinstance(X, tuple):
                    output = model(input_ids=X[0], decoder_input_ids=X[1], labels=Y)
                else:
                    output = model(input_ids=X, labels=Y)
                loss = output.loss
                loss = (
                    loss / cfg.gradient_accumulation_steps
                )  # scale the loss to account for gradient accumulation
            # immediately async prefetch next batch while model is doing the forward pass on the GPU
            X, Y = get_batch()
            # backward pass, with gradient scaling if training in fp16
            scaler.scale(loss).backward()
        # clip the gradient
        if cfg.grad_clip != 0.0:
            scaler.unscale_(optimizer)
            th.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        # step the optimizer and scaler if training in fp16
        scaler.step(optimizer)
        scaler.update()
        # flush the gradients as soon as we can, no need for this memory anymore
        optimizer.zero_grad(set_to_none=True)

        # timing and logging
        t1 = time.time()
        dt = t1 - t0
        t0 = t1
        if iter_num % cfg.log_interval == 0 and master_process:
            # get loss as float. note: this is a CPU-GPU sync point
            # scale up to undo the division above,
            # approximating the true total loss (exact would have been a sum)
            lossf = loss.item() * cfg.gradient_accumulation_steps
            if local_iter_num >= 5 and model_type == ModelType.DECODER:
                mfu = estimate_mfu(
                    raw_model, num_params, cfg.batch_size * cfg.gradient_accumulation_steps, dt
                )
                running_mfu = mfu if running_mfu == -1.0 else 0.9 * running_mfu + 0.1 * mfu
            logger.info(
                f"[{iter_num}]: loss={lossf:.4f}, time={dt * 1000:.0f}ms, mfu={running_mfu:.2%}"
            )
        iter_num += 1
        local_iter_num += 1

        # termination conditions
        if iter_num > cfg.max_iters:
            break

    if ddp:
        destroy_process_group()


if __name__ == "__main__":
    main()
