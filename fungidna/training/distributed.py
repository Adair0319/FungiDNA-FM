import os
import torch
import torch.distributed as dist


def setup_distributed():
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        dist.init_process_group(backend="nccl")
        torch.cuda.set_device(rank % torch.cuda.device_count())
        return rank, world_size
    return 0, 1


def cleanup_distributed():
    if dist.is_initialized():
        dist.destroy_process_group()


def is_main_process() -> bool:
    return not dist.is_initialized() or dist.get_rank() == 0


def print_rank0(*args, **kwargs):
    if is_main_process():
        print(*args, **kwargs)


def get_model(model: torch.nn.Module) -> torch.nn.Module:
    if hasattr(model, "module"):
        return model.module
    return model


def save_checkpoint(model, optimizer, scheduler, scaler, step: int, path: str, rank: int):
    if rank != 0:
        return
    model_to_save = get_model(model)
    ckpt = {
        "model": model_to_save.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "step": step,
    }
    if scaler is not None:
        ckpt["scaler"] = scaler.state_dict()
    torch.save(ckpt, path)
    print(f"Checkpoint saved to {path}")


def should_evaluate(global_step: int, min_steps: int, eval_every: int,
                    patience: int) -> bool:
    if patience <= 0 or eval_every <= 0:
        return False
    return global_step >= min_steps and global_step % eval_every == 0


def sync_stop_decision(stopped_early: bool, stop_step: int, global_step: int,
                       device) -> tuple[bool, int]:
    if dist.is_available() and dist.is_initialized():
        flag = torch.tensor([1 if stopped_early else 0], device=device, dtype=torch.int32)
        dist.broadcast(flag, src=0)
        stopped_early = bool(flag.item())
        if stopped_early:
            stop_step = global_step
    return stopped_early, stop_step
