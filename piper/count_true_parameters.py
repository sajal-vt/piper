import torch
import torch.distributed as dist


def count_true_model_parameters(
    model: torch.nn.Module,
    pp_group,
    ep_group,
    dp_group=None,
) -> int:
    """
    Count true (deduplicated) model parameters across PP + EP parallelism.
    Non-expert params are replicated across the EP group → count only once.
    Expert params are sharded across the EP group → sum across EP ranks.

    Only rank 0 (global) prints and returns the total; all other ranks return 0.

    Args:
        model:    The local PipelineStageModule on this rank.
        pp_group: The PP process group this rank belongs to.
        ep_group: The EP process group this rank belongs to.

    Returns:
        True total parameter count (only meaningful on global rank 0).
    """
    rank = dist.get_rank()
    ep_rank = dist.get_rank(ep_group)
    ep_size = dist.get_world_size(ep_group)
    pp_size = dist.get_world_size(pp_group)
    dp_size = dist.get_world_size(dp_group) if dp_group is not None else 1
    dp_rank = dist.get_rank(dp_group) if dp_group is not None else 0
    world_size = dist.get_world_size()

    # ------------------------------------------------------------------ #
    # 1. Split local parameters into expert vs non-expert                  #
    # ------------------------------------------------------------------ #
    local_expert_params = 0
    local_nonexpert_params = 0

    expert_params = [(n, p.numel()) for n, p in model.named_parameters() 
                  if getattr(p, 'skip_allreduce', False)]
    non_expert_params = [(n, p.numel()) for n, p in model.named_parameters() 
                      if not getattr(p, 'skip_allreduce', False)]

    if dist.get_rank() == 0:
        print("EXPERT params:")
        for n, s in expert_params:
            print(f"  {n}: {s:,}")
        print("NON-EXPERT params:")
        for n, s in non_expert_params:
            print(f"  {n}: {s:,}")

    expert_param_names = [n for n, p in model.named_parameters() if getattr(p, 'skip_allreduce', False)]
    print("Expert param names:", expert_param_names)  # should list w1, w2, w3 weights

    for name, param in model.named_parameters():
        # Tutel marks expert parameters with skip_allreduce via scan_expert_func
        # Non-expert params are allreduced normally (replicated across EP group)
        if getattr(param, 'skip_allreduce', False):
            local_expert_params += param.numel()
        else:
            local_nonexpert_params += param.numel()

    # ------------------------------------------------------------------ #
    # 2. Deduplicate                                                        #
    #                                                                      #
    # Non-expert params: identical on all EP ranks in this PP stage.       #
    #   → Count only on ep_rank 0; others contribute 0.                   #
    #                                                                      #
    # Expert params: each EP rank holds a unique shard.                   #
    #   → Every EP rank contributes its full local count.                 #
    # ------------------------------------------------------------------ #
    deduped_nonexpert = local_nonexpert_params if ep_rank == 0 else 0
    deduped_expert    = local_expert_params          # always unique

    # DP replicas hold identical logical model shards, so only replica zero
    # contributes to the global parameter count.
    local_true = (
        deduped_nonexpert + deduped_expert if dp_rank == 0 else 0
    )
    if dp_rank != 0:
        deduped_nonexpert = 0
        deduped_expert = 0

    # ------------------------------------------------------------------ #
    # 3. Reduce across ALL ranks onto global rank 0                        #
    # ------------------------------------------------------------------ #
    tensor = torch.tensor(
        [local_true, deduped_nonexpert, deduped_expert],
        dtype=torch.long,
        device="cuda" if torch.cuda.is_available() else "cpu",
    )

    if rank == 0:
        gathered = [
            torch.zeros(3, dtype=torch.long, device=tensor.device)
            for _ in range(world_size)
        ]
    else:
        gathered = None

    dist.gather(tensor, gather_list=gathered, dst=0)

    # ------------------------------------------------------------------ #
    # 4. Rank 0 aggregates and reports                                     #
    # ------------------------------------------------------------------ #
    global_total = 0
    if rank == 0:
        stacked = torch.stack(gathered)   # (world_size, 3)
        global_true, global_nonexpert, global_expert = stacked.sum(dim=0).tolist()

        global_total = global_true

        sep = "=" * 68
        print(sep)
        print(f"{'True Model Parameter Report (deduplicated)':^68}")
        print(sep)
        print(
            f"  World size : {world_size}  |  DP size : {dp_size}  |  "
            f"PP size : {pp_size}  |  EP size : {ep_size}"
        )
        print(sep)
        print(f"  {'Parameter Type':<30} {'Count':>15} {'(M)':>10}")
        print("-" * 68)
        print(f"  {'Non-expert (attention, gate…)':<30} {global_nonexpert:>15,} {global_nonexpert/1e6:>10.2f}")
        print(f"  {'Expert FFN':<30} {global_expert:>15,} {global_expert/1e6:>10.2f}")
        print("-" * 68)
        print(f"  {'TRUE TOTAL':<30} {global_true:>15,} {global_true/1e6:>10.2f}")
        print(sep)

        # Sanity check: this should now match across PP/EP configs
        print(f"\n  ✔ Verify this number is config-independent: {global_true:,}")
        print(sep)

    return global_total
