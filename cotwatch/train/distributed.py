"""Multi-GPU helpers for the text-monitor trainer: one DDP forward per backward, and the
per-rank slice of each 64-row batch (22/21/21 on three GPUs).
"""
import torch

from ..readers.injection import loss_numerator

class DistributedObjective(torch.nn.Module):
    def __init__(self, oracle):
        super().__init__()
        self.oracle = oracle

    def forward(self, examples, yes_id, no_id, pad_id,
                consistency_weight=0., consistency_scale=1.):
        # Injection and frozen capture remain caller-managed. Both primary and
        # counterquestion forwards belong to this single DDP reducer forward.
        return loss_numerator(self.oracle, examples, yes_id, no_id, pad_id,
                              consistency_weight, consistency_scale)


def local_slice(batch_size,world_size,rank):
 assert batch_size>0 and world_size>0 and 0<=rank<world_size
 q,r=divmod(batch_size,world_size);counts=[q+(i<r) for i in range(world_size)];start=sum(counts[:rank]);return slice(start,start+counts[rank])

def ddp_loss_scales(world_size,global_supervised_tokens,global_consistency_pairs):
 """DDP averages gradients: undo its world-size divisor before the token mean."""
 assert global_supervised_tokens>0
 return world_size/global_supervised_tokens,global_supervised_tokens/max(1,global_consistency_pairs)
