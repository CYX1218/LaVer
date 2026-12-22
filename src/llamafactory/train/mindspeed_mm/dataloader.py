"""Stateful batch loading for LaVer's MindSpeed-MM SFT workflow."""

import torch
from datasets import IterableDataset as HFIterableDataset
from datasets.distributed import split_dataset_by_node
from torch.utils.data import IterableDataset
from torchdata.stateful_dataloader import StatefulDataLoader
from torchdata.stateful_dataloader.sampler import StatefulDistributedSampler


class _ReplayableStream(IterableDataset):
    """Let TorchData replay consumed batches because HF omits the shuffle buffer from its state."""

    def __init__(self, dataset):
        self.dataset = dataset

    def __iter__(self):
        yield from self.dataset


class _StreamingDataLoader(StatefulDataLoader):
    """Keep the native Trainer's cyclic iterator on the same pass across ranks."""

    _resuming = False
    _resume_state = None

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        self._resuming = bool(state_dict)
        self._resume_state = state_dict if state_dict else None

    @staticmethod
    def _shift_snapshot_counters(snapshot, batch_offset, sample_offset):
        if not isinstance(snapshot, dict):
            return
        if isinstance(snapshot.get("_sampler_iter_yielded"), int):
            snapshot["_sampler_iter_yielded"] -= batch_offset
        state = snapshot.get("_sampler_iter_state")
        if isinstance(state, dict) and isinstance(state.get("samples_yielded"), int):
            state["samples_yielded"] -= sample_offset

    def _fix_resumed_iterator(self, iterator, state_dict):
        """Compensate torchdata's double-counted fast-forward counters for stateless iterables."""
        if "_snapshot" in state_dict:
            batch_offset = state_dict["_snapshot"].get("_snapshot_step", 0)
            if not batch_offset:
                return
            sample_offset = batch_offset * int(self.batch_size or 1)
            iterator._num_yielded -= batch_offset
            iterator._sampler_iter_yielded -= batch_offset
            sampler_iter = getattr(iterator, "_sampler_iter", None)
            if sampler_iter is not None and hasattr(sampler_iter, "samples_yielded"):
                sampler_iter.samples_yielded -= sample_offset
            for _idx, main in getattr(iterator, "_main_snapshots", ()):
                self._shift_snapshot_counters(main, batch_offset, sample_offset)
            snapshot = getattr(iterator, "_snapshot", None)
            if isinstance(snapshot, dict):
                if isinstance(snapshot.get("_snapshot_step"), int):
                    snapshot["_snapshot_step"] -= batch_offset
                self._shift_snapshot_counters(snapshot.get("_main_snapshot"), batch_offset, sample_offset)
        else:
            batch_offset = state_dict.get("_num_yielded", 0)
            if not batch_offset:
                return
            sampler_state = state_dict.get("_sampler_iter_state") or {}
            sample_offset = sampler_state.get("samples_yielded", 0) or 0
            iterator._num_yielded -= batch_offset
            if hasattr(iterator, "_sampler_iter_yielded"):
                iterator._sampler_iter_yielded -= batch_offset
            sampler_iter = getattr(iterator, "_sampler_iter", None)
            if sampler_iter is not None and hasattr(sampler_iter, "samples_yielded"):
                sampler_iter.samples_yielded -= sample_offset

    def __iter__(self):
        resume_state = self._resume_state if self._resuming else None
        batches = super().__iter__()
        if resume_state:
            self._fix_resumed_iterator(batches, resume_state)
        has_batches = self._resuming
        self._resuming = False
        self._resume_state = None
        world_size = torch.distributed.get_world_size()
        if world_size > 1:
            device = torch.device("npu", torch.npu.current_device()) if torch.distributed.get_backend() == "hccl" else "cpu"
            status = torch.empty(2, dtype=torch.int32, device=device)

        while True:
            error = None
            try:
                batch = next(batches)
            except StopIteration:
                batch = None
            except Exception as exc:
                batch, error = None, exc

            ready, failed = int(batch is not None), int(error is not None)
            if world_size > 1:
                status[0], status[1] = ready, failed
                torch.distributed.all_reduce(status)
                ready, failed = status.tolist()

            if failed:
                raise RuntimeError("A MindSpeed-MM streaming worker failed to produce a batch.") from error
            if ready < world_size:
                if not has_batches:
                    raise ValueError("MindSpeed-MM streaming found a rank with no batches for this pass.")
                if ready and not self.drop_last:
                    raise ValueError("MindSpeed-MM streaming ranks exhausted unevenly. Set dataloader_drop_last=true to discard the distributed tail, or rebalance the data.")
                return

            has_batches = True
            yield batch


def build_sft_dataloader(dataset, *, batch_size, collator, seed, shuffle, drop_last, loader_options):
    rank = torch.distributed.get_rank()
    world_size = torch.distributed.get_world_size()
    # Keep dataloader iterator creation independent of the model's CPU RNG.
    generator = torch.Generator().manual_seed(seed + rank)
    sampler = None
    loader_class = StatefulDataLoader
    if isinstance(dataset, HFIterableDataset):
        if world_size > 1:
            dataset = split_dataset_by_node(dataset, rank=rank, world_size=world_size)
        dataset = _ReplayableStream(dataset)
        shuffle = False  # HF already applies the shared streaming shuffle.
        loader_class = _StreamingDataLoader
    elif world_size > 1:
        sampler = StatefulDistributedSampler(dataset, shuffle=shuffle, seed=seed, drop_last=drop_last)
        shuffle = False

    return loader_class(
        dataset,
        batch_size=batch_size,
        collate_fn=collator,
        sampler=sampler,
        shuffle=shuffle,
        drop_last=drop_last,
        generator=generator,
        **loader_options,
    )
