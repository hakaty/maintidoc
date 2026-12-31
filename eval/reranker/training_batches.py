"""Seeded packing of triplets with disjoint question and evidence within a mini-batch."""

import random

from sentence_transformers.base.sampler import DefaultBatchSampler

from eval.reranker.dataset_schema import words
from eval.reranker.validate_dataset import same_question


def pack_batches(rows, batch_size: int, seed: int) -> list[list[int]]:
    order = list(range(len(rows)))
    random.Random(seed).shuffle(order)
    signature = [(row["query"], words(row["docs"][0]), words(row["docs"][1])) for row in rows]
    batches: list[list[int]] = []

    def conflict(left, right):
        query, p, n = signature[left]
        other_query, other_p, other_n = signature[right]
        return p in (other_p, other_n) or n == other_p or same_question(query, other_query)

    for index in order:
        for batch in batches:
            if len(batch) < batch_size and not any(conflict(index, old) for old in batch):
                batch.append(index)
                break
        else:
            batches.append([index])
    return batches


class ConflictFreeSampler(DefaultBatchSampler):
    def __init__(
        self, dataset, batch_size, drop_last, valid_label_columns=None, generator=None, seed=0
    ):
        super().__init__(dataset, batch_size, drop_last, valid_label_columns, generator, seed)
        self.batches = [
            batch
            for batch in pack_batches(dataset, batch_size, seed)
            if not drop_last or len(batch) == batch_size
        ]

    def __iter__(self):
        batches = self.batches.copy()
        random.Random(self.seed + self.epoch).shuffle(batches)
        yield from batches

    def __len__(self):
        return len(self.batches)
