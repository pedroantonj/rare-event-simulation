"""Deterministic seed hierarchy: root -> study -> configuration -> replication.

The entropy of a stream depends only on these four values, never on execution
order or on the number of worker processes.
"""

from zlib import crc32

import numpy as np

ROOT_SEED = 20261231


def entropy(study, config, replication=0):
    return [ROOT_SEED, crc32(study.encode()), crc32(config.encode()),
            int(replication)]


def stream(study, config, replication=0):
    return np.random.default_rng(np.random.SeedSequence(
        entropy(study, config, replication)))


def label(study, config, replication=0):
    return "-".join(str(v) for v in entropy(study, config, replication))
