from enum import unique, Enum


@unique
class SamplingType(Enum):
    BATCH = 'batch'
    MANIFOLD = 'manifold'
    BATCH_MANIFOLD = 'batmanifold'
    ROBIN_MANIFOLD = 'robinmanifold'
