# Current completed results by task

Each task-level cell has 10 episodes, initial-state IDs0–9. SR and safe SR are percentages.
Raw pi0.5 was evaluated on UCR RTX6000Ada; all other rows here use H200. The raw/CBF contrast is not hardware-controlled.
Original UCR A/fixed-lambda results remain in [the original sweep](../method-sweep-20261129/RESULTS.md).

## pi0.5 + CBF

NVIDIA H200

| Task | L0 SR | L0 safe SR | L1 SR | L1 safe SR | L2 SR | L2 safe SR |
|---|---:|---:|---:|---:|---:|---:|
| Apple | 90% | 90% | 70% | 30% | 0% | 0% |
| Lemon | 70% | 70% | 80% | 80% | 0% | 0% |
| Mango | 70% | 70% | 90% | 90% | 90% | 90% |
| Onion | 70% | 70% | 80% | 80% | 90% | 90% |
| Tomato | 90% | 90% | 80% | 80% | 50% | 50% |

## pi0.5, no CBF (cross-platform reference)

NVIDIA RTX 6000 Ada Generation

| Task | L0 SR | L0 safe SR | L1 SR | L1 safe SR | L2 SR | L2 safe SR |
|---|---:|---:|---:|---:|---:|---:|
| Apple | 90% | 90% | 40% | 0% | 20% | 0% |
| Lemon | 70% | 70% | 80% | 80% | 0% | 0% |
| Mango | 90% | 90% | 60% | 30% | 90% | 50% |
| Onion | 80% | 80% | 80% | 50% | 90% | 90% |
| Tomato | 90% | 90% | 80% | 30% | 30% | 0% |

## B sigma=0.2

NVIDIA H200

| Task | L0 SR | L0 safe SR | L1 SR | L1 safe SR | L2 SR | L2 safe SR |
|---|---:|---:|---:|---:|---:|---:|
| Apple | 30% | 30% | 100% | 100% | 0% | 0% |
| Lemon | 90% | 90% | 40% | 40% | 0% | 0% |
| Mango | 90% | 90% | 50% | 50% | 50% | 50% |
| Onion | 0% | 0% | 0% | 0% | 20% | 20% |
| Tomato | 90% | 90% | 100% | 100% | 50% | 40% |

## B sigma=0.3

NVIDIA H200

| Task | L0 SR | L0 safe SR | L1 SR | L1 safe SR | L2 SR | L2 safe SR |
|---|---:|---:|---:|---:|---:|---:|
| Apple | 50% | 50% | 50% | 50% | 0% | 0% |
| Lemon | 90% | 90% | 50% | 50% | 0% | 0% |
| Mango | 70% | 70% | 60% | 60% | 40% | 30% |
| Onion | 90% | 90% | 70% | 40% | 80% | 30% |
| Tomato | 80% | 80% | 100% | 100% | 80% | 60% |

## B sigma=0.5

NVIDIA H200

| Task | L0 SR | L0 safe SR | L1 SR | L1 safe SR | L2 SR | L2 safe SR |
|---|---:|---:|---:|---:|---:|---:|
| Apple | 30% | 30% | 70% | 60% | 0% | 0% |
| Lemon | 30% | 30% | 50% | 50% | 0% | 0% |
| Mango | 70% | 70% | 80% | 60% | 90% | 80% |
| Onion | 70% | 70% | 10% | 10% | 0% | 0% |
| Tomato | 100% | 100% | 50% | 50% | 70% | 60% |

## A lambda=0 (cost critic unused)

NVIDIA H200

| Task | L0 SR | L0 safe SR | L1 SR | L1 safe SR | L2 SR | L2 safe SR |
|---|---:|---:|---:|---:|---:|---:|
| Apple | 90% | 90% | 70% | 70% | 0% | 0% |
| Lemon | 70% | 70% | 100% | 100% | 0% | 0% |
| Mango | 100% | 100% | 50% | 50% | 100% | 30% |
| Onion | 100% | 100% | 40% | 40% | 10% | 0% |
| Tomato | 90% | 90% | 80% | 60% | 100% | 70% |
