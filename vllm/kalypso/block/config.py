"""Query-level and operator-level block settings."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

FILTER, MAP, JOIN = "filter", "map", "join"
POLICIES = ("fixed", "always", "threshold")
ORDERINGS = ("none", "survival", "survival_proposal", "random")


@dataclass
class OpSpec:
    kind: str                      # filter | map | join
    instruction: str
    block_size: int = 8            # rows per block (filter/map); j for 1xj join
    label: str = ""
    # join only
    right: list | None = None      # list[Row]
    join_shape: str = "1xj"        # 1xj | kxj
    k: int = 1                     # left rows per block for kxj
    top_k: int | None = None       # fanout control: candidates per left row
    # map only
    answer_tokens_per_row: int = 48
    # Per-operator overrides of the query settings (None = use query's).
    policy: str | None = None
    theta: float | None = None
    linger_ms: float | None = None

    def __post_init__(self):
        if self.kind not in (FILTER, MAP, JOIN):
            raise ValueError(f"unknown block op kind {self.kind!r}")
        if self.join_shape not in ("1xj", "kxj"):
            raise ValueError(f"unknown join shape {self.join_shape!r}")
        if int(self.block_size) < 1:
            raise ValueError("block_size must be >= 1")
        self.block_size = int(self.block_size)


@dataclass
class BlockConfig:
    mode: str = "pipelined"        # pipelined | materialized
    policy: str = "fixed"          # fixed | always | threshold
    theta: float = 0.5             # threshold re-forming: keep while occupancy >= theta
    linger_ms: float = 50.0        # flush a partial block after this long
    ordering: str = "none"         # none | survival | survival_proposal | random
    output_mode: str = "guided"    # guided (JSON schema) | text (strict lines)
    max_block_tokens: int = 14000  # token cap on one block prompt
    max_inflight: int = 64         # per stage, on top of memory admission
    recovery: bool = True
    seed: int = 0
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if self.mode not in ("pipelined", "materialized"):
            raise ValueError(f"unknown mode {self.mode!r}")
        if self.policy not in POLICIES:
            raise ValueError(f"unknown policy {self.policy!r}")
        if self.ordering not in ORDERINGS:
            raise ValueError(f"unknown ordering {self.ordering!r}")
        if self.output_mode not in ("guided", "text"):
            raise ValueError(f"unknown output_mode {self.output_mode!r}")
        if not 0.0 <= float(self.theta) <= 1.0:
            raise ValueError("theta must be in [0, 1]")

    @classmethod
    def from_dict(cls, d: dict | None) -> "BlockConfig":
        d = dict(d or {})
        known = {k: d.pop(k) for k in list(d) if k in cls.__dataclass_fields__}
        return cls(**known, extra=d)
