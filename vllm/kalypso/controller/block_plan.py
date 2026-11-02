"""Preflight compilation for block filter/map plans."""

from __future__ import annotations

from dataclasses import dataclass

from vllm.kalypso.blocks.config import (
    BlockFilterConfig,
    BlockJoinConfig,
    BlockMapConfig,
)
from vllm.kalypso.blocks.errors import BlockConfigurationError
from vllm.kalypso.sem_ops.block_filter import BlockFilter
from vllm.kalypso.sem_ops.block_map import BlockMap
from vllm.kalypso.sem_ops.block_join import BlockJoin


@dataclass(frozen=True)
class BlockPlan:
    operators: tuple[BlockFilter | BlockMap | BlockJoin, ...]


def compile_block_plan(
    logical_ops: list[dict], *, blocking: bool
) -> BlockPlan | None:
    """Recognize supported unary plans and one direct block join."""
    parsed: list[
        tuple[
            int,
            BlockFilterConfig | BlockMapConfig | BlockJoinConfig | None,
            dict,
            str,
        ]
    ] = []
    found_block_mode = False
    for position, node in enumerate(logical_ops):
        name = node.get("op")
        args = node.get("args", {})
        if not isinstance(args, dict):
            raise BlockConfigurationError("operator args must be an object", position)
        if name not in {"sem_filter", "sem_map", "join"}:
            if args.get("execution") == "block":
                raise BlockConfigurationError(
                    f"block execution is unsupported for operator {name!r}", position
                )
            parsed.append((position, None, args, name))
            continue

        config = (
            BlockFilterConfig.from_operator_args(args, position)
            if name == "sem_filter"
            else BlockJoinConfig.from_operator_args(args, position)
            if name == "join"
            else BlockMapConfig.from_operator_args(args, position)
        )
        found_block_mode |= config is not None
        parsed.append((position, config, args, name))

    if not found_block_mode:
        return None
    if blocking:
        raise BlockConfigurationError("blocking=True is unsupported with block execution")

    join_positions = [position for position, config, _, _ in parsed if isinstance(config, BlockJoinConfig)]
    if len(join_positions) > 1:
        raise BlockConfigurationError("at most one block join is supported", join_positions[1])

    compiled: list[BlockFilter | BlockMap | BlockJoin] = []
    for position, config, args, name in parsed:
        if config is None:
            raise BlockConfigurationError(
                "block operators cannot be mixed with tuple operators", position
            )
        if args.get("cascade") or args.get("llm_cascade"):
            raise BlockConfigurationError("cascade options are unsupported", position)
        if name == "sem_filter":
            compiled.append(BlockFilter(config, position))
        elif name == "sem_map":
            compiled.append(BlockMap(config, position))
        else:
            compiled.append(BlockJoin(config, position))
    return BlockPlan(tuple(compiled))


# Compatibility aliases for existing internal callers while they migrate.
BlockFilterPlan = BlockPlan
compile_block_filter_plan = compile_block_plan
