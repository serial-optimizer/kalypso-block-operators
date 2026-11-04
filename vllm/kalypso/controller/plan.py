import json
import random

from vllm.kalypso.execution import query_stats
from vllm.kalypso.sem_ops import OpBehavior, OpName, ops
from vllm.kalypso.query import Query
from vllm.kalypso.data import data
from vllm.kalypso.budget import KVMemoryManager
from vllm.kalypso.execution.pipeline_execution import PlanExecutor
from vllm.kalypso.controller.map_estimator import MapRatioEstimator
from .stage import Stage, Task, stage_builder
from .strategy import default_max_block_tokens, make_policy
from . import autobatch
from vllm.kalypso.sem_ops.prompt_utils import get_system_prompt

class SemanticPlan:
    ESTIMATED_CTX_SAMPLE_SIZE = 100

    def __init__(self, executor, virtual_pinning: bool = True):
        self.executor = executor
        self.plan_executor = PlanExecutor()
        self.virtual_pinning = virtual_pinning


    def build(self, ctxs, operators):

        plan = []

        current_segment = []          # [stage, stage, ...]
        stage_ops_chain = []          # tuple-independent ops to fuse
        next_stage_id = 1
        next_priority_offset = 0

        def emit_stage():
            nonlocal stage_ops_chain, current_segment, next_stage_id, next_priority_offset

            if not stage_ops_chain:
                return

            current_stage = stage_builder(
                tuple(stage_ops_chain),
                next_stage_id,
                priority_offset=next_priority_offset,
            )

            current_segment.append(current_stage)

            next_stage_id += 1
            next_priority_offset += len(stage_ops_chain)
            stage_ops_chain = []

        def flush_segment():
            nonlocal current_segment

            if not current_segment:
                return

            # collect stage_ids in this segment
            stage_ids = [
                item.stage_id
                for item in current_segment
                if hasattr(item, "stage_id")
            ]

            kv = KVMemoryManager.get_instance()
            num_stages = len(stage_ids)
            stage_min_caps = {}
            estimated_ctxs = list(ctxs)

            def estimate_fanout_ctxs(fanout_op, input_ctxs):
                if isinstance(fanout_op, ops.IndexedCartesianProduct):
                    cp_limit = fanout_op.top_k if fanout_op.top_k is not None else len(fanout_op.right_table)
                    approx_cp = ops.CartesianProduct(
                        right_table=fanout_op.right_table[:cp_limit],
                        position=fanout_op.position,
                    )
                    next_ctxs = []
                    for ctx in input_ctxs:
                        next_ctxs.extend(approx_cp(ctx) or [])
                    return next_ctxs

                next_ctxs = []
                for ctx in input_ctxs:
                    next_ctxs.extend(fanout_op(ctx) or [])
                return next_ctxs

            for stage in current_segment:
                sampled_ctxs = estimated_ctxs
                if len(estimated_ctxs) > self.ESTIMATED_CTX_SAMPLE_SIZE:
                    sampled_ctxs = random.sample(
                        estimated_ctxs,
                        self.ESTIMATED_CTX_SAMPLE_SIZE,
                    )
                budgets = [
                    stage.estimate_budget(Task(ctx=ctx, stage_index=0))
                    for ctx in sampled_ctxs
                ]
                # A stage with block operators must be able to admit one whole
                # block, not just one row (10-26 review, finding 2; design
                # note BLOCK_OPERATORS.md §6): add the
                # reservation of a sample block at each block operator.
                budgets.extend(stage.sample_block_budgets(sampled_ctxs))
                if budgets:
                    stage_min_caps[stage.stage_id] = max(budgets)

                if stage.fanout_op is not None:
                    estimated_ctxs = estimate_fanout_ctxs(
                        stage.fanout_op,
                        estimated_ctxs,
                    )

            if num_stages == 1:
                kv.register_stage(
                    stage_ids[0],
                    1.0,
                    min_fraction=1.0,
                    max_fraction=1.0,
                )
            # Start early stages at their minimum admission budget and give the
            # last stage the remaining capacity, since it is usually the
            # bottleneck after fanout.
            # elif num_stages == 2:
            #     fixed_fractions = (0.9, 0.1)
            #     for sid, fraction in zip(stage_ids, fixed_fractions):
            #         kv.register_stage(
            #             sid,
            #             fraction,
            #             min_fraction=fraction,
            #             max_fraction=fraction,
            #         )
            elif num_stages > 1:
                total_capacity = kv.capacity()
                assigned_caps = {
                    sid: stage_min_caps.get(sid, 0)
                    for sid in stage_ids[:-1]
                }
                assigned_caps[stage_ids[-1]] = total_capacity - sum(
                    assigned_caps.values()
                )
                

                for idx, sid in enumerate(stage_ids):
                    assigned_cap = max(kv.bytes_per_token, assigned_caps[sid])
                    protected_min_cap = stage_min_caps.get(sid, 0)
                    initial_fraction = min(1.0, assigned_cap / total_capacity)
                    if idx == num_stages - 1:
                        max_fraction = 1.0
                    else:
                        max_fraction = min(1.0, initial_fraction + 0.5)
                    kv.register_stage(
                        sid,
                        initial_fraction,
                        min_fraction=0.0,
                        max_fraction=max_fraction,
                        min_capacity_bytes=protected_min_cap,
                    )

            plan.append(current_segment)
            current_segment = []

        for op in operators:

            if op.behavior == OpBehavior.TUPLE_INDEPENDENT:
                stage_ops_chain.append(op)
                continue

            # boundary encountered
            emit_stage()

            if op.behavior == OpBehavior.JOIN:  # CP
                if not current_segment:
                    flush_segment()
                    plan.append(op)
                else:
                    current_segment[-1].fanout_op = op

            elif op.behavior == OpBehavior.BLOCKING:
                flush_segment()
                plan.append(op)

            else:
                raise ValueError(f"Unknown op behavior: {op.behavior}")

        # tail flush
        emit_stage()
        flush_segment()

        return plan



    def print_plan(self, plan):
        for i, item in enumerate(plan, start=1):
            # PIPELINE: [pipe, cp, pipe, ...]
            if isinstance(item, list):
                print(f"[{i}] PIPELINE")
                for j, stage in enumerate(item, start=1):
                    op_names = [op.__class__.__name__ for op in stage.operators]
                    fanout_name = (
                        stage.fanout_op.__class__.__name__
                        if stage.fanout_op is not None
                        else None
                    )
                    print(
                        f"  ({j}) STAGE stage_id={stage.stage_id} "
                        f"behavior={stage.behavior.name} ops={op_names} fanout={fanout_name}"
                    )
            elif isinstance(item, ops.BaseOp) and item.behavior == OpBehavior.JOIN:
                print(f"[{i}] JOIN {item.__class__.__name__}")
            else:
                # Blocking op
                print(f"[{i}] BLOCKING {item.__class__.__name__}")


    def parse_ops(self, logical_ops):

        def apply_pin_unpin(ops_list):

            # Reset flags
            for op in ops_list:
                op.pin = False
                op.unpin = False

            if self.virtual_pinning:
                return ops_list

            chain = []

            def finalize_chain(next_behavior):
                nonlocal chain
                if not chain:
                    return

                first = chain[0]

                # Chain feeds CP
                if next_behavior == OpBehavior.JOIN:
                    first.pin = True

                # End of query
                elif next_behavior is None:
                    if len(chain) > 1:
                        last = chain[-1]
                        first.pin = True
                        last.unpin = True

                chain = []

            n = len(ops_list)

            for i, op in enumerate(ops_list):
                next_op = ops_list[i + 1] if i + 1 < n else None
                next_behavior = next_op.behavior if next_op else None

                if op.behavior == OpBehavior.TUPLE_INDEPENDENT:
                    chain.append(op)

                    # boundary detected
                    if next_op is None or next_behavior != OpBehavior.TUPLE_INDEPENDENT:
                        finalize_chain(next_behavior)

                else:
                    chain = []

            for op in ops_list:
                print(f"op: {op}, pin: {op.pin} unpin: {op.unpin}")
                assert not (op.pin and op.unpin), (
                    f"Invalid pin state for {op}: pin and unpin cannot both be True."
                )

            return ops_list

        def configure_block(op, args):
            # The strategy settings of a block operator (BLOCK_OPERATORS.md §4, §4a,
            # §7): what happens to a block after this operator when the next
            # one is also a block operator (`reform`: "cost" by default,
            # "never", "always", or a threshold in [0, 1]), and the token cap
            # on a block formed here (`max_block_tokens`, default 90% of
            # KALYPSO_MAX_MODEL_LEN).
            op.reform_policy = make_policy(args.get("reform"))
            op.max_block_tokens = args.get("max_block_tokens")
            return op

        def refuse_block_with_cascade(args):
            # 10-26 review, finding 4: a cascade used to win over block_size
            # silently. There is no block cascade, so refuse the combination.
            cascade = args.get("cascade", False) or args.get("llm_cascade", False)
            icp_filter = (
                args.get("icp_low_threshold") is not None
                and args.get("icp_high_threshold") is not None
            )
            if args.get("block_size") is not None and (cascade or icp_filter):
                raise ValueError(
                    "block_size can't be combined with a cascade or an ICP filter"
                )

        physical = []

        for idx, node in enumerate(logical_ops):
            name = node["op"]
            args = node.get("args", {})

            if name == OpName.SEM_FILTER:
                refuse_block_with_cascade(args)
                if args.get("cascade", False) or args.get("llm_cascade", False):
                    physical.append(
                        ops.CascadeOperator(
                            instruction=args["prompt"],
                            model_name=args.get("cascade_model"),
                            api_base=args.get("cascade_api_base"),
                            api_port=args.get("cascade_port"),
                            max_tokens=args.get("cascade_max_tokens", 8),
                            low_threshold=args.get("cascade_low_threshold", args.get("low_threshold")),
                            high_threshold=args.get("cascade_high_threshold", args.get("high_threshold")),
                            position=idx,
                        )
                    )
                elif args.get("block_size") is not None:
                    # Block filter: one LLM call per block of rows
                    # (BLOCK_OPERATORS.md; its M1 decisions for
                    # the keys format). It stays TUPLE_INDEPENDENT, so build()
                    # still fuses it into the same stage as the operators
                    # after it. Its output budget is computed per block, so the
                    # query's max_tokens is not passed on.
                    physical.append(configure_block(
                        ops.BlockSemFilter(
                            instruction=args["prompt"],
                            block_size=args["block_size"],
                            position=idx,
                            answer_format=args.get("answer_format", "select"),
                        ),
                        args,
                    ))
                else:
                    # No block_size: Kalypso's per-row filter, unchanged.
                    physical.append(
                        ops.SemFilter(
                            instruction=args["prompt"],
                            max_tokens=args.get("max_tokens", 8),
                            position=idx,
                            # Opt-in baseline options (BLOCK_OPERATORS.md §11);
                            # defaults are Kalypso's filter, unchanged.
                            strict_parse=args.get("strict_parse", False),
                            layout=args.get("layout", "kalypso"),
                        )
                    )

            elif name == OpName.SEM_MAP:
                if args.get("block_size") is not None:
                    # Block map: one call per block, one 'Row <n>: <answer>'
                    # line per live row (BLOCK_OPERATORS.md §1, §8). Its answer
                    # budget per row is fixed per operator
                    # (answer_tokens_per_row), not planned per row.
                    physical.append(configure_block(
                        ops.BlockSemMap(
                            instruction=args["prompt"],
                            block_size=args["block_size"],
                            answer_tokens_per_row=args.get("answer_tokens_per_row"),
                            position=idx,
                        ),
                        args,
                    ))
                else:
                    physical.append(
                        ops.SemMap(
                            instruction=args["prompt"],
                            position=idx,
                            layout=args.get("layout", "kalypso"),
                        )
                    )

            elif name in (OpName.SEM_CLASSIFY):
                physical.append(
                    ops.SemClassify(
                        classes=args['classes'],
                        position=idx
                    )
                )

            elif name == OpName.SEM_AGG:
                physical.append(
                    ops.SemAgg(
                        instruction=args["instruction"],
                        position=idx
                    )
                )

            elif name == OpName.SEM_TOPK:
                physical.append(
                    ops.SemTopK(
                        instruction=args["instruction"],
                        k=args["k"],
                        position=idx
                    )
                )

            elif name == OpName.JOIN:
                refuse_block_with_cascade(args)
                icp = args.get("icp", False)
                icp_oracle_fallback = args.get("icp_oracle_fallback", False)
                right_table = (
                    list(data._data_source(None, args["right_table"], None))
                    if args.get("right_table") is not None
                    else []
                )

                if icp is True:
                    physical.append(
                        ops.IndexedCartesianProduct(
                            right_table=right_table,
                            service_address=args.get(
                                "icp_address",
                                "127.0.0.1",
                            ),
                            service_port=args.get("icp_port", 8000),
                            top_k=args.get("icp_top_k", 5),
                            low_threshold=args.get("icp_low_threshold"),
                            high_threshold=args.get("icp_high_threshold"),
                            cp_id=args.get("icp_cp_id"),
                            position=idx,
                        )
                    )
                else:
                    physical.append(
                        ops.CartesianProduct(
                            right_table=right_table,
                            position=idx
                        )
                    )

                if args.get("cascade", False) or args.get("llm_cascade", False):
                    physical.append(
                        ops.CascadeOperator(
                            instruction=args["instruction"],
                            model_name=args.get("cascade_model"),
                            api_base=args.get("cascade_api_base"),
                            api_port=args.get("cascade_port"),
                            max_tokens=args.get("cascade_max_tokens", 8),
                            low_threshold=args.get("cascade_low_threshold", args.get("low_threshold")),
                            high_threshold=args.get("cascade_high_threshold", args.get("high_threshold")),
                            position=idx,
                        )
                    )
                elif (
                    icp is True
                    and args.get("icp_low_threshold") is not None
                    and args.get("icp_high_threshold") is not None
                ):
                    oracle_instruction = (
                        args.get("icp_oracle_instruction")
                        or args.get("instruction")
                    )
                    if not oracle_instruction:
                        raise ValueError(
                            "ICP join filtering requires instruction or "
                            "icp_oracle_instruction."
                        )
                    physical.append(
                        ops.ICPFilter(
                            instruction=oracle_instruction,
                            low_threshold=args.get("icp_low_threshold"),
                            high_threshold=args.get("icp_high_threshold"),
                            max_tokens=args.get("icp_oracle_max_tokens", 8),
                            position=idx,
                        )
                    )
                elif args.get("block_size") is not None:
                    # 1 x j block join (BLOCK_OPERATORS.md §1, §8): replaces the
                    # per-pair filter after the fanout. The fanout gives the
                    # pairs of each left row one parent_id, and the operator's
                    # group_key makes every block one left row x up to
                    # block_size right rows.
                    physical.append(configure_block(
                        ops.BlockSemJoin(
                            instruction=args["instruction"],
                            block_size=args["block_size"],
                            position=idx,
                        ),
                        args,
                    ))
                else:
                    physical.append(
                        ops.SemFilter(
                            instruction=args["instruction"],
                            position=idx,
                            # The per-pair join filter takes the strict parse
                            # too (BLOCK_OPERATORS.md §11); its layout stays
                            # Kalypso's (the pair's history, contract first).
                            strict_parse=args.get("strict_parse", False),
                        )
                    )

            elif name == OpName.CARTESIAN_PRODUCT:
                icp = args.get("icp", False)
                icp_oracle_fallback = args.get("icp_oracle_fallback", False)
                right_table = (
                    list(data._data_source(None, args["right_table"], None))
                    if args.get("right_table") is not None
                    else []
                )

                if icp is True:
                    physical.append(
                        ops.IndexedCartesianProduct(
                            right_table=right_table,
                            service_address=args.get(
                                "icp_address",
                                "127.0.0.1",
                            ),
                            service_port=args.get("icp_port", 8000),
                            top_k=args.get("icp_top_k", 5),
                            low_threshold=args.get("icp_low_threshold"),
                            high_threshold=args.get("icp_high_threshold"),
                            cp_id=args.get("icp_cp_id"),
                            position=idx,
                        )
                    )
                else:
                    physical.append(
                        ops.CartesianProduct(
                            right_table=right_table,
                            position=idx
                        )
                    )

                if icp_oracle_fallback:
                    oracle_instruction = (
                        args.get("icp_oracle_instruction")
                        or args.get("instruction")
                    )
                    if not oracle_instruction:
                        raise ValueError(
                            "icp_oracle_fallback requires icp_oracle_instruction "
                            "or instruction for a follow-up SemFilter."
                        )
                    physical.append(
                        ops.ICPFilter(
                            instruction=oracle_instruction,
                            low_threshold=args.get("icp_low_threshold"),
                            high_threshold=args.get("icp_high_threshold"),
                            max_tokens=args.get("icp_oracle_max_tokens", 8),
                            position=idx,
                        )
                    )

            elif name == OpName.INDEXED_SEARCH:
                right_table = (
                    list(data._data_source(None, args["right_table"], None))
                    if args.get("right_table") is not None
                    else []
                )
                physical.append(
                    ops.IndexedSearch(
                        right_table=right_table,
                        service_address=args.get(
                            "icp_address",
                            "127.0.0.1",
                        ),
                        service_port=args.get("icp_port", 8000),
                        top_k=args.get("icp_top_k", 5),
                        low_threshold=args.get("icp_low_threshold"),
                        high_threshold=args.get("icp_high_threshold"),
                        cp_id=args.get("icp_cp_id"),
                        position=idx,
                    )
                )

            else:
                raise ValueError(f"Unknown op: {name}")

        apply_pin_unpin(physical)

        return tuple(physical)


    
    async def warmup(self, ctxs, plan):
        if not ctxs:
            return []
        out, _ = await self.plan_executor.execute(ctxs, plan)
        return out

        

    async def execute(self, raw_request, query: Query):
        
        ctxs = list(data._data_source(raw_request, query.data_path, self.executor))
        MapRatioEstimator.instance()
        # block_size "auto" (controller/autobatch.py): resolved from this
        # query's rows before the plan is built. Without "auto" the ops are
        # passed through unchanged.
        logical_ops, auto_decisions = query.ops, []
        if any(node.get("args", {}).get("block_size") == "auto" for node in query.ops):
            manager = KVMemoryManager.get_instance()
            logical_ops, auto_decisions = autobatch.resolve(
                query.ops, ctxs, manager.token_length, default_max_block_tokens(),
                system_tokens=manager.token_length(get_system_prompt()[0]["content"]),
            )
            print(f"[query] auto block sizes: {json.dumps(auto_decisions)}")
        physical_ops = self.parse_ops(logical_ops)
        plan = self.build(ctxs, physical_ops)
        self.print_plan(plan)

        ops.ICPFilter.reset_stats()
        ops.CascadeOperator.reset_stats()
        ops.BlockSemFilter.reset_stats()
        # Per-query measurements (execution/query_stats.py; BLOCK_OPERATORS.md
        #  §9). Set before the plan runs so
        # every scheduler task inherits this query's stats; reset in
        # `finally` so a failed query doesn't leave them in the context.
        stats, stats_token = query_stats.start_query()
        if auto_decisions:
            stats.counters["auto_block_size"] = auto_decisions
        try:
            out, _ = await self.plan_executor.execute(ctxs, plan)
        finally:
            query_stats.end_query(stats_token)
        MapRatioEstimator.instance().reset()
        icp_stats = ops.ICPFilter.get_stats()
        if icp_stats["called"] > 0:
            print(f"[query] ICPFilter stats={icp_stats}")
        block_stats = ops.BlockSemFilter.get_stats()
        if block_stats["requests"] > 0:
            # The same log line as before the per-query stats existed.
            print(f"[query] BlockSemFilter stats={block_stats}")
            stats.counters["BlockSemFilter"] = block_stats
        query_summary = stats.to_dict()
        print(f"[query] stats={json.dumps(query_summary)}")
        # Hand the stats to the HTTP route, which adds them to the response
        # (entrypoints/openai/api_server.py, semantic query route). Request
        # objects carry a per-request `state`; tests pass raw_request=None.
        request_state = getattr(raw_request, "state", None)
        if request_state is not None:
            request_state.kalypso_stats = query_summary
        cascade_stats = ops.CascadeOperator.get_stats()
        if cascade_stats["called"] > 0:
            print(f"[query] CascadeOperator stats={cascade_stats}")
        print(f'len(out){len(out)}')
        return out 
