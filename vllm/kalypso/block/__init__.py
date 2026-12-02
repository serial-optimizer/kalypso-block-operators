"""Block semantic operators for Kalypso.

A block operator evaluates many rows in one LLM call and returns one validated
answer per row (filter, map) or a list of matching pairs (join).  The package is
self-contained: it only needs an LLM client (``llm.py``) and, inside the
server, Kalypso's KV memory manager for admission.  See ``BLOCKS.md`` at the
repository root for the design.
"""

from .core import Block, Row, Trace  # noqa: F401
from .config import BlockConfig, OpSpec  # noqa: F401
