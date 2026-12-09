"""Shared asyncio coordination helpers."""

import asyncio
from collections.abc import Coroutine
from contextlib import suppress
from typing import Any


async def race_with_stop[T](
    coro: Coroutine[Any, Any, T],
    stop_event: asyncio.Event,
    max_wait_s: float | None,
) -> tuple[bool, T | None]:
    """Run a coroutine until completion, stop_event, or max_wait_s elapses."""
    if stop_event.is_set() or (max_wait_s is not None and max_wait_s <= 0):
        coro.close()
        return False, None

    target_task = asyncio.create_task(coro)
    stop_task = asyncio.create_task(stop_event.wait())
    try:
        done, pending = await asyncio.wait(
            {target_task, stop_task},
            timeout=max_wait_s,
            return_when=asyncio.FIRST_COMPLETED,
        )
        for task in pending:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task

        if target_task in done and not target_task.cancelled():
            return True, target_task.result()
        return False, None
    except BaseException:
        target_task.cancel()
        stop_task.cancel()
        raise
