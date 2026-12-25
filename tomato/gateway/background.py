"""Work that must not hold up a response: started, tracked, never awaited by
the request that started it."""
import asyncio

_tasks: set[asyncio.Task] = set()


def run_in_background(coroutine) -> None:
    """Start a task without awaiting it. The set keeps a reference so the task
    is not garbage-collected before it finishes."""
    task = asyncio.create_task(coroutine)
    _tasks.add(task)
    task.add_done_callback(_tasks.discard)


async def drain() -> None:
    """Wait for in-flight background work (used at shutdown and in tests)."""
    if _tasks:
        await asyncio.gather(*list(_tasks), return_exceptions=True)
