from __future__ import annotations

from typing import Any, AsyncIterator
from unittest.mock import AsyncMock, patch

import pytest

from app.kafka_io import (
    TOPIC_ALERTS,
    TOPIC_CONTROL,
    TOPIC_PROCESSED,
    BackpressureQueue,
    KafkaBridge,
)


@pytest.mark.asyncio
async def test_backpressure_drops_oldest_when_full() -> None:
    q = BackpressureQueue(maxsize=2)
    await q.put("a")
    await q.put("b")
    await q.put("c")
    assert q.dropped_frames_total == 1
    assert q.qsize == 2
    first = await q.get()
    assert first == "b"
    q.task_done()


def test_backpressure_rejects_invalid_maxsize() -> None:
    with pytest.raises(ValueError):
        BackpressureQueue(maxsize=0)


class _AsyncConsumer:
    def __init__(self, messages: list[Any] | None = None) -> None:
        self._messages = list(messages or [])
        self.start = AsyncMock()
        self.stop = AsyncMock()

    def __aiter__(self) -> AsyncIterator[Any]:
        async def _gen() -> AsyncIterator[Any]:
            for msg in self._messages:
                yield msg

        return _gen()


@pytest.mark.asyncio
async def test_kafka_bridge_start_stop_publish_and_handler() -> None:
    producer = AsyncMock()
    consumer = _AsyncConsumer()

    with (
        patch("app.kafka_io.AIOKafkaProducer", return_value=producer),
        patch("app.kafka_io.AIOKafkaConsumer", return_value=consumer),
    ):
        bridge = KafkaBridge(bootstrap_servers="localhost:9092", group_id="test")
        await bridge.start()
        producer.start.assert_awaited()
        consumer.start.assert_awaited()

        await bridge.publish_control({"cmd": "x"}, key="k1")
        producer.send_and_wait.assert_awaited_with(TOPIC_CONTROL, {"cmd": "x"}, key="k1")

        await bridge.publish_processed({"p": 1}, key="k2")
        producer.send_and_wait.assert_awaited_with(TOPIC_PROCESSED, {"p": 1}, key="k2")

        await bridge.publish_alert({"a": 1}, key="k3")
        producer.send_and_wait.assert_awaited_with(TOPIC_ALERTS, {"a": 1}, key="k3")

        handled: list[dict[str, Any]] = []

        async def handler(item: dict[str, Any]) -> None:
            handled.append(item)
            bridge._running = False

        await bridge.control_queue.put({"ok": True})
        await bridge.control_queue.put("not-a-dict")
        await bridge.run_control_handler(handler)
        assert handled == [{"ok": True}]

        await bridge.stop()
        consumer.stop.assert_awaited()
        producer.stop.assert_awaited()


@pytest.mark.asyncio
async def test_publish_requires_started_producer() -> None:
    bridge = KafkaBridge(bootstrap_servers="localhost:9092")
    with pytest.raises(RuntimeError, match="not started"):
        await bridge.publish_control({})
    with pytest.raises(RuntimeError, match="not started"):
        await bridge.publish_processed({})
    with pytest.raises(RuntimeError, match="not started"):
        await bridge.publish_alert({})


@pytest.mark.asyncio
async def test_control_handler_swallows_handler_errors() -> None:
    bridge = KafkaBridge(bootstrap_servers="localhost:9092")
    bridge._running = True

    async def boom(_: dict[str, Any]) -> None:
        bridge._running = False
        raise RuntimeError("handler failed")

    await bridge.control_queue.put({"x": 1})
    await bridge.run_control_handler(boom)


@pytest.mark.asyncio
async def test_consume_control_loop_puts_messages() -> None:
    class _Msg:
        def __init__(self, value: Any) -> None:
            self.value = value

    bridge = KafkaBridge(bootstrap_servers="localhost:9092")
    bridge._running = True
    bridge._consumer = _AsyncConsumer([_Msg({"hello": 1})])

    await bridge._consume_control_loop()
    item = await bridge.control_queue.get()
    assert item == {"hello": 1}
