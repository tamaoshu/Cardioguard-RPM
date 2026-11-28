

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Awaitable, Callable
from typing import Any, Final

from aiokafka import AIOKafkaConsumer, AIOKafkaProducer

logger = logging.getLogger(__name__)

TOPIC_CONTROL: Final[str] = "telemetry.control" 
TOPIC_PROCESSED: Final[str] = "telemetry.processed" 
TOPIC_ALERTS: Final[str] = "telemetry.alerts" 
DEFAULT_QUEUE_SIZE: Final[int] = 200 

class BackpressureQueue:
    

    def __init__(self, maxsize: int = DEFAULT_QUEUE_SIZE) -> None:
        if maxsize < 1:
            raise ValueError(f"maxsize must be >= 1, got {maxsize}")
        self._queue: asyncio.Queue[Any] = asyncio.Queue(maxsize=maxsize)
        self._maxsize = maxsize
        self.dropped_frames_total: int = 0

    @property
    def qsize(self) -> int:
        
        return self._queue.qsize()

    async def put(self, item: Any) -> None:
        
        if self._queue.full():
            try:
                _ = self._queue.get_nowait()
                self._queue.task_done()
                self.dropped_frames_total += 1
                logger.warning(
                    "backpressure_dropped_frames_total=%d",
                    self.dropped_frames_total,
                )
            except asyncio.QueueEmpty:
                pass
        await self._queue.put(item)

    async def get(self) -> Any:
        
        return await self._queue.get()

    def task_done(self) -> None:
        
        self._queue.task_done()

class KafkaBridge:
    

    def __init__(
        self,
        bootstrap_servers: str,
        group_id: str = "ai-dsp-service",
    ) -> None:
        self.bootstrap_servers = bootstrap_servers
        self.group_id = group_id
        self._producer: AIOKafkaProducer | None = None
        self._consumer: AIOKafkaConsumer | None = None
        self.control_queue = BackpressureQueue()
        self._control_task: asyncio.Task[None] | None = None
        self._running = False

    async def start(self) -> None:
        
        self._producer = AIOKafkaProducer(
            bootstrap_servers=self.bootstrap_servers,
            value_serializer=lambda v: json.dumps(v).encode("utf-8"),
            key_serializer=lambda k: k.encode("utf-8") if k is not None else None,
            acks="all",
        )
        self._consumer = AIOKafkaConsumer(
            TOPIC_CONTROL,
            bootstrap_servers=self.bootstrap_servers,
            group_id=self.group_id,
            enable_auto_commit=True,
            auto_offset_reset="latest",
            value_deserializer=lambda v: json.loads(v.decode("utf-8")),
        )
        await self._producer.start()
        await self._consumer.start()
        self._running = True
        self._control_task = asyncio.create_task(self._consume_control_loop())
        logger.info("Kafka bridge started (bootstrap=%s)", self.bootstrap_servers)

    async def stop(self) -> None:
        
        self._running = False
        if self._control_task is not None:
            self._control_task.cancel()
            try:
                await self._control_task
            except asyncio.CancelledError:
                pass
            self._control_task = None
        if self._consumer is not None:
            await self._consumer.stop()
            self._consumer = None
        if self._producer is not None:
            await self._producer.stop()
            self._producer = None
        logger.info("Kafka bridge stopped")

    async def _consume_control_loop(self) -> None:
        assert self._consumer is not None
        try:
            async for msg in self._consumer:
                if not self._running:
                    break
                await self.control_queue.put(msg.value)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Control consumer crashed")

    async def publish_control(self, payload: dict[str, Any], key: str | None = None) -> None:
        
        if self._producer is None:
            raise RuntimeError("Kafka producer is not started")
        await self._producer.send_and_wait(TOPIC_CONTROL, payload, key=key)

    async def publish_processed(
        self, payload: dict[str, Any], key: str | None = None
    ) -> None:
        
        if self._producer is None:
            raise RuntimeError("Kafka producer is not started")
        await self._producer.send_and_wait(TOPIC_PROCESSED, payload, key=key)

    async def publish_alert(self, payload: dict[str, Any], key: str | None = None) -> None:
        
        if self._producer is None:
            raise RuntimeError("Kafka producer is not started")
        await self._producer.send_and_wait(TOPIC_ALERTS, payload, key=key)

    async def run_control_handler(
        self,
        handler: Callable[[dict[str, Any]], Awaitable[None]],
    ) -> None:
        
        while self._running:
            item = await self.control_queue.get()
            try:
                if isinstance(item, dict):
                    await handler(item)
                else:
                    logger.warning("Ignoring non-dict control payload: %r", type(item))
            except Exception:
                logger.exception("Control handler failed")
            finally:
                self.control_queue.task_done()
