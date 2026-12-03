import json
import threading
from collections import deque
from typing import Callable, Deque, Dict, List, Optional

try:
    import redis
except ImportError:
    redis = None


class HospitalStateBroker:
    """
    Central state store & event broker for the Digital Twin.
    Uses Redis when available and falls back gracefully to a thread-safe in-memory store.
    """

    def __init__(self, redis_url: str = "redis://localhost:6379/0", max_events: int = 200):
        self._lock = threading.Lock()
        self._latest_state: Dict = {}
        self._recent_events: Deque[dict] = deque(maxlen=max_events)
        self._subscribers: List[Callable[[dict], None]] = []
        self._redis_client = None

        if redis is not None:
            try:
                client = redis.from_url(redis_url, socket_connect_timeout=0.5)
                client.ping()
                self._redis_client = client
            except Exception:
                self._redis_client = None

    @property
    def backend_mode(self) -> str:
        return "redis" if self._redis_client is not None else "in-memory"

    def publish_event(self, event: dict) -> None:
        """Updates latest hospital state and broadcasts the event to listeners."""
        with self._lock:
            self._latest_state = event.get("occupancy", self._latest_state)
            self._recent_events.append(event)

        if self._redis_client is not None:
            try:
                self._redis_client.set("hospital:latest_state", json.dumps(self._latest_state))
                self._redis_client.publish("hospital:events", json.dumps(event))
            except Exception:
                pass

        for callback in list(self._subscribers):
            try:
                callback(event)
            except Exception:
                pass

    def get_latest_state(self) -> dict:
        if self._redis_client is not None:
            try:
                raw = self._redis_client.get("hospital:latest_state")
                if raw:
                    return json.loads(raw)
            except Exception:
                pass
        with self._lock:
            return dict(self._latest_state)

    def get_recent_events(self, limit: int = 50) -> List[dict]:
        with self._lock:
            return list(self._recent_events)[-limit:]

    def subscribe(self, callback: Callable[[dict], None]) -> None:
        self._subscribers.append(callback)

    def unsubscribe(self, callback: Callable[[dict], None]) -> None:
        if callback in self._subscribers:
            self._subscribers.remove(callback)