import json
import queue
import threading


class LiveEventManager:
    def __init__(self):
        self._clients = set()
        self._lock = threading.Lock()

    def publish(self, payload):
        message = json.dumps(payload)
        with self._lock:
            clients = tuple(self._clients)
        for client in clients:
            try:
                client.put_nowait(message)
            except queue.Full:
                pass

    def subscribe(self):
        client = queue.Queue(maxsize=100)
        with self._lock:
            self._clients.add(client)
        try:
            while True:
                try:
                    message = client.get(timeout=15)
                    yield f"data: {message}\n\n"
                except queue.Empty:
                    yield ": keep-alive\n\n"
        finally:
            with self._lock:
                self._clients.discard(client)


live_events = LiveEventManager()
