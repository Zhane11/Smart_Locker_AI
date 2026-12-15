import queue
import threading
from datetime import datetime


class EventType:
    """
    Các loại event trong hệ thống.

    Các event của ESP32 (DOOR_OPENED, DOOR_CLOSED, SLOT_OPEN_ACK, ESP32_ONLINE,
    ESP32_OFFLINE) khai báo trong app.services.esp32_service.Esp32Event.
    Không lặp ở đây để tránh 2 nguồn sự thật.
    """
    FACE_RECOGNIZED = "FACE_RECOGNIZED"
    FACE_UNKNOWN = "FACE_UNKNOWN"
    FACE_DETECTED = "FACE_DETECTED"
    FACE_SPOOF = "FACE_SPOOF"
    NO_FACE = "NO_FACE"


class Event:
    """Một event trong hệ thống."""

    def __init__(self, event_type, data=None):
        self.type = event_type
        self.data = data or {}
        self.timestamp = datetime.now()

    def __repr__(self):
        return f"<Event {self.type} at {self.timestamp:%H:%M:%S}>"


class EventBus:
    """
    Trung tâm điều phối event giữa các thread.
    Dùng pattern publish/subscribe.

    Cách dùng:
        bus = EventBus()
        bus.subscribe(EventType.FACE_RECOGNIZED, my_handler)
        bus.publish(Event(EventType.FACE_RECOGNIZED, {"user_id": 1}))
    """

    _instance = None
    _lock = threading.Lock()
    QUEUE_MAX = 500

    def __new__(cls):
        """Singleton — chỉ có 1 EventBus trong toàn app."""
        with cls._lock:
            if cls._instance is None:
                cls._instance = super().__new__(cls)
                cls._instance._initialized = False
            return cls._instance

    def __init__(self):
        if self._initialized:
            return
        self._initialized = True

        # Dict: event_type → list of callback functions
        self._subscribers = {}
        self._sub_lock = threading.Lock()

        # Queue cho events cần xử lý tuần tự (VD: ghi log DB). Có giới hạn:
        # worker nhận diện phát 2 event/giây suốt ngày, nếu không ai lấy ra
        # thì queue không giới hạn sẽ ăn dần bộ nhớ của kiosk chạy 24/7.
        self._event_queue = queue.Queue(maxsize=EventBus.QUEUE_MAX)

        # Event mới nhất theo từng type (để Flask route đọc trạng thái)
        self._latest = {}
        self._latest_lock = threading.Lock()

    def subscribe(self, event_type, callback):
        """
        Đăng ký callback cho 1 loại event.
        Callback sẽ được gọi trên thread của publisher.
        """
        with self._sub_lock:
            if event_type not in self._subscribers:
                self._subscribers[event_type] = []
            self._subscribers[event_type].append(callback)

    def unsubscribe(self, event_type, callback):
        """Hủy đăng ký callback."""
        with self._sub_lock:
            if event_type in self._subscribers:
                self._subscribers[event_type].remove(callback)

    def publish(self, event):
        """
        Phát 1 event — gọi tất cả subscriber đã đăng ký.
        Đồng thời lưu vào latest để Flask đọc trạng thái.
        """
        # Lưu event mới nhất
        with self._latest_lock:
            self._latest[event.type] = event

        # Gọi callbacks
        with self._sub_lock:
            callbacks = self._subscribers.get(event.type, []).copy()

        for callback in callbacks:
            try:
                callback(event)
            except Exception as e:
                print(f"[EventBus] Lỗi khi xử lý {event.type}: {e}")

        # Đẩy vào queue (cho worker xử lý async nếu cần); đầy thì bỏ event cũ nhất
        while True:
            try:
                self._event_queue.put_nowait(event)
                break
            except queue.Full:
                try:
                    self._event_queue.get_nowait()
                except queue.Empty:
                    pass

    def get_latest(self, event_type):
        """Lấy event mới nhất theo type. Dùng cho Flask route kiểm tra trạng thái."""
        with self._latest_lock:
            return self._latest.get(event_type)

    def get_from_queue(self, timeout=0.1):
        """Lấy event từ queue (blocking). Dùng cho worker thread."""
        try:
            return self._event_queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def clear_latest(self, event_type):
        """Xóa event mới nhất (reset trạng thái)."""
        with self._latest_lock:
            self._latest.pop(event_type, None)