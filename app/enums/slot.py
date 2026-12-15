from enum import Enum


class SlotMode(str, Enum):
    USER = "USER"
    ADMIN = "ADMIN"


class SlotStatus(str, Enum):
    EMPTY = "EMPTY"
    OCCUPIED = "OCCUPIED"


class PhysicalStatus(str, Enum):
    ONLINE = "ONLINE"
    OFFLINE = "OFFLINE"
    ERROR = "ERROR"