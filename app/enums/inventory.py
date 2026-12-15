from enum import Enum


class InventorySource(str, Enum):
    CATALOG = "CATALOG"
    USER_INPUT = "USER_INPUT"


class InventoryStatus(str, Enum):

    PENDING = "PENDING"

    RECEIVED = "RECEIVED"

    CANCELLED = "CANCELLED"