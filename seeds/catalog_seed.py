from app.services.shared_stock_service import SharedStockService


def seed_catalog():
    """Danh mục đồ của ngăn dùng chung: 5 món model YOLO khay nhận diện được."""
    SharedStockService.ensure_default_items()
