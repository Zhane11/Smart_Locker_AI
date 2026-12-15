from sqlalchemy import func

from app.extensions import db


class LiveUpdateRepository:

    @staticmethod
    def table_marks(models):
        """(số dòng, id lớn nhất, updated_at mới nhất) của từng bảng.

        Ba con số này đổi khi có dòng mới, dòng bị xoá hoặc dòng bị sửa
        (BaseModel tự đặt updated_at mỗi lần UPDATE qua ORM). Gộp vào MỘT câu
        SELECT để trang quản trị hỏi mỗi 2 giây vẫn nhẹ cho Pi.
        """
        columns = []
        for model in models:
            columns.append(
                db.session.query(func.count(model.id)).scalar_subquery())
            columns.append(
                db.session.query(func.max(model.id)).scalar_subquery())
            columns.append(
                db.session.query(func.max(model.updated_at)).scalar_subquery())
        return list(db.session.query(*columns).one())
