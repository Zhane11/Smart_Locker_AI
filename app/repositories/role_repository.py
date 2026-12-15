from app.models import Role


class RoleRepository:

    @staticmethod
    def get_by_name(role_name):

        return Role.query.filter_by(
            role_name=role_name
        ).first()

    @staticmethod
    def get_all():

        return Role.query.order_by(
            Role.id
        ).all()