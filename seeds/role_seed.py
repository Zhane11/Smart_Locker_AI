from app.extensions import db
from app.models import Role


def seed_roles():
    roles = [
        "ADMIN",
        "USER"
    ]

    for role_name in roles:

        role = Role.query.filter_by(
            role_name=role_name
        ).first()

        if not role:
            db.session.add(
                Role(
                    role_name=role_name
                )
            )

    db.session.commit()