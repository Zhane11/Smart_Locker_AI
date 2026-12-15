from app import create_app

from seeds.role_seed import seed_roles
from seeds.user_seed import seed_admin
from seeds.locker_seed import seed_locker
from seeds.catalog_seed import seed_catalog

app = create_app()

with app.app_context():

    seed_roles()

    seed_admin()

    seed_locker()

    seed_catalog()

    print("Seed completed!")