from app.models import User
from app.extensions import db

class UserRepository:
    
    @staticmethod
    def get_all():
        return User.query.all()
    
    @staticmethod
    def get_by_username(username):

        return User.query.filter_by(
            username=username
        ).first()

    @staticmethod
    def get_by_user_code(user_code):
        return User.query.filter_by(user_code=user_code).first()

    @staticmethod
    def get_by_id(user_id):

        return User.query.get(user_id)
    
    @staticmethod
    def delete(user):   

        db.session.delete(user)
        db.session.commit()
    
    @staticmethod
    def create(user):
        db.session.add(user)
        db.session.commit()
        return user
    
    @staticmethod
    def get_all_can_receive():

        return User.query.filter(
            User.is_active == True
        ).order_by(
            User.full_name
        ).all()