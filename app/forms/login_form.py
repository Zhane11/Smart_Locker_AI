from flask_wtf import FlaskForm
from wtforms import StringField, PasswordField, BooleanField, SubmitField
from wtforms.validators import DataRequired


class LoginForm(FlaskForm):

    username = StringField(
        "Tên đăng nhập",
        validators=[DataRequired()]
    )

    password = PasswordField(
        "Mật khẩu",
        validators=[DataRequired()]
    )

    remember = BooleanField("Ghi nhớ đăng nhập")

    submit = SubmitField("Đăng nhập")