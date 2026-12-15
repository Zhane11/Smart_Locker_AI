from flask import (
    Blueprint,
    render_template,
    redirect,
    url_for,
    flash
)

from flask_login import current_user

from app.forms.login_form import LoginForm
from app.services.auth_service import AuthService

auth = Blueprint(
    "auth",
    __name__,
    url_prefix="/auth"
)


@auth.route("/login", methods=["GET", "POST"])
def login():

    if current_user.is_authenticated:
        return redirect(AuthService.home_redirect(current_user))

    form = LoginForm()

    if form.validate_on_submit():

        success, message = AuthService.login(
            username=form.username.data,
            password=form.password.data,
            remember=form.remember.data
        )

        flash(message)

        if success:
            return redirect(AuthService.home_redirect(current_user))

    return render_template(
        "auth/login.html",
        form=form
    )


@auth.route("/logout")
def logout():

    AuthService.logout()

    flash("Đã đăng xuất.")

    return redirect(url_for("auth.login"))