from flask import Flask, render_template, request, session

from config import Config
from core.auth import get_csrf_token, get_current_user, is_verified_admin
from core.database import close_db, init_db
from core.datasets import format_file_size
from routes.admin_routes import admin_bp
from routes.analysis_routes import analysis_bp
from routes.auth_routes import auth_bp
from routes.dashboard_routes import dashboard_bp
from routes.dataset_routes import dataset_bp
from routes.ml_routes import ml_bp
from routes.report_routes import report_bp


def create_app() -> Flask:
    app = Flask(__name__)
    app.config.from_object(Config)

    app.teardown_appcontext(close_db)

    with app.app_context():
        init_db()

    app.register_blueprint(auth_bp)
    app.register_blueprint(admin_bp)
    app.register_blueprint(dashboard_bp)
    app.register_blueprint(dataset_bp)
    app.register_blueprint(analysis_bp)
    app.register_blueprint(ml_bp)
    app.register_blueprint(report_bp)

    app.jinja_env.filters["filesize"] = format_file_size

    @app.context_processor
    def inject_globals():
        user = get_current_user()
        admin_shell = bool(
            user
            and is_verified_admin(user)
            and session.get("portal") == "admin"
            and request.blueprint == "admin"
            and request.endpoint != "admin.login"
        )
        return {
            "current_user": user,
            "csrf_token": get_csrf_token,
            "admin_shell": admin_shell,
        }

    @app.errorhandler(403)
    def forbidden(error):
        return render_template("errors/403.html"), 403

    @app.errorhandler(404)
    def not_found(error):
        return render_template("errors/404.html"), 404

    @app.errorhandler(413)
    def payload_too_large(error):
        return render_template("errors/413.html"), 413

    @app.errorhandler(500)
    def internal_error(error):
        return render_template("errors/500.html"), 500

    return app


app = create_app()

if __name__ == "__main__":
    app.run(debug=False)
