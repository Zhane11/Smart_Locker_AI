import os

# Load .env TRƯỚC khi import app — đảm bảo env vars có sẵn khi các module
# đọc chúng ở import time.
from dotenv import load_dotenv
load_dotenv()

# Đánh dấu debug mode qua env — create_app() dùng để quyết định có start
# CameraService/RecognitionWorker hay không. Trong debug, Werkzeug tạo 2 process
# (parent reloader + child worker), chỉ child mới được start để tránh conflict.
os.environ["FLASK_DEBUG"] = "1"

from app import create_app

app = create_app()

if __name__ == "__main__":
    app.run(debug=True) 