"""Line Scan Optics Designer 실행 파일.  실행: python main.py"""
import sys

from app.main_window import MainWindow, create_app


def main():
    app = create_app(sys.argv)
    win = MainWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":   # 이 파일을 직접 실행했을 때만 (다른 파일에서 import하면 실행 안 됨)
    main()
