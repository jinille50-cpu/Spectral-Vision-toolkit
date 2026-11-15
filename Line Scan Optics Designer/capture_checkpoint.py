"""화면 없이(offscreen) 앱을 띄워 탭마다 그림을 저장한다. 한글이 깨지지 않았는지 확인용.

실행: python capture_checkpoint.py
  checkpoint.png  = 첫 화면(광경로 탭),  screenshot.png = 같은 그림(위키용)
  outputs/checkpoint_탭번호.png = 나머지 탭 (조합 탐색을 한 번 돌린 뒤)
"""
import os
import sys
from pathlib import Path

# Qt를 불러오기 전에 정해야 한다. setdefault: 이미 값이 있으면 그대로 둔다
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_QPA_FONTDIR", r"C:\Windows\Fonts")

from app.main_window import OUTPUT_DIR, MainWindow, create_app   # noqa: E402 (환경 변수 뒤에 불러와야 함)

BASE = Path(__file__).resolve().parent


def main():
    app = create_app(sys.argv)
    win = MainWindow(show_dialogs=False)
    win.show()
    OUTPUT_DIR.mkdir(exist_ok=True)
    win.run_search()                       # 결과 표 탭에 탐색 결과가 보이게 (끝나면 결과 표 탭으로 넘어감)
    for i in range(win.tabs.count()):
        win.tabs.setCurrentIndex(i)
        app.processEvents()                # 밀린 화면 그리기를 처리
        for _, _, _, canvas in win.figs:
            canvas.draw()
        app.processEvents()
        path = BASE / "checkpoint.png" if i == 0 else OUTPUT_DIR / f"checkpoint_{i}.png"
        win.grab().save(str(path))         # grab: 창을 그림으로
        if i == 0:
            win.grab().save(str(BASE / "screenshot.png"))
        print("저장:", path)


if __name__ == "__main__":
    main()
