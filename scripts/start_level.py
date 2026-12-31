#!/Users/minazuki/.venvs/main/bin/python3
"""Drive Game Over / level-select / Dave dialogue until an active lawn is up; save clean ref frame."""
import cv2, json, sys, time
from pathlib import Path
sys.path.insert(0, "/Users/minazuki/.pvz_agent/scripts")
import play_day as pd
from pvz_agent.calibration import profile_geometry
from pvz_agent.transport.shm_reader import ShmReader
from pvz_agent.transport.tcp_client import TcpClient
from pvz_agent.vision.screen_classifier import ScreenClassifier

out = sys.argv[1]
prof = sys.argv[2] if len(sys.argv) > 2 else "~/.pvz_agent/profiles/night_7slot_calibrated.json"
cfg = json.loads(Path(prof).expanduser().read_text())
_, lawn, centers = profile_geometry(cfg)
clf = ScreenClassifier(lang="zh_CN")
with ShmReader() as shm, TcpClient() as tcp:
    tcp.ping()
    for i in range(40):
        fr = shm.read(copy=True)
        txt = " ".join(t.text for t in clf.ocr(fr.bgr))
        cur = pd.detect_cursor(fr.bgr, lawn, centers)
        print(i, cur, txt[:60], flush=True)
        if ("1.0x" in txt or ".0x" in txt) and "继续" not in txt and "游戏结束" not in txt and cur is not None:
            time.sleep(0.5)
            fr = shm.read(copy=True)
            cur = pd.detect_cursor(fr.bgr, lawn, centers)
            img_a = fr.bgr.copy()
            tcp.pulse(["dpad_down"], hold_ms=50, after_ms=150)
            time.sleep(0.05)
            img_b = shm.read(copy=True).bgr.copy()
            if cur is not None:
                cx, cy = centers[cur]
                cw, ch = int(lawn.calibration.cell_width), int(lawn.calibration.cell_height)
                y0, y1 = max(0, cy-ch//2-20), min(720, cy+ch//2+10)
                x0, x1 = max(0, cx-cw//2-10), min(1280, cx+cw//2+10)
                img_a[y0:y1, x0:x1] = img_b[y0:y1, x0:x1]
            cv2.imwrite(out, img_a)
            print("READY", flush=True)
            sys.exit(0)
        if "开始游戏" in txt and "泳池" in txt:
            tcp.pulse(["square"], hold_ms=120, after_ms=2500)
        elif "游戏结束" in txt:
            tcp.pulse(["cross"], hold_ms=100, after_ms=3000)
        elif "载入" in txt:
            time.sleep(1.0)
        else:
            tcp.pulse(["cross"], hold_ms=100, after_ms=800)
        time.sleep(0.15)
sys.exit(1)
