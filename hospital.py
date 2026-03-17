"""
FootFlow - Hospital People Counting System (v2)
================================================
核心修正：
  [Crash] 攝影機初始化失敗改為重試，不再直接 break
  [Crash] X11/視窗初始化加防護，程式不因顯示問題崩潰
  [邏輯]  三狀態機 (OUTSIDE→LARGE_ONLY→IN_SMALL) 取代雙旗標
          → 正確處理 Small ⊂ Large 的情境
          → 同一個人可多次 IN/OUT（狀態機重置）
          → 2 秒冷卻防偵測抖動造成重複計數
  [穩定]  threading.Lock 保護所有共享變數
  [穩定]  Track 定期清理防記憶體洩漏
  [穩定]  Track ID 回收問題：以 (id, born_frame) 為唯一鍵
  [安全]  InfluxDB 憑證改為環境變數
  [功能]  CSV 每分鐘寫入快照（新增 In/Out 欄位）
  [功能]  InfluxDB 每 60 秒心跳寫入（Grafana 不斷線）
  [功能]  新增 GET /status  POST /reset API

保留原功能：
  - 雙 ROI 鍵盤調整 (wasd / [] / 方向鍵 / Tab)
  - 錄影 (R 鍵) + Queue 緩衝執行緒
  - FastAPI /start /stop
  - Docker 部署
"""

import cv2
import numpy as np
import json
import os
import threading
import logging
import datetime
import time
import csv
import queue
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

from ultralytics import YOLO
from fastapi import FastAPI
from fastapi.responses import JSONResponse
import uvicorn
from influxdb_client import InfluxDBClient, Point
from influxdb_client.client.write_api import ASYNCHRONOUS
from logging.handlers import RotatingFileHandler

# Docker 執行時 stdin 連接到終端機，cv2.waitKey 會把終端機輸入誤讀成按鍵。
# 重導向到 /dev/null，讓 waitKey 只接收 X11 視窗事件。
import sys, os as _os
try:
    sys.stdin = open(_os.devnull, 'r')
except Exception:
    pass

# ─────────────────────────────────────────────
#  路徑配置
# ─────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
LOG_FILE    = os.path.join(BASE_DIR, "hospital.log")
CONFIG_FILE = os.path.join(BASE_DIR, "roi_config.json")
CSV_FILE    = os.path.join(BASE_DIR, "hospital_flow_report.csv")
RECORD_DIR  = os.path.join(BASE_DIR, "recordings")
MODEL_PATH  = os.path.join(BASE_DIR, "yolov8n.pt")

log_handler = RotatingFileHandler(LOG_FILE, maxBytes=5*1024*1024, backupCount=2)
logging.basicConfig(
    level=logging.INFO,
    handlers=[log_handler, logging.StreamHandler()],
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)

# ─────────────────────────────────────────────
#  InfluxDB（憑證全從環境變數讀）
# ─────────────────────────────────────────────
DB_URL    = os.environ.get("INFLUX_URL",    "http://localhost:8086")
DB_TOKEN  = os.environ.get("INFLUX_TOKEN",  "")
DB_ORG    = os.environ.get("INFLUX_ORG",    "my-org")
DB_BUCKET = os.environ.get("INFLUX_BUCKET", "hospital_flow")

_influx_ok = bool(DB_TOKEN)
write_api  = None
if _influx_ok:
    try:
        _db_client = InfluxDBClient(url=DB_URL, token=DB_TOKEN, org=DB_ORG)
        write_api  = _db_client.write_api(write_options=ASYNCHRONOUS)
        log.info(f"InfluxDB 連接：{DB_URL}")
    except Exception as e:
        log.error(f"InfluxDB 初始化失敗：{e}")
        _influx_ok = False
else:
    log.warning("INFLUX_TOKEN 未設定 -> InfluxDB 停用（純本地模式）")

# ─────────────────────────────────────────────
#  共享狀態 + Lock
# ─────────────────────────────────────────────
_lock      = threading.Lock()
is_active  = False
count_in   = 0
count_out  = 0
reset_flag = False

# ─────────────────────────────────────────────
#  ROI 設定（單一 ROI）
# ─────────────────────────────────────────────
def load_roi() -> list:
    default = [[200, 100, 220, 260]]
    if os.path.exists(CONFIG_FILE):
        try:
            with open(CONFIG_FILE) as f:
                data = json.load(f)
            if isinstance(data, list) and len(data) >= 1:
                return [data[0]]   # 只取第一個，相容舊的雙 ROI 設定檔
        except Exception as e:
            log.warning(f"ROI 讀取失敗，使用預設：{e}")
    return default

def save_roi(roi: list):
    try:
        with open(CONFIG_FILE, "w") as f:
            json.dump(roi, f)
    except Exception as e:
        log.error(f"ROI 儲存失敗：{e}")

roi_list = load_roi()

# ─────────────────────────────────────────────
#  兩狀態機（單一 ROI：進入=IN，離開=OUT）
# ─────────────────────────────────────────────
class Zone(Enum):
    OUTSIDE = 0   # 不在 ROI 內
    INSIDE  = 1   # 在 ROI 內（腳踝中心 + 80% 覆蓋）

EVENT_COOLDOWN = 2.0   # 秒：同一 ID 兩次計數的最短間隔

@dataclass
class TrackState:
    zone: Zone              = Zone.OUTSIDE
    last_in_time:  float    = 0.0   # IN 事件的冷卻計時（防止 IN 重複觸發）
    last_out_time: float    = 0.0   # OUT 事件的冷卻計時（防止 OUT 重複觸發，與 IN 獨立）
    last_seen: float        = field(default_factory=time.time)
    born_frame: int         = 0


def zone_transition(state: TrackState, in_roi: bool) -> Optional[str]:
    """
    依據偵測結果更新狀態機，回傳 "IN" / "OUT" / None。
      OUTSIDE → INSIDE : IN
      INSIDE  → OUTSIDE: OUT
    IN 與 OUT 各有獨立冷卻計時器，進來之後馬上出去也能正確計 OUT。
    """
    new_zone   = Zone.INSIDE if in_roi else Zone.OUTSIDE
    old_zone   = state.zone
    state.zone = new_zone

    now   = time.time()
    event = None

    if old_zone == Zone.OUTSIDE and new_zone == Zone.INSIDE:
        if (now - state.last_in_time) >= EVENT_COOLDOWN:
            event = "IN"
            state.last_in_time = now

    elif old_zone == Zone.INSIDE and new_zone == Zone.OUTSIDE:
        if (now - state.last_out_time) >= EVENT_COOLDOWN:
            event = "OUT"
            state.last_out_time = now

    return event


# ─────────────────────────────────────────────
#  Track 管理（解決 ByteTrack ID 回收問題）
# ─────────────────────────────────────────────
track_registry: dict = {}   # (tid, born_frame) -> TrackState
id_born: dict        = {}   # tid -> born_frame
TRACK_TTL = 30              # 秒

def get_track_state(tid: int, frame_no: int) -> TrackState:
    if tid not in id_born:
        id_born[tid] = frame_no
    key = (tid, id_born[tid])
    if key not in track_registry:
        track_registry[key] = TrackState(born_frame=frame_no)
    return track_registry[key]

def purge_old_tracks():
    cutoff = time.time() - TRACK_TTL
    stale  = [k for k, v in track_registry.items() if v.last_seen < cutoff]
    for k in stale:
        id_born.pop(k[0], None)
        del track_registry[k]
    if stale:
        log.debug(f"清除 {len(stale)} 個過期 track")

# ─────────────────────────────────────────────
#  ROI 進入判斷
#  條件：腳踝中心點在 ROI 內 AND 全身面積 >= 80% 在 ROI 內（兩者都要）
#  Small 優先：呼叫端若 in_small=True，就不再判斷 in_large
# ─────────────────────────────────────────────
def is_in_roi(box: np.ndarray, roi: list, coverage_thresh: float = 0.8) -> bool:
    """
    同時滿足以下兩個條件才回傳 True：
      1. 腳踝中心點（bounding box 底部中心）在 ROI 矩形內
      2. bounding box 與 ROI 的交集面積 >= coverage_thresh（預設 80%）
    """
    bx1, by1, bx2, by2 = box
    rx,  ry,  rw,  rh  = roi

    # 條件一：腳踝中心點
    fx, fy = (bx1 + bx2) / 2, by2
    ankle_in = (rx <= fx <= rx + rw) and (ry <= fy <= ry + rh)
    if not ankle_in:
        return False   # 腳踝不在就直接排除，不用算面積

    # 條件二：全身覆蓋率 >= 80%
    ix1 = max(bx1, rx);  iy1 = max(by1, ry)
    ix2 = min(bx2, rx + rw); iy2 = min(by2, ry + rh)
    if ix2 <= ix1 or iy2 <= iy1:
        return False
    inter    = (ix2 - ix1) * (iy2 - iy1)
    box_area = max((bx2 - bx1) * (by2 - by1), 1)
    return (inter / box_area) >= coverage_thresh

# ─────────────────────────────────────────────
#  CSV 每分鐘快照
# ─────────────────────────────────────────────
_csv_last_minute = ""

def maybe_write_csv():
    global _csv_last_minute
    now_str = datetime.datetime.now().strftime("%H:%M")
    if now_str == _csv_last_minute:
        return
    _csv_last_minute = now_str
    with _lock:
        ci, co = count_in, count_out
    try:
        new_file = not os.path.exists(CSV_FILE)
        with open(CSV_FILE, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if new_file:
                w.writerow(["Time", "Total_Inside", "In", "Out"])
            w.writerow([now_str, ci - co, ci, co])
    except Exception as e:
        log.error(f"CSV 寫入失敗：{e}")

# ─────────────────────────────────────────────
#  InfluxDB 寫入（含心跳）
# ─────────────────────────────────────────────
_last_total_written = -1
_last_heartbeat     = 0.0
HEARTBEAT_SEC       = 60

def maybe_write_influx():
    global _last_total_written, _last_heartbeat
    if not _influx_ok:
        return
    with _lock:
        ci, co = count_in, count_out
    total = ci - co
    now   = time.time()
    if total != _last_total_written or (now - _last_heartbeat) >= HEARTBEAT_SEC:
        try:
            p = Point("people_flow").field("in", ci).field("out", co).field("inside", total)
            write_api.write(bucket=DB_BUCKET, record=p)
            _last_total_written = total
            _last_heartbeat     = now
        except Exception as e:
            log.error(f"InfluxDB 寫入失敗：{e}")

# ─────────────────────────────────────────────
#  錄影執行緒
# ─────────────────────────────────────────────
is_recording = False
video_queue  = queue.Queue(maxsize=128)

def video_writer_thread(path: str, fourcc, fps: float, size: tuple):
    out = cv2.VideoWriter(path, fourcc, fps, size)
    log.info(f"錄影開始：{path}")
    while True:
        if not is_recording and video_queue.empty():
            break
        try:
            frm = video_queue.get(timeout=0.2)
            out.write(frm)
        except queue.Empty:
            continue
    out.release()
    log.info("錄影執行緒結束")

# ─────────────────────────────────────────────
#  FastAPI
# ─────────────────────────────────────────────
app = FastAPI(title="FootFlow API")

@app.post("/start")
async def api_start():
    global is_active, reset_flag
    with _lock:
        is_active  = True
        reset_flag = True
    log.info("API /start")
    return {"status": "started"}

@app.post("/stop")
async def api_stop():
    global is_active
    with _lock:
        is_active = False
    log.info("API /stop")
    return {"status": "stopped"}

@app.post("/reset")
async def api_reset():
    global reset_flag
    with _lock:
        reset_flag = True
    log.info("API /reset")
    return {"status": "reset queued"}

@app.get("/status")
async def api_status():
    with _lock:
        ci, co, active = count_in, count_out, is_active
    return JSONResponse({"is_active": active, "count_in": ci, "count_out": co, "inside": ci - co})

# ─────────────────────────────────────────────
#  攝影機初始化（帶重試）
# ─────────────────────────────────────────────
def open_camera(index: int = 0, retries: int = 10, delay: float = 1.0) -> cv2.VideoCapture:
    """
    Docker 重啟後攝影機裝置可能還沒就緒，重試多次。
    """
    for attempt in range(1, retries + 1):
        cap = cv2.VideoCapture(index)
        if cap.isOpened():
            ok, _ = cap.read()
            if ok:
                log.info(f"攝影機就緒（第 {attempt} 次嘗試）")
                return cap
            cap.release()
        log.warning(f"攝影機未就緒，{delay}s 後重試（{attempt}/{retries}）")
        time.sleep(delay)
    raise RuntimeError("無法開啟攝影機，已達重試上限")

# ─────────────────────────────────────────────
#  主推理迴圈
# ─────────────────────────────────────────────
def main_inference_loop():
    global is_active, count_in, count_out
    global is_recording, roi_list, reset_flag
    global track_registry, id_born

    # X11 暖機：Docker 重啟後顯示伺服器可能還沒就緒，
    # 嘗試建立視窗確認連線，最多等 15 秒。
    WIN = "FootFlow Monitor"
    x11_ready = False
    for _x11_try in range(15):
        try:
            cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
            cv2.waitKey(1)
            x11_ready = True
            log.info(f"X11 視窗就緒（第 {_x11_try+1} 次嘗試）")
            break
        except cv2.error:
            log.warning(f"X11 尚未就緒，1s 後重試（{_x11_try+1}/15）...")
            time.sleep(1.0)

    if not x11_ready:
        log.error("X11 連線失敗，無法開啟視窗，退出")
        return

    # Qt 啟動時會把字型警告等雜訊塞進事件佇列，
    # 連續呼叫 waitKey 把佇列完全清空，避免後續誤觸按鍵
    for _ in range(20):
        cv2.waitKey(1)
    log.info("Qt 事件佇列已清空")

    camera = open_camera(0)
    camera.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    log.info(f"載入模型：{MODEL_PATH}")
    model = YOLO(MODEL_PATH)
    model(np.zeros((480, 640, 3), dtype=np.uint8), verbose=False)
    log.info("YOLOv8 預熱完成")

    fourcc    = cv2.VideoWriter_fourcc(*"mp4v")
    frame_no    = 0
    purge_cnt   = 0
    cam_fail    = 0
    imshow_fail = 0   # 連續 imshow 失敗計數
    os.makedirs(RECORD_DIR, exist_ok=True)

    startup_time = time.time()   # 記錄啟動時間，用來忽略啟動初期的 Qt 雜訊按鍵

    while True:
      try:
        frame_no += 1

        # 重設
        with _lock:
            do_reset = reset_flag
            if do_reset:
                reset_flag = False
        if do_reset:
            track_registry.clear()
            id_born.clear()
            with _lock:
                count_in = count_out = 0
            log.info("計數重設完成")

        # 讀幀
        success, frame = camera.read()
        if not success:
            cam_fail += 1
            log.warning(f"讀幀失敗（連續 {cam_fail}）")
            time.sleep(0.3)
            if cam_fail >= 20:
                log.warning("嘗試重新連接攝影機...")
                camera.release()
                try:
                    camera    = open_camera(0, retries=5, delay=1.0)
                    cam_fail  = 0
                except RuntimeError:
                    log.error("[EXIT] 攝影機重連失敗")
                    break
            continue
        cam_fail = 0
        display  = frame.copy()

        # AI 推理
        with _lock:
            active = is_active

        if active:
            results    = model.track(frame, persist=True, classes=[0],
                                     tracker="bytetrack.yaml", conf=0.35, verbose=False)
            boxes_data = results[0].boxes
            if boxes_data is not None and boxes_data.id is not None:
                boxes = boxes_data.xyxy.cpu().numpy()
                tids  = boxes_data.id.int().cpu().tolist()
                confs = boxes_data.conf.cpu().numpy()

                for i, (box, tid) in enumerate(zip(boxes, tids)):
                    bx1, by1, bx2, by2 = map(int, box)
                    state = get_track_state(tid, frame_no)
                    state.last_seen = time.time()

                    in_roi = is_in_roi(box, roi_list[0])
                    event  = zone_transition(state, in_roi)

                    if event == "IN":
                        with _lock:
                            count_in += 1
                        log.info(f"ID {tid}: IN  total_in={count_in}")
                    elif event == "OUT":
                        with _lock:
                            count_out += 1
                        log.info(f"ID {tid}: OUT total_out={count_out}")

                    # 計算進入 ROI 的覆蓋率（顯示用）
                    rx, ry, rw, rh = roi_list[0]
                    ix1 = max(bx1, rx);  iy1 = max(by1, ry)
                    ix2 = min(bx2, rx+rw); iy2 = min(by2, ry+rh)
                    pct = 0
                    if ix2 > ix1 and iy2 > iy1:
                        pct = int((ix2-ix1)*(iy2-iy1)/max((bx2-bx1)*(by2-by1),1)*100)

                    c = (0, 255, 0) if state.zone == Zone.INSIDE else (150, 150, 150)
                    cv2.rectangle(display, (bx1, by1), (bx2, by2), c, 2)
                    cv2.putText(display, f"ID:{tid} {confs[i]:.2f}",
                                (bx1, by1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255,255,0), 1)
                    cv2.putText(display, f"{pct}%",
                                (bx1+3, by2-5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, c, 1)

            purge_cnt += 1
            if purge_cnt >= 150:
                purge_old_tracks()
                purge_cnt = 0
        else:
            cv2.putText(display, "STANDBY  POST /start to begin",
                        (80, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 60, 220), 2)

        # ROI（單一）
        roi = roi_list[0]
        cv2.rectangle(display, (roi[0], roi[1]),
                      (roi[0]+roi[2], roi[1]+roi[3]), (0, 255, 0), 2)
        cv2.putText(display, "ROI", (roi[0]+4, roi[1]+15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

        # 看板
        with _lock:
            ci, co = count_in, count_out
        ov = display.copy()
        cv2.rectangle(ov, (0,0), (240,46), (15,15,15), -1)
        display = cv2.addWeighted(display, 0.35, ov, 0.65, 0)
        cv2.putText(display, f"In:{ci}  Out:{co}  Inside:{ci-co}",
                    (8, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0,255,255), 2)

        if is_recording:
            cv2.circle(display, (620, 22), 8, (0,0,255), -1)
            try:
                video_queue.put_nowait(display.copy())
            except queue.Full:
                pass

        maybe_write_influx()
        maybe_write_csv()

        try:
            cv2.imshow(WIN, display)
            imshow_fail = 0
        except cv2.error as e:
            imshow_fail += 1
            log.warning(f"imshow 失敗（{imshow_fail}）：{e}")
            time.sleep(0.5)
            if imshow_fail >= 10:
                log.error("[EXIT] imshow 連續失敗 10 次")
                break
            continue

        key = cv2.waitKey(1) & 0xFF
        roi_changed = False

        # 啟動後 5 秒內忽略所有按鍵，防止 Qt 字型警告產生的雜訊事件誤觸
        if time.time() - startup_time < 2.0:
            if key != 255:
                log.warning(f"[WARMUP] 忽略雜訊按鍵 key={key} elapsed={time.time()-startup_time:.2f}s")
            continue

        if   key == ord('q'):
            log.info(f"[EXIT] Q 鍵觸發，key={key}, frame={frame_no}, elapsed={time.time()-startup_time:.1f}s")
            break
        elif key == ord('w'): roi_list[0][1] -= 5;  roi_changed = True
        elif key == ord('s'): roi_list[0][1] += 5;  roi_changed = True
        elif key == ord('a'): roi_list[0][0] -= 5;  roi_changed = True
        elif key == ord('d'): roi_list[0][0] += 5;  roi_changed = True
        elif key == ord('['):
            roi_list[0][2] = max(20, roi_list[0][2]-10)
            roi_list[0][3] = max(20, roi_list[0][3]-10)
            roi_changed = True
        elif key == ord(']'):
            roi_list[0][2] += 10; roi_list[0][3] += 10
            roi_changed = True
        elif key == 82: roi_list[0][3] = max(20, roi_list[0][3]-5); roi_changed = True
        elif key == 84: roi_list[0][3] += 5; roi_changed = True
        elif key == 81: roi_list[0][2] = max(20, roi_list[0][2]-5); roi_changed = True
        elif key == 83: roi_list[0][2] += 5; roi_changed = True
        elif key == ord('r'):
            is_recording = not is_recording
            if is_recording:
                try:
                    ts   = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
                    path = os.path.join(RECORD_DIR, f"rec_{ts}.mp4")
                    while not video_queue.empty(): video_queue.get()
                    threading.Thread(target=video_writer_thread,
                                     args=(path, fourcc, 20.0, (640,480)),
                                     daemon=True).start()
                except Exception as e:
                    log.error(f"錄影啟動失敗：{e}")
                    is_recording = False
            else:
                log.info("錄影停止")

        if roi_changed:
            save_roi(roi_list)

      except Exception as e:
        import traceback
        log.error(f"[EXCEPTION] 主迴圈例外：{e}")
        log.error(traceback.format_exc())
        break

    camera.release()
    cv2.destroyAllWindows()
    log.info("程式結束")


if __name__ == "__main__":
    threading.Thread(
        target=lambda: uvicorn.run(app, host="0.0.0.0", port=8000, log_level="warning"),
        daemon=True,
    ).start()
    log.info("FastAPI 啟動  http://0.0.0.0:8000")
    log.info("端點: POST /start  POST /stop  POST /reset  GET /status")
    main_inference_loop()