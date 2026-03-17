# 1. 使用 slim 版本作為基礎，減少原始映像檔大小
FROM python:3.12-slim

# 2. 設定環境變數，防止 python 產生 pyc 檔案且讓 log 即時輸出
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# 3. 安裝 OpenCV 視窗所需的底層庫 (針對 Linux 邊緣端優化)
# 這裡保留了 GUI 必要的庫，以便你能使用 cv2.imshow
RUN apt-get update && apt-get install -y \
  libglib2.0-0 \
  libgl1 \
  libqt5gui5 \
  libqt5core5a \
  libqt5widgets5 \
  && rm -rf /var/lib/apt/lists/*

# 4. 設定工作目錄
WORKDIR /app

# 5. 複製並安裝套件，使用 --no-cache-dir 節省空間
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# 6. 複製程式碼與模型檔案
COPY . .

# 7. 暴露 FastAPI 的通訊埠
EXPOSE 8000

# 8. 啟動指令 (如果你有 X11 轉發需求，啟動時需額外參數)
CMD ["python", "hospital.py"]