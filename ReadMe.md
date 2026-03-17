 # 專案功能
## ROI控制
- **A、S、D、W**: 上下左右
- **{、}**: 縮放
- **⬆⬇⬅⮕**: 操控寬、高的大小
- **Tab**: 切換ROI
## 人流數據
- **In**: Large ROI->Small ROI
- **Out**: Small ROI->Large ROI
- **Total**: In-Out
## ROI數據
- **物件相似度**(物件框右上角)
- **進入ROI的範圍**(物件框左下角)
## 其他功能
- **錄影功能**(按*R*鍵開始與結束)
# 開啟指令
- 重建: **$sudo docker build -t hospital-footflow-pro .**
- 清空映像檔: **$sudo docker image prune -f**
- 清空記憶體: **$sudo docker system prune -f**
- 啟動: **$sudo docker compose up**
- 有修改hospital.py後啟動: **$sudo docker compose up --build**
- 允許X11啟動: **$xhost +**
# 辨識參數
- **腳板中心**
- **進入ROI的範圍比例達80%**