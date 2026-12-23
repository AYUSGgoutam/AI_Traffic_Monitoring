# AI Traffic Monitoring

Track cars, motorcycles, buses and trucks with YOLO11n, ByteTrack and OpenCV.

## Run from PowerShell

```powershell
python -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt
.\venv\Scripts\python.exe main.py
```

The first run needs internet access to download yolo11n.pt unless you already have the weights in the project folder.

Choose 1 for the default webcam or 2 for a file in videos/. Enter the filename when prompted. The app records the annotated video to output/. Press Q in the video window to stop and finalize the MP4.

The total counts distinct tracking IDs. A vehicle that leaves and returns may receive another ID.
