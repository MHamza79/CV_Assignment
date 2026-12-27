"""Real-time detection demo. Records an annotated video with FPS.
   python demo.py --weights best.pt --source 0            (webcam)
   python demo.py --weights best.pt --source traffic.mp4  (video or stream URL)
Press q to stop early."""
import argparse, time
import cv2
from ultralytics import YOLO

ap = argparse.ArgumentParser()
ap.add_argument('--weights', default='best.pt')
ap.add_argument('--source', default='0')
ap.add_argument('--seconds', type=float, default=18)
ap.add_argument('--imgsz', type=int, default=640, help='use 960 on a GPU for more small objects')
ap.add_argument('--conf', type=float, default=0.25)
ap.add_argument('--out', default='demo_video.mp4')
a = ap.parse_args()

model = YOLO(a.weights)
cap = cv2.VideoCapture(int(a.source) if a.source.isdigit() else a.source)
ok, frame = cap.read()
if not ok:
    raise SystemExit('Cannot open source')
model.predict(frame, imgsz=a.imgsz, verbose=False)   # warm-up

OUT_FPS = 20
h, w = frame.shape[:2]
writer = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*'mp4v'), OUT_FPS, (w, h))
start = prev = time.time()
written, fps = 0, 0.0
while ok and time.time() - start < a.seconds:
    r = model.predict(frame, imgsz=a.imgsz, conf=a.conf, classes=[0, 1, 2, 3, 5, 7], verbose=False)[0]
    img = r.plot(line_width=2, font_size=0.5)
    now = time.time()
    inst, prev = 1 / max(now - prev, 1e-6), now
    fps = inst if fps == 0 else 0.9 * fps + 0.1 * inst
    cv2.putText(img, f'FPS: {fps:.1f}  Objects: {len(r.boxes)}', (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
    # repeat frames as needed so the saved video plays at real speed
    while written < int((now - start) * OUT_FPS):
        writer.write(img)
        written += 1
    cv2.imshow('YOLOv8 demo', img)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
    ok, frame = cap.read()
    # for video files, skip frames that a live stream would have passed
    if not a.source.isdigit() and '://' not in a.source:
        src_fps = cap.get(cv2.CAP_PROP_FPS) or 30
        while ok and cap.get(cv2.CAP_PROP_POS_FRAMES) < (time.time() - start) * src_fps:
            ok, frame = cap.read()

cap.release()
writer.release()
cv2.destroyAllWindows()
print('Saved', a.out, f'({written / OUT_FPS:.1f} s)')
