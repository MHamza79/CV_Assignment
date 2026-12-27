Small Object Detection with YOLOv8 (AI 375, Assignment 2)
M. Hamza, F2023376048

DATASET
VisDrone2019-DET (https://github.com/VisDrone/VisDrone-Dataset), downloaded via Ultralytics VisDrone.yaml.
split  images  objects  small_pct  removed_objects
train    6471   335147       60.9             8058
  val     548    37182       69.0             1577
 test    1610    73973       68.0             1129

PREPROCESSING
Converted to YOLO format, ignored regions skipped, classes mapped to COCO IDs
(pedestrian+people=person, car+van=car, motor=motorcycle, bicycle, bus, truck),
tricycle and awning-tricycle removed.

ENVIRONMENT
Python 3.13.18, Tesla T4. Libraries: see requirements.txt

TRAINING
yolov8s.pt, imgsz 960, batch 8, epochs 30, SGD, lr0 0.01, lrf 0.01
Random seed: 42 (small run-to-run differences can remain on GPU)

REPRODUCE
1. pip install -r requirements.txt
2. Open the notebook on a GPU machine and run all cells.
3. Demo: python demo.py --weights best.pt --source 0
