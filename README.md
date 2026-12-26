# Search and rescue person detection
YOLOv8s fine-tuned to find very small people in drone photos.

**Live link:** TODO  
**Demo video:** TODO

## Setup
    pip install -r requirements.txt
    python app.py        # http://localhost:7860

API: `curl -F "file=@photo.jpg" "http://localhost:7860/predict?conf=0.15"`

Training and evaluation steps are in run.md.

## Dataset
HERIDAL, in the modified PASCAL VOC version by Pasi Pyrrö ([Zenodo 5662351](https://zenodo.org/records/5662351)), licence CC BY 3.0.
Its large photos of hills and forests with very small people match the search and rescue task. No other dataset was used.

## Small object method
Shrinking a large photo to 640 pixels leaves each person only a few pixels wide. We therefore:

- split the full photos first (70/20/10, random, seed 42): 760 train, 217 validation, 109 test;
- cut train and validation photos into 640x640 tiles with 128 pixels of overlap, keeping every tile with a person and a sample of empty tiles;
- run sliced inference (SAHI) with the same tiles and overlap, then merge duplicate boxes (NMS, intersection over smaller area 0.5).

## Results on the test set (109 full photos, IoU 0.5)
| Method | mAP@50 |
|---|---|
| Full image resized to 640 | 0.005 |
| SAHI tiles | **0.909** |

Both rows use the same tile-trained model, so this compares inference methods.

| Confidence | Recall (tiles) | Precision (tiles) | Recall (full image) | Precision (full image) |
|---|---|---|---|---|
| 0.05 | 93.9% | 52.5% | 2.4% | 10.2% |
| 0.10 | 93.7% | 62.1% | 1.3% | 9.4% |
| **0.15** | **93.4%** | **68.2%** | 0.5% | 4.9% |
| 0.25 | 92.6% | 75.5% | 0.3% | 3.6% |
| 0.40 | 91.3% | 84.0% | 0.0% | 0.0% |
| 0.50 | 89.4% | 87.8% | 0.0% | 0.0% |

**Threshold for a real rescue: 0.15**, chosen on the validation set (recall 90.0%, precision 64.3%).
Missing a person is worse than checking an extra crop. Going to 0.25 on validation gains 7 points of precision but loses 1 point of recall.

Time per large photo with tiles: 0.74 s on a Colab T4 GPU. On a laptop: TODO.

## Error analysis and new photos
training_report

## Live Link
https://huggingface.co/spaces/Piyush07787/Search-and-Rescue-Person-Detection-from-Drone-Photoss
## Limitations
- The split is random by photo, so similar shots from one flight could be in both train and test.
- Trained and tested on HERIDAL only.
- On a close-up, security-camera style image the box covered only part of the person, probably because people there are far larger than in training.
