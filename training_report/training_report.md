# Training report: search and rescue person detection

## 1. Dataset
HERIDAL, modified PASCAL VOC version by Pasi Pyrrö (Zenodo record 5662351), licence CC BY 3.0. Large photos of hills and forests with very small people, which matches the task. No other dataset was used.

Full photos were split first (70/20/10, random, seed 42): 760 train, 217 validation, 109 test.

## 2. Model and training
YOLOv8s with one class (person), starting from COCO pretrained weights. Trained on a Google Colab Tesla T4: 30 epochs, batch 16, image size 640, AdamW, 0.89 hours. Training tiles: 5,926 (3,235 empty). Validation tiles: 1,882 (1,009 empty).

On validation tiles, best.pt reached mAP@50 0.912, recall 0.851 and precision 0.837.

![Training curves, replotted from the training log](training_curves.png)

## 3. Small object method
Shrinking a large photo to 640 pixels leaves each person only a few pixels wide. Photos were cut into 640x640 tiles with 128 pixels of overlap. At test time SAHI runs the model on each tile and merges duplicate boxes (NMS, intersection over smaller area 0.5).

| Method (test set) | mAP@50 |
|---|---|
| Full image resized to 640 | 0.005 |
| SAHI tiles | 0.909 |

Both rows use the same tile-trained model, so this compares inference methods.

## 4. Test results and threshold
109 full photos, IoU 0.5.

| Confidence | Recall | Precision |
|---|---|---|
| 0.05 | 93.9% | 52.5% |
| 0.10 | 93.7% | 62.1% |
| 0.15 | 93.4% | 68.2% |
| 0.25 | 92.6% | 75.5% |
| 0.40 | 91.3% | 84.0% |
| 0.50 | 89.4% | 87.8% |

![Recall and precision by threshold](threshold_curve.png)

**Chosen threshold: 0.15**, picked on the validation set (recall 90.0%, precision 64.3%). Missing a person is worse than checking an extra crop. Time per photo with tiles: 0.74 s on a T4 GPU.

## 5. Missed people
| Crop | Likely reason |
|---|---|
| ![miss_1](report_images/miss_1.jpg) | **miss_1.** Sitting on a bench in dark clothes, close to another person |
| ![miss_2](report_images/miss_2.jpg) | **miss_2.** Body not distinct, with a bench and other people beside them |
| ![miss_3](report_images/miss_3.jpg) | **miss_3.** Among pale rocks in washed-out light, partly blending in |
| ![miss_7](report_images/miss_7.jpg) | **miss_7.** Crouched on snow, speckled clothing, unusual shape |
| ![miss_8](report_images/miss_8.jpg) | **miss_8.** Mostly hidden under a tree |
| ![miss_9](report_images/miss_9.jpg) | **miss_9.** Sitting in a tight group, bodies overlap |
| ![miss_10](report_images/miss_10.jpg) | **miss_10.** Lying beside another person. A box was predicted here (false_9) but probably overlapped the label by less than 50% |

Crops miss_4 to miss_6 are not yet included.

## 6. False alarms
These come from the most confident detections that matched no label.

| Crop | Likely reason |
|---|---|
| ![false_1](report_images/false_1.jpg) | **false_1.** Object on a court. Compact, high contrast with a dark centre, may resemble a head from above |
| ![false_2](report_images/false_2.jpg) | **false_2.** Appears to be a person on snow, probably unlabelled or poor box overlap |
| ![false_3](report_images/false_3.jpg) | **false_3.** Appears to be a person in a green vest |
| ![false_4](report_images/false_4.jpg) | **false_4.** Appears to be a person in dark clothes on grass |
| ![false_5](report_images/false_5.jpg) | **false_5.** Appears to be a person in bright green |
| ![false_6](report_images/false_6.jpg) | **false_6.** Appears to be a person in purple lying on pavement |
| ![false_9](report_images/false_9.jpg) | **false_9.** Same person as miss_10: detected, but the box fit counted it as wrong |
| ![false_10](report_images/false_10.jpg) | **false_10.** Appears to be a small child in pink |

Crops false_7 and false_8 are not yet included. Most of these appear to be real people, so measured precision may understate true precision. Figures use the original labels, unchanged.

## 7. New photos
Not yet completed.

## 8. Limitations
- The split is random by photo, so similar shots from one flight could be in both train and test.
- Trained and tested on HERIDAL only.
