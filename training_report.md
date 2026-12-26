# Training report

## Dataset
HERIDAL, in the modified PASCAL VOC version by Pasi Pyrrö ([Zenodo 5662351](https://zenodo.org/records/5662351)), licence CC BY 3.0.
Its large photos of hills and forests with very small people match the search and rescue task. No other dataset was used.

## Training
- Model: YOLOv8s, 1 class (person), starting from COCO pretrained weights
- Where: Google Colab, Tesla T4
- 30 epochs, batch 16, image size 640, AdamW (chosen automatically), 0.89 hours
- 5,926 training tiles (3,235 empty), 1,882 validation tiles (1,009 empty)
- On validation tiles, best.pt: mAP@50 0.912, recall 0.851, precision 0.837

![Training graphs](results.png)
![Precision and recall curve](PR_curve.png)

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

## Missed people
| Crop | Likely reason |
|---|---|
| ![miss_1](errors/miss_1.jpg) | Sitting on a bench in dark clothes, close to another person |
| ![miss_2](errors/miss_2.jpg) | Body not distinct, with a bench and other people beside them |
| ![miss_3](errors/miss_3.jpg) | Among pale rocks in washed-out light, partly blending in |
| ![miss_4](errors/miss_4.jpg) | TODO |
| ![miss_5](errors/miss_5.jpg) | TODO |
| ![miss_6](errors/miss_6.jpg) | TODO |
| ![miss_7](errors/miss_7.jpg) | Crouched on snow, speckled clothing, unusual shape |
| ![miss_8](errors/miss_8.jpg) | Mostly hidden under a tree |
| ![miss_9](errors/miss_9.jpg) | Sitting in a tight group, bodies overlap |
| ![miss_10](errors/miss_10.jpg) | Lying beside another person. A box was predicted here (false_9) but probably overlapped the label by less than 50% |

## False alarms
These are the 10 most confident detections that did not match a label.

| Crop | Likely reason |
|---|---|
| ![false_1](errors/false_1.jpg) | Object on a marked court. Compact, high contrast with a dark centre, may resemble a head seen from above |
| ![false_2](errors/false_2.jpg) | Appears to be a person on snow, probably unlabelled or poor box overlap |
| ![false_3](errors/false_3.jpg) | Appears to be a person in a green vest |
| ![false_4](errors/false_4.jpg) | Appears to be a person in dark clothes on grass |
| ![false_5](errors/false_5.jpg) | Appears to be a person in bright green |
| ![false_6](errors/false_6.jpg) | Appears to be a person in purple lying on pavement |
| ![false_7](errors/false_7.jpg) | TODO |
| ![false_8](errors/false_8.jpg) | TODO |
| ![false_9](errors/false_9.jpg) | Same person as miss_10: detected, but the box fit counted it as wrong |
| ![false_10](errors/false_10.jpg) | Appears to be a small child in pink |

Several of these appear to be real people, so measured precision may understate true precision. Figures use the original dataset labels, unchanged.

## New photos
| Photo and source | People there | Found | False alarms | What worked or failed |
|---|---|---|---|---|
| TODO | | | | |
| TODO | | | | |
| TODO | | | | |
| TODO | | | | |
| TODO | | | | |

## Limitations
- The split is random by photo, so similar shots from one flight could be in both train and test.
- Trained and tested on HERIDAL only.
- On a close-up, security-camera style image the box covered only part of the person, probably because people there are far larger than in training.
