# Road Anomaly Detection

Two computer vision models that look at road photos and spot trouble: accidents, fires, fights, snatchings and potholes.

- **A CNN written from scratch in Keras** answers *what happened?* with one label per photo.
- **YOLOv8s, fine-tuned**, answers *where is it?* with a box and a confidence score, and adds potholes as a fifth class.

The models were trained on an augmented benchmark of about 10,000 images, then tested on about 2,000 road photos we collected ourselves in Ankara.

## Results

| Model | Test set | Result |
| --- | --- | --- |
| Custom CNN, 3.6M weights | 645 photos, 4 classes | **90% accuracy**, macro F1 0.89 |
| YOLOv8s, 100 epochs | 213 photos, 5 classes | **0.92 mAP50**, 0.546 mAP50-95 |

The two scores come from different photos and different measures, so they are not a race.

On the photos we collected ourselves, YOLOv8 was the best model and beat the reference baseline by two percentage points in F1. The project started from [this paper](https://doi.org/10.1109/ICMI60790.2024.10585797).

### Where the CNN gets confused

<img src="results/confusion_matrix.png" width="420" alt="CNN confusion matrix on 645 test photos">

It never missed a snatching, but it called 28 of 100 fires accidents.

### YOLOv8 by class

| Class | Precision | Recall | mAP50 |
| --- | ---: | ---: | ---: |
| Fire | 0.987 | 1.000 | 0.995 |
| Accident | 0.910 | 0.916 | 0.950 |
| Fight | 0.881 | 0.922 | 0.921 |
| Snatching | 0.883 | 0.767 | 0.870 |
| Pothole | 0.872 | 0.733 | 0.865 |

Potholes and snatchings have the lowest recall: about one in four is missed.

## What's here

```text
notebooks/cnn_classifier.ipynb    Loading, augmentation, stratified k-fold, training, MLflow logging
notebooks/yolov8_detector.ipynb   Data split, training and validation, written for Google Colab with a GPU
results/                          CNN confusion matrix, training curves and per-class report
report.pdf                        The course report
```

The numbers above come from the notebooks and the saved test results. Table 5 in the report has two typing mistakes: the CNN's F1 on fights is 0.99 (155 photos), and its overall accuracy is 0.90.

## Running it

1. Download the [Road Anomaly Detection dataset](https://data.mendeley.com/datasets/8chk8vdn2z/1) by Sarfaraz Natha (CC BY 4.0). It is not included here.
2. For the CNN, put its four-class image folders in `data/classification/train_and_validation_images` and `data/classification/test_images`, start an MLflow server on port 8026, and open the notebook from the repository root.
3. For YOLOv8, upload the labelled images to Google Drive and adjust the paths at the top of the notebook.

## Team

A three-person project for CS 484, Introduction to Computer Vision, at Bilkent University (Fall 2024). I designed, trained and evaluated the CNN, and worked on YOLOv8 with the team: Ömer Amir Akdağ and Öykü Karavelioğlu.

The YOLOv8 notebook is based on [deepakat002/yolov8](https://github.com/deepakat002/yolov8).
