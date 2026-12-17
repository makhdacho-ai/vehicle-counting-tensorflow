#!/usr/bin/python
# -*- coding: utf-8 -*-
# ----------------------------------------------
# --- Author         : Ahmet Ozlu
# --- Mail           : ahmetozlu93@gmail.com
# --- Date           : 31st December 2017 - new year eve :)
# ----------------------------------------------

from utils.color_recognition_module import color_histogram_feature_extraction
from utils.color_recognition_module import knn_classifier
from utils.image_utils import crop_image
from pathlib import Path

MODULE_DIR = Path(__file__).resolve().parent
TRAINING_DATA = MODULE_DIR / 'training.data'
TEST_DATA = MODULE_DIR / 'test.data'


def color_recognition(crop_img):
    if crop_img is None or getattr(crop_img, 'size', 0) == 0:
        return 'n.a.'

    crop_img = crop_image.crop_center(crop_img, 50, 50)
    if crop_img is None or crop_img.size == 0:
        return 'n.a.'

    color_histogram_feature_extraction.color_histogram_of_test_image(
        crop_img, output_path=TEST_DATA)
    prediction = knn_classifier.main(str(TRAINING_DATA), str(TEST_DATA))

    return prediction
