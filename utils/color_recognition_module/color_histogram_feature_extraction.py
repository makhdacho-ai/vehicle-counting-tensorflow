#!/usr/bin/python
# -*- coding: utf-8 -*-
# ----------------------------------------------
# --- Author         : Ahmet Ozlu
# --- Mail           : ahmetozlu93@gmail.com
# --- Date           : 31st December 2017 - new year eve :)
# ----------------------------------------------

from PIL import Image
import os
import cv2
import numpy as np
from utils.color_recognition_module import knn_classifier as knn_classifier
MODULE_DIR = os.path.dirname(os.path.abspath(__file__))


def color_histogram_of_test_image(test_src_image, output_path=None):

    # load the image
    image = test_src_image

    if image is None or image.size == 0:
        return ''

    chans = cv2.split(image)
    colors = ('b', 'g', 'r')
    features = []
    feature_data = ''
    counter = 0
    for (chan, color) in zip(chans, colors):
        counter = counter + 1

        hist = cv2.calcHist([chan], [0], None, [256], [0, 256])
        features.extend(hist)

        # find the peak pixel values for R, G, and B
        elem = np.argmax(hist)

        if counter == 1:
            blue = str(elem)
        elif counter == 2:
            green = str(elem)
        elif counter == 3:
            red = str(elem)
            feature_data = red + ',' + green + ',' + blue
    if output_path is None:
        output_path = os.path.join(MODULE_DIR, 'test.data')
    with open(output_path, 'w', encoding='utf-8') as myfile:
        myfile.write(feature_data)
    return feature_data


def color_histogram_of_training_image(img_name, output_path=None):

    # detect image color by using image file name to label training data
    img_name = str(img_name)
    img_name_lower = img_name.lower()
    if 'red' in img_name_lower:
        data_source = 'red'
    elif 'yellow' in img_name_lower:
        data_source = 'yellow'
    elif 'green' in img_name_lower:
        data_source = 'green'
    elif 'orange' in img_name_lower:
        data_source = 'orange'
    elif 'white' in img_name_lower:
        data_source = 'white'
    elif 'black' in img_name_lower:
        data_source = 'black'
    elif 'blue' in img_name_lower:
        data_source = 'blue'
    elif 'violet' in img_name_lower:
        data_source = 'violet'
    else:
        raise ValueError('Unknown color in training image name: {}'.format(
            img_name))

    # load the image
    image = cv2.imread(img_name)
    if image is None:
        raise ValueError('Could not read training image: {}'.format(img_name))

    chans = cv2.split(image)
    colors = ('b', 'g', 'r')
    features = []
    feature_data = ''
    counter = 0
    for (chan, color) in zip(chans, colors):
        counter = counter + 1

        hist = cv2.calcHist([chan], [0], None, [256], [0, 256])
        features.extend(hist)

        # find the peak pixel values for R, G, and B
        elem = np.argmax(hist)

        if counter == 1:
            blue = str(elem)
        elif counter == 2:
            green = str(elem)
        elif counter == 3:
            red = str(elem)
            feature_data = red + ',' + green + ',' + blue

    if output_path is None:
        output_path = os.path.join(MODULE_DIR, 'training.data')
    with open(output_path, 'a', encoding='utf-8') as myfile:
        myfile.write(feature_data + ',' + data_source + '\n')


def training():

    # red color training images
    dataset_dir = os.path.join(MODULE_DIR, 'training_dataset')
    training_data_path = os.path.join(MODULE_DIR, 'training.data')
    with open(training_data_path, 'w', encoding='utf-8'):
        pass

    for color in ('red', 'yellow', 'green', 'orange', 'white', 'black',
                  'blue', 'violet'):
        color_dir = os.path.join(dataset_dir, color)
        if not os.path.isdir(color_dir):
            continue
        for filename in sorted(os.listdir(color_dir)):
            color_histogram_of_training_image(
                os.path.join(color_dir, filename), output_path=training_data_path)
