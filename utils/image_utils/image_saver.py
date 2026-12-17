#!/usr/bin/python
# -*- coding: utf-8 -*-
# ----------------------------------------------
# --- Author         : Ahmet Ozlu
# --- Mail           : ahmetozlu93@gmail.com
# --- Date           : 31st December 2017 - new year eve :)
# ----------------------------------------------

import cv2
from pathlib import Path

vehicle_count = [0]
PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / 'detected_vehicles'


def reset_state():
    """Reset the saved-image counter before processing a new video."""
    vehicle_count[:] = [0]


def save_image(source_image):
    if source_image is None or getattr(source_image, 'size', 0) == 0:
        return None

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / 'vehicle{}.png'.format(len(vehicle_count))
    if not cv2.imwrite(str(output_path), source_image):
        raise IOError('Could not save detected vehicle image: {}'.format(
            output_path))
    vehicle_count.insert(0, 1)
    return output_path



			
