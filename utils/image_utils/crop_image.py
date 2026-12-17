#!/usr/bin/python
# -*- coding: utf-8 -*-
# ----------------------------------------------
# --- Author         : Ahmet Ozlu
# --- Mail           : ahmetozlu93@gmail.com
# --- Date           : 31st December 2017 - new year eve :)
# ----------------------------------------------

def crop_center(img, cropx, cropy):
    """Return a centered crop, shrinking it when the source is smaller."""
    if img is None or getattr(img, 'ndim', 0) < 2 or img.size == 0:
        return img

    height, width = img.shape[:2]
    cropx = max(1, min(int(cropx), width))
    cropy = max(1, min(int(cropy), height))
    startx = max(0, width // 2 - cropx // 2)
    starty = max(0, height // 2 - cropy // 2)

    return img[starty:starty + cropy, startx:startx + cropx]
