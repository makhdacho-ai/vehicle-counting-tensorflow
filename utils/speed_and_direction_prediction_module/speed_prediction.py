#!/usr/bin/python
# -*- coding: utf-8 -*-
# ----------------------------------------------
# --- Author         : Ahmet Ozlu
# --- Mail           : ahmetozlu93@gmail.com
# --- Date           : 27th January 2018
# ----------------------------------------------
from utils.image_utils import image_saver

is_vehicle_detected = [0]
current_frame_number_list = [0]
current_frame_number_list_2 = [0]
bottom_position_of_detected_vehicle = [0]
FRAME_RATE = 24.0


def set_frame_rate(fps):
    """Configure the frame rate used by the speed heuristic."""
    global FRAME_RATE
    if fps and fps > 0:
        FRAME_RATE = float(fps)


def reset_state():
    """Reset tracking state before processing a new video."""
    is_vehicle_detected[:] = [0]
    current_frame_number_list[:] = [0]
    current_frame_number_list_2[:] = [0]
    bottom_position_of_detected_vehicle[:] = [0]


def predict_speed(
    top,
    bottom,
    right,
    left,
    current_frame_number,
    crop_img,
    roi_position,
    ):
    speed = 'n.a.'  # means not available, it is just initialization
    direction = 'n.a.'  # means not available, it is just initialization
    is_vehicle_detected = [0]
    scale_constant = 1  # manual scaling because we did not performed camera calibration
    isInROI = True  # is the object that is inside Region Of Interest
    update_csv = False

    # The original thresholds were tuned for a 352px-high video. Derive them
    # from the ROI position so 720p and other resolutions work as well.
    roi_margin = max(30, int(roi_position * 0.15))
    if bottom < roi_position + roi_margin // 2:
        scale_constant = 1  # scale_constant is used for manual scaling because we did not performed camera calibration
    elif bottom < roi_position + roi_margin:
        scale_constant = 2  # scale_constant is used for manual scaling because we did not performed camera calibration
    else:
        isInROI = False

    previous_min = max(0, roi_position - max(10, roi_margin // 3))
    previous_max = roi_position + max(20, roi_margin // 2)
    if len(bottom_position_of_detected_vehicle) != 0 and bottom \
        - bottom_position_of_detected_vehicle[0] > 0 and previous_min \
        < bottom_position_of_detected_vehicle[0] \
        and bottom_position_of_detected_vehicle[0] < previous_max \
        and roi_position < bottom + 100 and (
            current_frame_number - current_frame_number_list_2[0]) > FRAME_RATE:
        is_vehicle_detected[0] = 1
        update_csv = True
        image_saver.save_image(crop_img)  # save detected vehicle image
        current_frame_number_list_2.insert(0, current_frame_number)
    # for debugging
    # print("bottom_position_of_detected_vehicle[0]: " + str(bottom_position_of_detected_vehicle[0]))
    # print("bottom: " + str(bottom))
    if bottom > bottom_position_of_detected_vehicle[0]:
        direction = 'down'
    else:
        direction = 'up'

    if isInROI:
        pixel_length = bottom - bottom_position_of_detected_vehicle[0]
        scale_real_length = pixel_length * 44  # multiplied by 44 to convert pixel length to real length in meters (chenge 44 to get length in meters for your case)
        total_time_passed = current_frame_number - current_frame_number_list[0]
        scale_real_time_passed = total_time_passed * FRAME_RATE  # calibrated speed scale
        if scale_real_time_passed != 0:
            speed = scale_real_length / scale_real_time_passed / scale_constant  # performing manual scaling because we have not performed camera calibration
            speed = speed / 6 * 40  # use reference constant to get vehicle speed prediction in kilometer unit
            current_frame_number_list.insert(0, current_frame_number)
            bottom_position_of_detected_vehicle.insert(0, bottom)
    return (direction, speed, is_vehicle_detected, update_csv)
