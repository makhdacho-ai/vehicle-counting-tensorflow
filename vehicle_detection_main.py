#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Detect, classify and count road vehicles in a video.

The bundled frozen graph is a TensorFlow 1.x graph.  It is loaded through
TensorFlow 2.x's compatibility graph API, which keeps the original model
usable with current Python environments.
"""

import argparse
import csv
import os
import sys
from pathlib import Path

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_VIDEO = PROJECT_ROOT / 'videos' / '2165-155327596.mp4'
DEFAULT_MODEL = PROJECT_ROOT / 'ssd_mobilenet_v1_coco_2018_01_28' / 'frozen_inference_graph.pb'
DEFAULT_LABELS = PROJECT_ROOT / 'data' / 'mscoco_label_map.pbtxt'
DEFAULT_CSV = PROJECT_ROOT / 'traffic_measurement.csv'


def build_parser():
    parser = argparse.ArgumentParser(
        description='Detect, track and count vehicles in a video.')
    parser.add_argument(
        'command', nargs='?', choices=('imshow', 'imwrite'), default='imwrite',
        help="'imshow' displays the result; 'imwrite' saves a video "
             '(default: imwrite)')
    parser.add_argument(
        'video', nargs='?', default=str(DEFAULT_VIDEO),
        help='input video path (default: bundled sample video)')
    parser.add_argument(
        '-o', '--output', default=None,
        help='output video path for imwrite (default: <input>_output.avi)')
    parser.add_argument(
        '--csv', default=str(DEFAULT_CSV),
        help='CSV result path (default: traffic_measurement.csv)')
    parser.add_argument(
        '--model', default=str(DEFAULT_MODEL),
        help='frozen TensorFlow graph path')
    parser.add_argument(
        '--labels', default=str(DEFAULT_LABELS),
        help='TensorFlow label-map path')
    parser.add_argument(
        '--classes', type=int, default=90,
        help='maximum number of classes in the label map (default: 90)')
    parser.add_argument(
        '--threshold', type=float, default=0.25,
        help='minimum detection confidence (default: 0.25)')
    parser.add_argument(
        '--history-size', type=int, default=5,
        help='number of recent vehicles shown on the video (default: 5)')
    parser.add_argument(
        '--roi-ratio', type=float, default=0.57,
        help='counting-line height as a fraction of video height (default: 0.57)')
    parser.add_argument(
        '--detected-dir', default=str(PROJECT_ROOT / 'detected_vehicles'),
        help='directory for saved vehicle crops')
    parser.add_argument(
        '--max-frames', type=int, default=None,
        help='optional maximum number of frames to process')
    return parser


def resolve_path(value):
    """Resolve a CLI path relative to the directory where the command runs."""
    path = Path(value).expanduser()
    return path if path.is_absolute() else Path.cwd() / path


def ensure_parent(path):
    path.parent.mkdir(parents=True, exist_ok=True)


def write_csv_header(csv_path):
    ensure_parent(csv_path)
    with csv_path.open('w', newline='', encoding='utf-8') as csv_file:
        csv.writer(csv_file).writerow([
            'Vehicle Type/Size',
            'Vehicle Color',
            'Vehicle Movement Direction',
            'Vehicle Speed (km/h)',
        ])


def load_tensorflow():
    """Import TensorFlow only when the actual detector is started."""
    try:
        import tensorflow as tf
    except ImportError as exc:
        raise RuntimeError(
            'TensorFlow is not installed. Install dependencies with '
            '`python -m pip install -r requirements.txt`.') from exc
    return tf


def load_detection_graph(tf, model_path):
    if not model_path.is_file():
        raise FileNotFoundError(
            'TensorFlow model not found: {}'.format(model_path))

    detection_graph = tf.Graph()
    with detection_graph.as_default():
        graph_def = tf.compat.v1.GraphDef()
        with tf.io.gfile.GFile(str(model_path), 'rb') as graph_file:
            graph_def.ParseFromString(graph_file.read())
        tf.import_graph_def(graph_def, name='')
    return detection_graph


def validate_args(args):
    if not 0 < args.threshold <= 1:
        raise ValueError('--threshold must be greater than 0 and at most 1.')
    if args.history_size < 1:
        raise ValueError('--history-size must be at least 1.')
    if not 0 < args.roi_ratio < 1:
        raise ValueError('--roi-ratio must be between 0 and 1.')
    if args.classes < 1:
        raise ValueError('--classes must be at least 1.')
    if args.max_frames is not None and args.max_frames < 1:
        raise ValueError('--max-frames must be at least 1.')


def object_detection_function(args, tf, detection_graph, category_index,
                              source_video, output_video, csv_path):
    """Process one video and return the number of counted vehicles."""
    from utils import visualization_utils as vis_util
    from utils.speed_and_direction_prediction_module import speed_prediction
    from utils.image_utils import image_saver

    cap = cv2.VideoCapture(str(source_video))
    if not cap.isOpened():
        raise RuntimeError('Could not open input video: {}'.format(source_video))

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if width < 1 or height < 1:
        cap.release()
        raise RuntimeError('Input video has invalid dimensions: {}'.format(
            source_video))

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not np.isfinite(fps) or fps <= 0:
        fps = 25.0

    roi_position = max(1, min(height - 1, int(height * args.roi_ratio)))
    vis_util.ROI_POSITION = roi_position
    speed_prediction.reset_state()
    speed_prediction.set_frame_rate(fps)
    image_saver.reset_state()
    image_saver.OUTPUT_DIR = resolve_path(args.detected_dir)

    output_movie = None
    if args.command == 'imwrite':
        ensure_parent(output_video)
        fourcc = cv2.VideoWriter_fourcc(*'XVID')
        output_movie = cv2.VideoWriter(
            str(output_video), fourcc, float(fps), (width, height))
        if not output_movie.isOpened():
            cap.release()
            raise RuntimeError('Could not create output video: {}'.format(
                output_video))
    elif (os.name != 'nt' and sys.platform != 'darwin' and
          not os.environ.get('DISPLAY')):
        cap.release()
        raise RuntimeError(
            "'imshow' needs a graphical display; use 'imwrite' on a headless machine.")

    total_passed_vehicle = 0
    processed_frames = 0
    vehicle_history = []
    speed = direction = size = color = 'waiting...'

    write_csv_header(csv_path)

    try:
        with detection_graph.as_default():
            with tf.compat.v1.Session(graph=detection_graph) as session:
                image_tensor = detection_graph.get_tensor_by_name('image_tensor:0')
                detection_boxes = detection_graph.get_tensor_by_name(
                    'detection_boxes:0')
                detection_scores = detection_graph.get_tensor_by_name(
                    'detection_scores:0')
                detection_classes = detection_graph.get_tensor_by_name(
                    'detection_classes:0')
                num_detections = detection_graph.get_tensor_by_name(
                    'num_detections:0')

                with csv_path.open('a', newline='', encoding='utf-8') as csv_file:
                    csv_writer = csv.writer(csv_file)

                    while True:
                        if (args.max_frames is not None and
                                processed_frames >= args.max_frames):
                            break
                        ret, frame = cap.read()
                        if not ret:
                            break

                        processed_frames += 1
                        image_np_expanded = np.expand_dims(frame, axis=0)
                        boxes, scores, classes, num = session.run(
                            [detection_boxes, detection_scores,
                             detection_classes, num_detections],
                            feed_dict={image_tensor: image_np_expanded})

                        counter, csv_line = (
                            vis_util.visualize_boxes_and_labels_on_image_array(
                                int(cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1,
                                frame,
                                np.squeeze(boxes),
                                np.squeeze(classes).astype(np.int32),
                                np.squeeze(scores),
                                category_index,
                                use_normalized_coordinates=True,
                                line_thickness=4,
                                min_score_thresh=args.threshold))

                        total_passed_vehicle += counter

                        if csv_line != 'not_available':
                            vehicle_type, vehicle_color, vehicle_direction, vehicle_speed = (
                                csv_line.split(',', 3))
                            vehicle_history.append({
                                'type': vehicle_type,
                                'color': vehicle_color,
                                'direction': vehicle_direction,
                                'speed': vehicle_speed,
                            })
                            size = vehicle_type
                            color = vehicle_color
                            direction = vehicle_direction
                            speed = vehicle_speed
                            csv_writer.writerow([
                                vehicle_type,
                                vehicle_color,
                                vehicle_direction,
                                vehicle_speed,
                            ])
                            csv_file.flush()
                            print(
                                '[VEHICLE #{0}] type={1}, color={2}, direction={3}, speed={4} km/h'.format(
                                    len(vehicle_history), vehicle_type,
                                    vehicle_color, vehicle_direction,
                                    vehicle_speed))

                        draw_status_panel(
                            frame, total_passed_vehicle, direction, speed, color,
                            size, vehicle_history, args.history_size)

                        if args.command == 'imshow':
                            cv2.imshow('vehicle detection', frame)
                            if cv2.waitKey(1) & 0xFF == ord('q'):
                                return total_passed_vehicle
                        else:
                            output_movie.write(frame)
                            if processed_frames % 50 == 0:
                                print('[INFO] processed frame {}'.format(
                                    processed_frames), flush=True)
    finally:
        cap.release()
        if output_movie is not None:
            output_movie.release()
        cv2.destroyAllWindows()

    print('[INFO] processed {} frames'.format(processed_frames))
    if not vehicle_history:
        print('No vehicle crossed the ROI line; the CSV contains only its header.')
    else:
        print('\n=== VEHICLE HISTORY ({}) ==='.format(len(vehicle_history)))
        for index, item in enumerate(vehicle_history, start=1):
            print('#{0}: {1}, {2}, {3}, {4} km/h'.format(
                index, item['type'], item['color'], item['direction'],
                item['speed']))
    return total_passed_vehicle


def draw_status_panel(frame, total_passed_vehicle, direction, speed, color,
                      size, vehicle_history, history_size):
    height, width = frame.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(frame, 'Detected Vehicles: {}'.format(total_passed_vehicle),
                (10, 35), font, 0.8, (0, 255, 255), 2, cv2.LINE_AA)

    panel_y = min(275, max(10, height - 90))
    panel_bottom = min(height - 5, panel_y + 62)
    cv2.rectangle(frame, (10, panel_y),
                  (min(width - 5, 350), panel_bottom), (180, 132, 109), -1)
    cv2.putText(frame, 'LAST PASSED VEHICLE INFO', (11, panel_y + 15),
                font, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    for offset, text in enumerate((
            '-Movement Direction: {}'.format(direction),
            '-Speed(km/h): {}'.format(str(speed).split('.')[0]),
            '-Color: {}'.format(color),
            '-Vehicle Size/Type: {}'.format(size))):
        y = panel_y + 28 + offset * 12
        if y < height:
            cv2.putText(frame, text, (14, y), font, 0.4,
                        (255, 255, 255), 1, cv2.LINE_AA)

    history_items = vehicle_history[-history_size:]
    panel_width = min(560, max(220, width - 20))
    panel_height = min(height - 10, 35 + 22 * len(history_items))
    panel_x = max(10, width - panel_width - 10)
    cv2.rectangle(frame, (panel_x, 10),
                  (min(width - 10, panel_x + panel_width),
                   min(height - 10, 10 + panel_height)), (35, 35, 35), -1)
    cv2.putText(frame,
                'HISTORY - counted vehicles: {}'.format(len(vehicle_history)),
                (panel_x + 10, 32), font, 0.55, (0, 255, 255), 1, cv2.LINE_AA)
    for history_index, item in enumerate(history_items, start=1):
        y = 54 + 22 * (history_index - 1)
        if y >= height - 5:
            break
        history_text = '#{} {} | {} | {} | {} km/h'.format(
            len(vehicle_history) - len(history_items) + history_index,
            item['type'], item['color'], item['direction'],
            item['speed'].split('.')[0])
        cv2.putText(frame, history_text, (panel_x + 10, y), font, 0.45,
                    (255, 255, 255), 1, cv2.LINE_AA)


def main(argv=None):
    args = build_parser().parse_args(argv)
    validate_args(args)

    source_video = resolve_path(args.video)
    if not source_video.is_file():
        raise FileNotFoundError('Input video not found: {}'.format(source_video))

    model_path = resolve_path(args.model)
    labels_path = resolve_path(args.labels)
    csv_path = resolve_path(args.csv)
    if args.output:
        output_video = resolve_path(args.output)
    else:
        output_video = source_video.with_name(source_video.stem + '_output.avi')

    tf = load_tensorflow()
    tf.compat.v1.disable_eager_execution()

    from utils import label_map_util

    detection_graph = load_detection_graph(tf, model_path)
    label_map = label_map_util.load_labelmap(str(labels_path))
    categories = label_map_util.convert_label_map_to_categories(
        label_map, max_num_classes=args.classes, use_display_name=True)
    category_index = label_map_util.create_category_index(categories)

    return object_detection_function(
        args, tf, detection_graph, category_index, source_video, output_video,
        csv_path)


if __name__ == '__main__':
    try:
        main()
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        raise SystemExit('Error: {}'.format(exc))
