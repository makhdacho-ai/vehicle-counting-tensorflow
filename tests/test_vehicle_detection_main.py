#!/usr/bin/env python3
"""Unit tests for the command-line vehicle detection workflow."""

import csv
import os
import sys
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, call, mock_open, patch

import cv2
import numpy as np

import vehicle_detection_main as app


class FakeCapture:
    """Small deterministic replacement for cv2.VideoCapture."""

    def __init__(self, frames, width=4, height=3, fps=30.0, opened=True):
        self.frames = list(frames)
        self.width = width
        self.height = height
        self.fps = fps
        self.opened = opened
        self.released = False
        self.position = 0

    def isOpened(self):
        return self.opened

    def get(self, property_id):
        properties = {
            cv2.CAP_PROP_FRAME_WIDTH: self.width,
            cv2.CAP_PROP_FRAME_HEIGHT: self.height,
            cv2.CAP_PROP_FPS: self.fps,
            cv2.CAP_PROP_POS_FRAMES: self.position,
        }
        return properties.get(property_id, 0)

    def read(self):
        if not self.frames:
            return False, None
        frame = self.frames.pop(0)
        self.position += 1
        return True, frame

    def release(self):
        self.released = True


class VehicleDetectionMainTests(unittest.TestCase):
    def test_build_parser_uses_documented_defaults(self):
        args = app.build_parser().parse_args([])

        self.assertEqual(args.command, 'imwrite')
        self.assertEqual(args.video, str(app.DEFAULT_VIDEO))
        self.assertIsNone(args.output)
        self.assertEqual(args.csv, str(app.DEFAULT_CSV))
        self.assertEqual(args.model, str(app.DEFAULT_MODEL))
        self.assertEqual(args.labels, str(app.DEFAULT_LABELS))
        self.assertEqual(args.classes, 90)
        self.assertEqual(args.threshold, 0.25)
        self.assertEqual(args.history_size, 5)
        self.assertEqual(args.roi_ratio, 0.57)
        self.assertIsNone(args.max_frames)

    def test_build_parser_parses_all_supported_options(self):
        args = app.build_parser().parse_args([
            'imshow', 'input.mp4', '-o', 'result.avi', '--csv', 'result.csv',
            '--model', 'model.pb', '--labels', 'labels.pbtxt', '--classes', '3',
            '--threshold', '0.8', '--history-size', '2', '--roi-ratio', '0.4',
            '--detected-dir', 'crops', '--max-frames', '12',
        ])

        self.assertEqual(vars(args), {
            'command': 'imshow',
            'video': 'input.mp4',
            'output': 'result.avi',
            'csv': 'result.csv',
            'model': 'model.pb',
            'labels': 'labels.pbtxt',
            'classes': 3,
            'threshold': 0.8,
            'history_size': 2,
            'roi_ratio': 0.4,
            'detected_dir': 'crops',
            'max_frames': 12,
        })

    def test_build_parser_rejects_unknown_command(self):
        with self.assertRaises(SystemExit):
            app.build_parser().parse_args(['invalid-command'])

    def test_resolve_path_keeps_absolute_paths(self):
        absolute_path = Path(tempfile.gettempdir()) / 'vehicle.csv'

        self.assertEqual(app.resolve_path(absolute_path), absolute_path)

    def test_resolve_path_resolves_relative_paths_from_current_directory(self):
        relative_path = 'results/vehicle.csv'

        self.assertEqual(
            app.resolve_path(relative_path),
            Path.cwd() / relative_path,
        )

    def test_ensure_parent_creates_nested_directories(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            target = Path(temporary_directory) / 'nested' / 'results.csv'

            app.ensure_parent(target)

            self.assertTrue(target.parent.is_dir())

    def test_write_csv_header_creates_parent_and_expected_columns(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            csv_path = Path(temporary_directory) / 'nested' / 'traffic.csv'

            app.write_csv_header(csv_path)

            with csv_path.open(newline='', encoding='utf-8') as csv_file:
                rows = list(csv.reader(csv_file))
            self.assertEqual(rows, [[
                'Vehicle Type/Size',
                'Vehicle Color',
                'Vehicle Movement Direction',
                'Vehicle Speed (km/h)',
            ]])

    def test_load_tensorflow_returns_imported_module(self):
        fake_tensorflow = object()

        with patch.dict(sys.modules, {'tensorflow': fake_tensorflow}):
            self.assertIs(app.load_tensorflow(), fake_tensorflow)

    def test_load_tensorflow_translates_missing_dependency(self):
        real_import = __import__

        def import_without_tensorflow(name, *args, **kwargs):
            if name == 'tensorflow':
                raise ImportError('TensorFlow unavailable')
            return real_import(name, *args, **kwargs)

        with patch('builtins.__import__', side_effect=import_without_tensorflow):
            with self.assertRaisesRegex(RuntimeError, 'TensorFlow is not installed'):
                app.load_tensorflow()

    def test_load_detection_graph_rejects_missing_model(self):
        fake_tf = MagicMock()
        missing_model = Path(tempfile.gettempdir()) / 'does-not-exist.pb'

        with self.assertRaisesRegex(FileNotFoundError, 'TensorFlow model not found'):
            app.load_detection_graph(fake_tf, missing_model)

        fake_tf.Graph.assert_not_called()

    def test_load_detection_graph_parses_and_imports_graph(self):
        fake_tf = MagicMock()
        detection_graph = MagicMock()
        detection_graph.as_default.return_value = nullcontext()
        graph_definition = MagicMock()
        fake_tf.Graph.return_value = detection_graph
        fake_tf.compat.v1.GraphDef.return_value = graph_definition
        graph_file = mock_open(read_data=b'serialized graph')
        fake_tf.io.gfile.GFile = graph_file

        with tempfile.NamedTemporaryFile(suffix='.pb') as model_file:
            result = app.load_detection_graph(fake_tf, Path(model_file.name))

        self.assertIs(result, detection_graph)
        fake_tf.Graph.assert_called_once_with()
        graph_file.assert_called_once_with(model_file.name, 'rb')
        graph_definition.ParseFromString.assert_called_once_with(
            b'serialized graph')
        fake_tf.import_graph_def.assert_called_once_with(
            graph_definition, name='')

    def test_validate_args_accepts_valid_boundary_values(self):
        args = SimpleNamespace(
            threshold=1.0,
            history_size=1,
            roi_ratio=np.nextafter(1.0, 0.0),
            classes=1,
            max_frames=1,
        )

        self.assertIsNone(app.validate_args(args))

    def test_validate_args_accepts_unlimited_frames(self):
        args = SimpleNamespace(
            threshold=0.01,
            history_size=5,
            roi_ratio=0.5,
            classes=90,
            max_frames=None,
        )

        self.assertIsNone(app.validate_args(args))

    def test_validate_args_rejects_invalid_thresholds(self):
        for threshold in (0, -0.1, 1.1, float('inf'), float('nan')):
            with self.subTest(threshold=threshold):
                args = SimpleNamespace(
                    threshold=threshold,
                    history_size=1,
                    roi_ratio=0.5,
                    classes=1,
                    max_frames=None,
                )
                with self.assertRaisesRegex(ValueError, '--threshold'):
                    app.validate_args(args)

    def test_validate_args_rejects_invalid_history_size(self):
        args = SimpleNamespace(
            threshold=0.5,
            history_size=0,
            roi_ratio=0.5,
            classes=1,
            max_frames=None,
        )

        with self.assertRaisesRegex(ValueError, '--history-size'):
            app.validate_args(args)

    def test_validate_args_rejects_roi_endpoints(self):
        for roi_ratio in (0, 1, -0.1, 1.1):
            with self.subTest(roi_ratio=roi_ratio):
                args = SimpleNamespace(
                    threshold=0.5,
                    history_size=1,
                    roi_ratio=roi_ratio,
                    classes=1,
                    max_frames=None,
                )
                with self.assertRaisesRegex(ValueError, '--roi-ratio'):
                    app.validate_args(args)

    def test_validate_args_rejects_nonpositive_classes(self):
        args = SimpleNamespace(
            threshold=0.5,
            history_size=1,
            roi_ratio=0.5,
            classes=0,
            max_frames=None,
        )

        with self.assertRaisesRegex(ValueError, '--classes'):
            app.validate_args(args)

    def test_validate_args_rejects_nonpositive_max_frames(self):
        args = SimpleNamespace(
            threshold=0.5,
            history_size=1,
            roi_ratio=0.5,
            classes=1,
            max_frames=0,
        )

        with self.assertRaisesRegex(ValueError, '--max-frames'):
            app.validate_args(args)

    def test_draw_status_panel_draws_current_vehicle_and_limited_history(self):
        frame = np.zeros((120, 640, 3), dtype=np.uint8)
        history = [
            {'type': 'car', 'color': 'red', 'direction': 'up', 'speed': '1.0'},
            {'type': 'bus', 'color': 'blue', 'direction': 'down', 'speed': '2.0'},
            {'type': 'truck', 'color': 'white', 'direction': 'up', 'speed': '3.0'},
        ]

        with patch.object(app.cv2, 'putText') as put_text, \
                patch.object(app.cv2, 'rectangle'):
            app.draw_status_panel(
                frame, 3, 'down', '12.9', 'green', 'car', history, 2)

        rendered_text = [entry.args[1] for entry in put_text.call_args_list]
        self.assertIn('Detected Vehicles: 3', rendered_text)
        self.assertIn('-Speed(km/h): 12', rendered_text)
        self.assertIn('#2 bus | blue | down | 2 km/h', rendered_text)
        self.assertIn('#3 truck | white | up | 3 km/h', rendered_text)
        self.assertNotIn('#1 car | red | up | 1 km/h', rendered_text)

    def test_draw_status_panel_handles_small_frame_without_history(self):
        frame = np.zeros((20, 20, 3), dtype=np.uint8)

        app.draw_status_panel(
            frame, 0, 'waiting...', 'waiting...', 'waiting...', 'waiting...', [], 1)

        self.assertEqual(frame.shape, (20, 20, 3))

    def _detector_modules(self, csv_line='car,blue,down,18.5', counter=1):
        visualization = ModuleType('utils.visualization_utils')
        visualization.ROI_POSITION = None
        visualization.visualize_boxes_and_labels_on_image_array = MagicMock(
            return_value=(counter, csv_line))

        speed_prediction = SimpleNamespace(
            reset_state=MagicMock(),
            set_frame_rate=MagicMock(),
        )
        image_saver = SimpleNamespace(
            reset_state=MagicMock(),
            OUTPUT_DIR=None,
        )
        speed_module = ModuleType(
            'utils.speed_and_direction_prediction_module.speed_prediction')
        speed_module.reset_state = speed_prediction.reset_state
        speed_module.set_frame_rate = speed_prediction.set_frame_rate
        image_module = ModuleType('utils.image_utils.image_saver')
        image_module.reset_state = image_saver.reset_state
        image_module.OUTPUT_DIR = image_saver.OUTPUT_DIR

        modules = {
            'utils.visualization_utils': visualization,
            'utils.speed_and_direction_prediction_module.speed_prediction': speed_module,
            'utils.image_utils.image_saver': image_module,
        }
        return modules, visualization, speed_module, image_module

    def _valid_detector_args(self, command='imwrite', max_frames=1):
        return SimpleNamespace(
            command=command,
            threshold=0.25,
            roi_ratio=0.5,
            detected_dir='detected',
            max_frames=max_frames,
            history_size=5,
        )

    def _fake_tensorflow_and_graph(self):
        fake_tf = MagicMock()
        detection_graph = MagicMock()
        detection_graph.as_default.return_value = nullcontext()
        detection_graph.get_tensor_by_name.side_effect = lambda name: name
        session = MagicMock()
        session.__enter__.return_value = session
        session.run.return_value = (
            np.array([[[0.1, 0.1, 0.5, 0.5]]]),
            np.array([[0.95]]),
            np.array([[1.0]]),
            np.array([1.0]),
        )
        fake_tf.compat.v1.Session.return_value = session
        return fake_tf, detection_graph, session

    def test_object_detection_rejects_unopened_video(self):
        capture = FakeCapture([], opened=False)
        args = self._valid_detector_args()
        fake_tf, detection_graph, _ = self._fake_tensorflow_and_graph()
        modules, _, _, _ = self._detector_modules()

        with patch.dict(sys.modules, modules):
            with patch.object(app.cv2, 'VideoCapture', return_value=capture):
                with self.assertRaisesRegex(RuntimeError, 'Could not open input video'):
                    app.object_detection_function(
                        args, fake_tf, detection_graph, {},
                        Path('input.mp4'), Path('output.avi'),
                        Path(tempfile.gettempdir()) / 'vehicle-test.csv')

        self.assertFalse(capture.released)

    def test_object_detection_rejects_invalid_dimensions_and_releases_capture(self):
        capture = FakeCapture([], width=0, height=0)
        args = self._valid_detector_args()
        fake_tf, detection_graph, _ = self._fake_tensorflow_and_graph()
        modules, _, _, _ = self._detector_modules()

        with patch.dict(sys.modules, modules):
            with patch.object(app.cv2, 'VideoCapture', return_value=capture):
                with self.assertRaisesRegex(RuntimeError, 'invalid dimensions'):
                    app.object_detection_function(
                        args, fake_tf, detection_graph, {},
                        Path('input.mp4'), Path('output.avi'),
                        Path(tempfile.gettempdir()) / 'vehicle-test.csv')

        self.assertTrue(capture.released)

    def test_object_detection_rejects_unavailable_output_writer(self):
        frame = np.zeros((3, 4, 3), dtype=np.uint8)
        capture = FakeCapture([frame])
        writer = MagicMock()
        writer.isOpened.return_value = False
        args = self._valid_detector_args()
        fake_tf, detection_graph, _ = self._fake_tensorflow_and_graph()
        modules, _, _, _ = self._detector_modules()

        with tempfile.TemporaryDirectory() as temporary_directory:
            output_path = Path(temporary_directory) / 'output.avi'
            with patch.dict(sys.modules, modules):
                with patch.object(app.cv2, 'VideoCapture', return_value=capture), \
                        patch.object(app.cv2, 'VideoWriter', return_value=writer):
                    with self.assertRaisesRegex(RuntimeError, 'Could not create output video'):
                        app.object_detection_function(
                            args, fake_tf, detection_graph, {},
                            Path('input.mp4'), output_path,
                            Path(temporary_directory) / 'vehicle-test.csv')

        self.assertTrue(capture.released)
        writer.write.assert_not_called()

    def test_object_detection_rejects_headless_imshow(self):
        capture = FakeCapture([np.zeros((3, 4, 3), dtype=np.uint8)])
        args = self._valid_detector_args(command='imshow')
        fake_tf, detection_graph, _ = self._fake_tensorflow_and_graph()
        modules, _, _, _ = self._detector_modules()

        with tempfile.TemporaryDirectory() as temporary_directory:
            with patch.dict(sys.modules, modules), \
                    patch.dict(os.environ, {}, clear=True), \
                    patch.object(app.sys, 'platform', 'linux'), \
                    patch.object(app.cv2, 'VideoCapture', return_value=capture):
                with self.assertRaisesRegex(RuntimeError, 'graphical display'):
                    app.object_detection_function(
                        args, fake_tf, detection_graph, {},
                        Path('input.mp4'), Path('output.avi'),
                        Path(temporary_directory) / 'vehicle-test.csv')

        self.assertTrue(capture.released)

    def test_object_detection_processes_frame_writes_csv_and_cleans_up(self):
        frame = np.zeros((3, 4, 3), dtype=np.uint8)
        capture = FakeCapture([frame], fps=30.0)
        writer = MagicMock()
        writer.isOpened.return_value = True
        args = self._valid_detector_args()
        fake_tf, detection_graph, session = self._fake_tensorflow_and_graph()
        modules, visualization, speed_module, image_module = self._detector_modules(
            csv_line='car,blue,down,18.5', counter=2)

        with tempfile.TemporaryDirectory() as temporary_directory:
            csv_path = Path(temporary_directory) / 'nested' / 'traffic.csv'
            output_path = Path(temporary_directory) / 'nested' / 'output.avi'
            with patch.dict(sys.modules, modules), \
                    patch.object(app.cv2, 'VideoCapture', return_value=capture), \
                    patch.object(app.cv2, 'VideoWriter', return_value=writer), \
                    patch.object(app.cv2, 'VideoWriter_fourcc', return_value=1234), \
                    patch.object(app.cv2, 'destroyAllWindows'), \
                    patch.object(app, 'draw_status_panel') as draw_panel:
                result = app.object_detection_function(
                    args, fake_tf, detection_graph, {1: {'name': 'car'}},
                    Path('input.mp4'), output_path, csv_path)

            with csv_path.open(newline='', encoding='utf-8') as csv_file:
                rows = list(csv.reader(csv_file))

        self.assertEqual(result, 2)
        self.assertEqual(rows, [
            ['Vehicle Type/Size', 'Vehicle Color', 'Vehicle Movement Direction',
             'Vehicle Speed (km/h)'],
            ['car', 'blue', 'down', '18.5'],
        ])
        self.assertTrue(capture.released)
        writer.write.assert_called_once_with(frame)
        writer.release.assert_called_once_with()
        session.run.assert_called_once()
        visualization.visualize_boxes_and_labels_on_image_array.assert_called_once()
        draw_panel.assert_called_once_with(
            frame, 2, 'down', '18.5', 'blue', 'car',
            [{'type': 'car', 'color': 'blue', 'direction': 'down', 'speed': '18.5'}],
            5)
        speed_module.reset_state.assert_called_once_with()
        speed_module.set_frame_rate.assert_called_once_with(30.0)
        image_module.reset_state.assert_called_once_with()
        self.assertEqual(image_module.OUTPUT_DIR, Path('detected').resolve())

    def test_object_detection_uses_fallback_fps_and_stops_on_q(self):
        frame = np.zeros((3, 4, 3), dtype=np.uint8)
        capture = FakeCapture([frame], fps=0)
        args = self._valid_detector_args(command='imshow')
        fake_tf, detection_graph, _ = self._fake_tensorflow_and_graph()
        modules, _, speed_module, _ = self._detector_modules(
            csv_line='not_available', counter=4)

        with tempfile.TemporaryDirectory() as temporary_directory:
            csv_path = Path(temporary_directory) / 'traffic.csv'
            with patch.dict(sys.modules, modules), \
                    patch.dict(os.environ, {}, clear=True), \
                    patch.object(app.sys, 'platform', 'darwin'), \
                    patch.object(app.cv2, 'VideoCapture', return_value=capture), \
                    patch.object(app.cv2, 'imshow'), \
                    patch.object(app.cv2, 'waitKey', return_value=ord('q')), \
                    patch.object(app.cv2, 'destroyAllWindows'), \
                    patch.object(app, 'draw_status_panel'):
                result = app.object_detection_function(
                    args, fake_tf, detection_graph, {},
                    Path('input.mp4'), Path('output.avi'), csv_path)

            with csv_path.open(newline='', encoding='utf-8') as csv_file:
                rows = list(csv.reader(csv_file))

        self.assertEqual(result, 4)
        self.assertEqual(rows, [[
            'Vehicle Type/Size',
            'Vehicle Color',
            'Vehicle Movement Direction',
            'Vehicle Speed (km/h)',
        ]])
        speed_module.set_frame_rate.assert_called_once_with(25.0)
        self.assertTrue(capture.released)

    def test_object_detection_cleans_up_after_processing_error(self):
        frame = np.zeros((3, 4, 3), dtype=np.uint8)
        capture = FakeCapture([frame])
        writer = MagicMock()
        writer.isOpened.return_value = True
        args = self._valid_detector_args()
        fake_tf, detection_graph, session = self._fake_tensorflow_and_graph()
        session.run.side_effect = RuntimeError('inference failed')
        modules, _, _, _ = self._detector_modules()

        with tempfile.TemporaryDirectory() as temporary_directory:
            with patch.dict(sys.modules, modules), \
                    patch.object(app.cv2, 'VideoCapture', return_value=capture), \
                    patch.object(app.cv2, 'VideoWriter', return_value=writer), \
                    patch.object(app.cv2, 'VideoWriter_fourcc', return_value=1234), \
                    patch.object(app.cv2, 'destroyAllWindows'):
                with self.assertRaisesRegex(RuntimeError, 'inference failed'):
                    app.object_detection_function(
                        args, fake_tf, detection_graph, {},
                        Path('input.mp4'), Path(temporary_directory) / 'output.avi',
                        Path(temporary_directory) / 'traffic.csv')

        self.assertTrue(capture.released)
        writer.release.assert_called_once_with()

    def test_main_rejects_missing_input_before_loading_tensorflow(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            missing_video = Path(temporary_directory) / 'missing.mp4'
            with patch.object(app, 'load_tensorflow') as load_tensorflow:
                with self.assertRaisesRegex(FileNotFoundError, 'Input video not found'):
                    app.main(['imwrite', str(missing_video)])

        load_tensorflow.assert_not_called()

    def test_main_loads_dependencies_and_delegates_processing(self):
        fake_tf = MagicMock()
        detection_graph = MagicMock(name='detection_graph')
        label_map_module = ModuleType('utils.label_map_util')
        label_map = object()
        categories = [{'id': 1, 'name': 'car'}]
        category_index = {1: {'id': 1, 'name': 'car'}}
        label_map_module.load_labelmap = MagicMock(return_value=label_map)
        label_map_module.convert_label_map_to_categories = MagicMock(
            return_value=categories)
        label_map_module.create_category_index = MagicMock(
            return_value=category_index)

        with tempfile.TemporaryDirectory() as temporary_directory:
            directory = Path(temporary_directory)
            input_video = directory / 'input.mp4'
            model_path = directory / 'model.pb'
            labels_path = directory / 'labels.pbtxt'
            csv_path = directory / 'traffic.csv'
            for path in (input_video, model_path, labels_path):
                path.touch()

            with patch.dict(sys.modules, {'utils.label_map_util': label_map_module}), \
                    patch.object(app, 'load_tensorflow', return_value=fake_tf), \
                    patch.object(app, 'load_detection_graph', return_value=detection_graph) as load_graph, \
                    patch.object(app, 'object_detection_function', return_value=7) as process:
                result = app.main([
                    'imwrite', str(input_video), '--csv', str(csv_path),
                    '--model', str(model_path), '--labels', str(labels_path),
                    '--classes', '1', '--threshold', '0.75',
                ])

        self.assertEqual(result, 7)
        fake_tf.compat.v1.disable_eager_execution.assert_called_once_with()
        load_graph.assert_called_once_with(fake_tf, model_path)
        label_map_module.load_labelmap.assert_called_once_with(str(labels_path))
        label_map_module.convert_label_map_to_categories.assert_called_once_with(
            label_map, max_num_classes=1, use_display_name=True)
        label_map_module.create_category_index.assert_called_once_with(categories)
        process.assert_called_once()
        process_args = process.call_args.args
        self.assertEqual(process_args[0].command, 'imwrite')
        self.assertEqual(process_args[0].threshold, 0.75)
        self.assertIs(process_args[1], fake_tf)
        self.assertIs(process_args[2], detection_graph)
        self.assertEqual(process_args[3], category_index)
        self.assertEqual(process_args[4], input_video)
        self.assertEqual(process_args[5], input_video.with_name('input_output.avi'))
        self.assertEqual(process_args[6], csv_path)


if __name__ == '__main__':
    unittest.main()
