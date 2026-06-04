import unittest
import importlib.util
from pathlib import Path
from types import SimpleNamespace


MODULE_PATH = Path(__file__).resolve().parents[1] / "avp_stream" / "mouth_expression.py"
spec = importlib.util.spec_from_file_location("mouth_expression", MODULE_PATH)
mouth_expression = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mouth_expression)
parse_mouth_expression_from_matrices = mouth_expression.parse_mouth_expression_from_matrices
MouthExpressionReceiver = mouth_expression.MouthExpressionReceiver
format_mouth_expression_status = mouth_expression.format_mouth_expression_status


def matrix(m00=0.0, m01=0.0, m02=0.0, m03=0.0, m10=0.0, m11=0.0, m12=0.0, m13=0.0):
    return SimpleNamespace(
        m00=m00,
        m01=m01,
        m02=m02,
        m03=m03,
        m10=m10,
        m11=m11,
        m12=m12,
        m13=m13,
    )


class MouthExpressionParsingTests(unittest.TestCase):
    def test_parses_mouth_expression_after_hand_joints(self):
        right_joints = [matrix() for _ in range(27)]
        right_joints.extend(
            [
                matrix(m00=779.0, m01=1.0),
                matrix(m00=0.42, m01=0.31, m02=0.73, m03=12.0, m10=640.0, m11=360.0, m12=10.0),
            ]
        )

        expression = parse_mouth_expression_from_matrices(right_joints)

        self.assertEqual(
            expression,
            {
                "is_present": True,
                "open_score": 0.42,
                "width_score": 0.31,
                "confidence": 0.73,
                "sequence": 12,
                "roi_width": 640,
                "roi_height": 360,
                "fps": 10,
            },
        )

    def test_skips_marker_and_stylus_extensions_before_mouth_expression(self):
        right_joints = [matrix() for _ in range(27)]
        right_joints.extend(
            [
                matrix(m00=666.0, m01=2.0),
                matrix(),
                matrix(),
                matrix(m00=777.0, m01=1.0),
                matrix(),
                matrix(m00=779.0, m01=1.0),
                matrix(m00=0.1, m01=0.2, m02=0.3, m03=4.0, m10=320.0, m11=180.0, m12=8.0),
            ]
        )

        expression = parse_mouth_expression_from_matrices(right_joints)

        self.assertEqual(expression["sequence"], 4)
        self.assertEqual(expression["fps"], 8)

    def test_returns_none_when_mouth_expression_is_absent(self):
        right_joints = [matrix() for _ in range(27)]

        self.assertIsNone(parse_mouth_expression_from_matrices(right_joints))

    def test_receiver_accepts_tracking_data_attribute(self):
        receiver = MouthExpressionReceiver()
        tracking = SimpleNamespace(
            mouth_expression={
                "is_present": True,
                "open_score": 0.42,
                "width_score": 0.31,
                "confidence": 0.73,
                "sequence": 12,
                "roi_width": 640,
                "roi_height": 360,
                "fps": 10,
            }
        )

        expression = receiver.update(tracking)

        self.assertEqual(expression["sequence"], 12)
        self.assertEqual(receiver.latest["open_score"], 0.42)
        self.assertTrue(receiver.has_received)

    def test_receiver_ignores_duplicate_sequences(self):
        receiver = MouthExpressionReceiver()
        expression = {
            "is_present": True,
            "open_score": 0.2,
            "width_score": 0.3,
            "confidence": 0.4,
            "sequence": 3,
            "roi_width": 320,
            "roi_height": 180,
            "fps": 8,
        }

        self.assertIsNotNone(receiver.update({"mouth_expression": expression}))
        self.assertIsNone(receiver.update({"mouth_expression": expression}))

    def test_format_mouth_expression_status(self):
        text = format_mouth_expression_status(
            {
                "open_score": 0.42,
                "width_score": 0.31,
                "confidence": 0.73,
                "sequence": 12,
                "roi_width": 640,
                "roi_height": 360,
                "fps": 10,
            }
        )

        self.assertEqual(
            text,
            "mouth seq=12 open=0.420 width=0.310 confidence=0.730 roi=640x360 fps=10",
        )


if __name__ == "__main__":
    unittest.main()
