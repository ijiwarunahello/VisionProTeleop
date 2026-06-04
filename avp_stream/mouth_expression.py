MOUTH_EXPRESSION_SIGNAL = 779.0
STANDARD_HAND_JOINT_COUNT = 27


def _field(matrix, name, default=0.0):
    return float(getattr(matrix, name, default))


def _clamp01(value):
    return max(0.0, min(1.0, float(value)))


def _skip_known_extensions(matrices, index):
    if index < len(matrices) and abs(_field(matrices[index], "m00") - 666.0) < 0.1:
        index += 1 + max(0, int(round(_field(matrices[index], "m01"))))

    if index < len(matrices) and abs(_field(matrices[index], "m00") - 777.0) < 0.1:
        index += 1 + max(0, int(round(_field(matrices[index], "m01"))))

    return index


def parse_mouth_expression_from_matrices(matrices, standard_joint_count=STANDARD_HAND_JOINT_COUNT):
    """Parse mouth expression data appended to the right-hand skeleton stream."""
    index = _skip_known_extensions(list(matrices), standard_joint_count)
    if index >= len(matrices):
        return None

    header = matrices[index]
    if abs(_field(header, "m00") - MOUTH_EXPRESSION_SIGNAL) >= 0.1:
        return None

    count = int(round(_field(header, "m01")))
    if count < 1 or len(matrices) <= index + 1:
        return None

    payload = matrices[index + 1]
    return {
        "is_present": True,
        "open_score": _clamp01(_field(payload, "m00")),
        "width_score": _clamp01(_field(payload, "m01")),
        "confidence": _clamp01(_field(payload, "m02")),
        "sequence": int(round(_field(payload, "m03"))),
        "roi_width": int(round(_field(payload, "m10"))),
        "roi_height": int(round(_field(payload, "m11"))),
        "fps": int(round(_field(payload, "m12"))),
    }


def _get_mouth_expression(tracking_data):
    if tracking_data is None:
        return None

    expression = getattr(tracking_data, "mouth_expression", None)
    if expression is not None:
        return expression

    if isinstance(tracking_data, dict):
        return tracking_data.get("mouth_expression")

    get = getattr(tracking_data, "get", None)
    if callable(get):
        return get("mouth_expression")

    return None


def normalize_mouth_expression(expression):
    if not expression:
        return None

    return {
        "is_present": bool(expression.get("is_present", True)),
        "open_score": _clamp01(expression.get("open_score", 0.0)),
        "width_score": _clamp01(expression.get("width_score", 0.0)),
        "confidence": _clamp01(expression.get("confidence", 0.0)),
        "sequence": int(round(float(expression.get("sequence", 0)))),
        "roi_width": int(round(float(expression.get("roi_width", 0)))),
        "roi_height": int(round(float(expression.get("roi_height", 0)))),
        "fps": int(round(float(expression.get("fps", 0)))),
    }


def format_mouth_expression_status(expression):
    normalized = normalize_mouth_expression(expression)
    if normalized is None:
        return "mouth waiting"

    return (
        f"mouth seq={normalized['sequence']} "
        f"open={normalized['open_score']:.3f} "
        f"width={normalized['width_score']:.3f} "
        f"confidence={normalized['confidence']:.3f} "
        f"roi={normalized['roi_width']}x{normalized['roi_height']} "
        f"fps={normalized['fps']}"
    )


class MouthExpressionReceiver:
    """Track newly received mouth expression samples from VisionProStreamer."""

    def __init__(self):
        self.latest = None
        self.last_sequence = None

    @property
    def has_received(self):
        return self.latest is not None

    def update(self, tracking_data):
        expression = normalize_mouth_expression(_get_mouth_expression(tracking_data))
        if expression is None:
            return None

        sequence = expression["sequence"]
        if self.last_sequence == sequence:
            return None

        self.latest = expression
        self.last_sequence = sequence
        return expression
