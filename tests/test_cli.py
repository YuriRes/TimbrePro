import io

from timbrepro.__main__ import use_utf8


def test_use_utf8_lets_cp1252_stream_print_match_bars():
    raw = io.BytesIO()
    stream = io.TextIOWrapper(raw, encoding="cp1252")
    use_utf8(stream)
    stream.write("drive_gain      ████████░░░░░░░░ 0.51\n")
    stream.flush()
    assert "█".encode("utf-8") in raw.getvalue()
