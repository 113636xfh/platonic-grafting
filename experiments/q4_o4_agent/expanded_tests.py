from expanded_server import here, invoke

invoke(
    "",
    (
        here.parents[2]
        / "VJP_dtrata/terminal/tests/terminal/test_sve3_audio_request.py"
    ).read_text(),
    "unit.log",
)
