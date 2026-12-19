from expanded_server import here, invoke

invoke(
    "",
    (
        here.parents[2]
        / "strata/Strata/terminal/tests/terminal/test_sve3_audio_request.py"
    ).read_text(),
    "unit.log",
)
