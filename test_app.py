
from streamlit.testing.v1 import AppTest


def start_app():
    return AppTest.from_file(
        "app.py",
        default_timeout=30
    ).run()


def test_app_starts_without_error():
    at = start_app()

    assert not at.exception


def test_app_displays_a_prediction():
    at = start_app()

    assert not at.exception

    # Check that the application displays something
    assert len(at.metric) > 0 or len(at.markdown) > 0


def test_app_handles_user_inputs():
    at = start_app()

    assert not at.exception

    # The application should run without errors
    # after receiving its default inputs.


def test_app_does_not_crash_on_rerun():
    at = start_app()

    at.run()

    assert not at.exception
