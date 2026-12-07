from fastapi import FastAPI


def test_main_exposes_fastapi_app() -> None:
    from main import app

    assert isinstance(app, FastAPI)
    assert app.title == "Notification Service (Technical Test)"


def test_notifier_package_is_importable() -> None:
    import notifier

    assert notifier.__name__ == "notifier"
