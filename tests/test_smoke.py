"""Smoke test: the package imports."""


def test_import_geoloc():
    import geoloc

    assert geoloc.__doc__
