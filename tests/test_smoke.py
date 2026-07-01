"""Smoke test: proves the test pipeline itself works before any real code."""


def test_arithmetic_sanity():
    assert 1 + 1 == 2


def test_package_imports_and_has_version():
    import quant

    assert quant.__version__ == "0.1.0"
