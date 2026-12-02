from importlib.resources import files


def test_the_package_says_that_it_is_typed():
    # PEP 561: type checkers use the annotations of an installed package only if it ships py.typed
    assert (files("menpo") / "py.typed").is_file()
