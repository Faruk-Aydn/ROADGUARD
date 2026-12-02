"""Repository-wide pytest configuration."""


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "hardware: needs the local RTX GPU, real model weights or sample media "
        "(excluded in CI with -m 'not hardware')",
    )
