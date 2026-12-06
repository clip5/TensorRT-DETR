from setuptools import Distribution, setup


class BinaryDistribution(Distribution):
    """The wheel ships a pybind11 extension, so it is not pure-Python."""

    def has_ext_modules(self):
        return True


setup(distclass=BinaryDistribution)
