"""numba's jit, or a stand-in that runs the function as it is when numba cannot be imported."""
import sys
import logging
import subprocess

logger = logging.getLogger(__name__)

try:
    subprocess.check_output(
        '{} -c "import numba"'.format(sys.executable), shell=True
    )
    logging.info('numba available, importing jit')
    from numba import jit
except Exception:
    logging.warning('cannot import numba, creating dummy jit definition')

    def jit(function=None, **_options):
        if function is not None:
            return function

        def decorate(function):
            return function

        return decorate
