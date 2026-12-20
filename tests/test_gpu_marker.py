import importlib.util
from pathlib import Path

import pytest

CONFTEST = Path(__file__).with_name("conftest.py")


def _cuda_available() -> bool:
    spec = importlib.util.spec_from_file_location("orrery_tests_conftest", CONFTEST)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return bool(module.cuda_available())


def test_gpu_test_is_skipped_without_cuda_and_runs_with_it(pytester: pytest.Pytester) -> None:
    pytester.makeconftest(CONFTEST.read_text(encoding="utf-8"))
    pytester.makeini("[pytest]\nmarkers =\n    gpu: needs a CUDA GPU\n")
    pytester.makepyfile(
        """
        import pytest

        @pytest.mark.gpu
        def test_needs_gpu():
            pass

        def test_needs_no_gpu():
            pass
        """
    )

    result = pytester.runpytest_subprocess("-rs")

    if _cuda_available():
        result.assert_outcomes(passed=2)
    else:
        result.assert_outcomes(passed=1, skipped=1)
        result.stdout.fnmatch_lines(["*needs a CUDA GPU; none is available*"])
