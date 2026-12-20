from pathlib import Path

import pytest

CONFTEST = Path(__file__).with_name("conftest.py")

# Stand-ins for torch, written into the inner run's directory, where they shadow any real torch.
TORCH_WITH_CUDA = "class cuda:\n    @staticmethod\n    def is_available():\n        return True\n"
TORCH_WITHOUT_CUDA = TORCH_WITH_CUDA.replace("return True", "return False")
TORCH_MISSING = "raise ImportError('No module named torch')\n"
TORCH_BROKEN = "raise OSError('DLL load failed')\n"


def _run_gpu_and_cpu_test(pytester: pytest.Pytester, torch_source: str) -> pytest.RunResult:
    pytester.makeconftest(CONFTEST.read_text(encoding="utf-8"))
    pytester.makeini("[pytest]\nmarkers =\n    gpu: needs a CUDA GPU\n")
    pytester.makepyfile(torch=torch_source)
    pytester.makepyfile(
        test_inner="""
        import pytest

        @pytest.mark.gpu
        def test_needs_gpu():
            pass

        def test_needs_no_gpu():
            pass
        """
    )
    return pytester.runpytest_subprocess("-rs")


def test_gpu_test_runs_when_cuda_is_available(pytester: pytest.Pytester) -> None:
    result = _run_gpu_and_cpu_test(pytester, TORCH_WITH_CUDA)

    result.assert_outcomes(passed=2)


@pytest.mark.parametrize(
    "torch_source",
    [
        pytest.param(TORCH_WITHOUT_CUDA, id="torch-without-cuda"),
        pytest.param(TORCH_MISSING, id="torch-missing"),
        pytest.param(TORCH_BROKEN, id="torch-broken"),
    ],
)
def test_gpu_test_is_skipped_with_a_reason_when_cuda_is_unavailable(
    pytester: pytest.Pytester, torch_source: str
) -> None:
    result = _run_gpu_and_cpu_test(pytester, torch_source)

    result.assert_outcomes(passed=1, skipped=1)
    result.stdout.fnmatch_lines(["*needs a CUDA GPU; none is available*"])
