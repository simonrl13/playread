# Skip reasons shared by the CV test modules (see tests/conftest.py and .github/workflows/ci.yml).
CV_SKIP = "needs the cv extra (OpenCV + supervision): runs in the cv-cpu CI job, not in lint-test"
TORCH_SKIP = (
    "needs torch + ultralytics (full cv extra): local only, the cv-cpu CI job leaves the GPU "
    "stack out; no test needs a GPU or model weights"
)
