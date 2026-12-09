import os
os.environ["EASYOCR_MODULE_PATH"] = "/tmp/.EasyOCR"

import uvicorn
from main import app

try:
    import spaces

    @spaces.GPU
    def _gpu_startup_check():
        return True

    _gpu_startup_check()
except Exception:
    pass

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=7860)