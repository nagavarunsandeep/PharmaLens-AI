import os

os.environ.setdefault("EASYOCR_MODULE_PATH", "/tmp/.EasyOCR")

# Must be imported BEFORE torch or any CUDA-touching library on ZeroGPU
try:
    import spaces  # type: ignore

    @spaces.GPU(duration=60)
    def _zerogpu_ocr_hook():
        return True
except ImportError:
    spaces = None

    def _zerogpu_ocr_hook():
        return True

try:
    import torch.utils.data

    _orig_dataloader_init = torch.utils.data.DataLoader.__init__

    def _cpu_dataloader_init(self, *args, **kwargs):
        kwargs["pin_memory"] = False
        return _orig_dataloader_init(self, *args, **kwargs)

    torch.utils.data.DataLoader.__init__ = _cpu_dataloader_init
except ImportError:
    pass

import uvicorn
from main import app

if __name__ == "__main__":
    # Custom Uvicorn/FastAPI apps bypass Gradio Blocks.launch(), which normally
    # triggers spaces.zero.startup() to report @spaces.GPU functions to ZeroGPU.
    if spaces is not None:
        try:
            from spaces import zero as _spaces_zero  # type: ignore

            if hasattr(_spaces_zero, "startup"):
                _spaces_zero.startup()
        except Exception as err:
            print(f"[PharmaLens] ZeroGPU startup hook skipped: {err}", flush=True)

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 7860)),
        proxy_headers=True,
        forwarded_allow_ips="*",
    )