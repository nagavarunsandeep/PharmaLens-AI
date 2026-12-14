import os

os.environ.setdefault("EASYOCR_MODULE_PATH", "/tmp/.EasyOCR")

try:
    import torch.utils.data

    _orig_dataloader_init = torch.utils.data.DataLoader.__init__

    def _cpu_dataloader_init(self, *args, **kwargs):
        kwargs["pin_memory"] = False
        return _orig_dataloader_init(self, *args, **kwargs)

    torch.utils.data.DataLoader.__init__ = _cpu_dataloader_init
except ImportError:
    pass

try:
    import spaces

    @spaces.GPU(duration=60)
    def _zerogpu_ocr_hook():
        return True
except ImportError:
    def _zerogpu_ocr_hook():
        return True

import uvicorn
from main import app

if __name__ == "__main__":
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 7860)),
        proxy_headers=True,
        forwarded_allow_ips="*",
    )