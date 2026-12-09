import os
os.environ["EASYOCR_MODULE_PATH"] = "/tmp/.EasyOCR"

import torch.utils.data

_orig_dataloader_init = torch.utils.data.DataLoader.__init__
def _cpu_dataloader_init(self, *args, **kwargs):
    kwargs["pin_memory"] = False
    return _orig_dataloader_init(self, *args, **kwargs)
torch.utils.data.DataLoader.__init__ = _cpu_dataloader_init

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
