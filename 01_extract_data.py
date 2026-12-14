import os
import zipfile

ZIP_PATH = "PharmaLens.zip"
EXTRACT_DIR = "extracted_data"


def safe_extract(zip_path: str, dest_dir: str) -> None:
    if not os.path.exists(zip_path):
        raise FileNotFoundError(f"Archive not found: {zip_path}")

    os.makedirs(dest_dir, exist_ok=True)
    abs_dest = os.path.abspath(dest_dir)

    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            target_path = os.path.abspath(os.path.join(abs_dest, member.filename))
            if not target_path.startswith(abs_dest + os.sep) and target_path != abs_dest:
                raise RuntimeError(f"Blocked unsafe zip path traversal: {member.filename}")
        zf.extractall(abs_dest)


if __name__ == "__main__":
    print("Extracting PharmaLens.zip...")
    safe_extract(ZIP_PATH, EXTRACT_DIR)

    for root, dirs, files in os.walk(EXTRACT_DIR):
        for f in files:
            print(os.path.join(root, f))