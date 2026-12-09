import os, zipfile

os.makedirs("data", exist_ok=True)
with zipfile.ZipFile("PharmaLens.zip", "r") as outer:
    for name in outer.namelist():
        if name.endswith(".zip"):
            nested_path = os.path.join("data", os.path.basename(name))
            with open(nested_path, "wb") as f:
                f.write(outer.read(name))
            with zipfile.ZipFile(nested_path, "r") as inner:
                inner.extractall("data")
            os.remove(nested_path)

print("Extracted files:", os.listdir("data"))
