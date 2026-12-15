import os
import shutil

os.makedirs("data/raw", exist_ok=True)

docs_dir = "documents"
if not os.path.isdir(docs_dir):
    raise FileNotFoundError("documents folder not found")

count = 0
for name in os.listdir(docs_dir):
    if name.endswith(".txt"):
        src = os.path.join(docs_dir, name)
        dst = os.path.join("data", "raw", name)
        shutil.copyfile(src, dst)
        print("copied", name)
        count += 1

if count == 0:
    raise FileNotFoundError("no .txt files found in documents/")

print("done,", count, "file(s) ready in data/raw")
