import shutil
import time
import zipfile

from src import config

def rename_when_free(partial, target, attempts=60, wait_s=5):
    for attempt in range(1, attempts + 1):
        try:
            partial.replace(target)
            return
        except PermissionError:
            if attempt == attempts:
                raise
            if attempt == 1:
                print(f"{target.name} is in use by another program, waiting...", flush=True)
            time.sleep(wait_s)


def extract_subject(archive, member, target):
    partial = target.with_suffix(".part")
    with archive.open(member) as source, open(partial, "wb") as destination:
        shutil.copyfileobj(source, destination, length=1024 * 1024)
    rename_when_free(partial, target)
def main():
    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    missing = []

    with zipfile.ZipFile(config.ZIP_FILE) as archive:
        sizes = {item.filename: item.file_size for item in archive.infolist()}
        for subject in config.SUBJECTS:
            member = f"{config.ZIP_ROOT}/{subject}/{subject}.pkl"
            target = config.RAW_DIR / f"{subject}.pkl"

            if member not in sizes:
                print(f"{subject:<4} MISSING in the zip file")
                missing.append(subject)
                continue

            if target.exists() and target.stat().st_size == sizes[member]:
                status = "already extracted"
            else:
                extract_subject(archive, member, target)
                status = "extracted"
            print(f"{subject:<4} {sizes[member] / 1e9:.2f} GB  {status}", flush=True)

    n_subjects = len(config.SUBJECTS)
    print(f"Subjects available: {n_subjects - len(missing)} of {n_subjects}")
    if missing:
        print(f"Missing subjects: {', '.join(missing)}")


if __name__ == "__main__":
    main()