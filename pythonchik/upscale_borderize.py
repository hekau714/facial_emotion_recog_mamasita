import cv2
from pathlib import Path
from tqdm import tqdm

DATASET_PATH="./datasets/samithsachidanandan/human-face-emotions/versions/2/Data"
SAVE_PATH='./datasets/upscaled_borderized'
EXTS = {".png"}

def upscale_borderize(img, pad=14, size=256):
    img = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    img = cv2.resize(img, (size, size), interpolation=cv2.INTER_CUBIC)
    img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    return img

def main():

    src_root, dst_root = Path(DATASET_PATH), Path(SAVE_PATH)
    stats = {}


    for cls_dir in sorted([p for p in src_root.iterdir() if p.is_dir()]):
        label = cls_dir.name
        out_dir = dst_root / label
        out_dir.mkdir(parents=True, exist_ok=True)

        files = [p for p in cls_dir.iterdir() if p.suffix.lower() in EXTS]
        ok, failed = 0, []

        for path in tqdm(files, desc=label):
            img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)

            if img is None or img.shape != (48, 48):
                failed.append(path.name)
                continue

            out = upscale_borderize(img)
            if cv2.imwrite(str(out_dir / f"{path.stem}.png"), out):
                ok += 1
            else:
                failed.append(path.name)
                
        stats[label] = (ok, failed)

    print("\nSummary")
    for label, (ok, failed) in stats.items():
        print(f"{label:10s} ok={ok:6d} failed={len(failed)}")
        if failed:
            print("   e.g.", failed[:5])

if __name__=="__main__":
    main()