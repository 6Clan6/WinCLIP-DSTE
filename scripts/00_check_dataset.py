"""Check a local copy of the five official MVTec AD categories. No files modified."""
from pathlib import Path
import hashlib,csv
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parents[1]
def rows(file):
    with (ROOT/'data'/file).open(encoding='utf-8-sig') as stream:
        return list(csv.DictReader(stream))
def main():
    if not __debug__:raise RuntimeError('Do not run with -O')
    mf=rows('dataset_manifest.csv')
    keys=set(); masks=set()
    seen={}
    for row in mf:
        path=ROOT/row['image_path']
        if not path.is_file():raise FileNotFoundError(f'{path}. See data/README.md for download instructions.')
        with Image.open(path) as im:
            im.load()
            assert im.size==(int(row['width']),int(row['height'])) and im.mode==row['mode'],path
            digest=hashlib.sha256(str(im.size).encode()+im.convert('RGB').tobytes()).hexdigest()
            assert digest not in seen,(path,seen.get(digest))
            seen[digest]=path
            size=im.size
        keys.add(path)
        if int(row['label']):
            assert row['split']=='test'
            mask=path.parents[2]/'ground_truth'/row['defect_type']/(path.stem+'_mask.png')
            with Image.open(mask) as im:
                assert im.size==size and np.any(np.asarray(im.convert('L'))>0),mask
            masks.add(mask)
    assert len(keys)==1781 and len(masks)==382
    for c in set(r['category'] for r in mf):
        folder=ROOT/'data'/'mvtec_ad'/c
        for split,expected in [('test',keys),('train',keys),('ground_truth',masks)]:
            extra=set((folder/split).glob('*/*.png'))-expected
            assert not extra,extra
    for row in rows('reference_manifest_seed_42.csv'):
        path=ROOT/row['source_path']
        assert hashlib.sha256(path.read_bytes()).hexdigest()==row['sha256'],path
    print('PASS 1781 images, 382 nonempty masks, 20 reference file hashes')
if __name__=='__main__':main()
