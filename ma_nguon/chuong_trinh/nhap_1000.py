from pathlib import Path
import tempfile
import zipfile
import shutil
from kiem_tra_du_lieu_chia_se import ROOT, check

def import_zip(archive, parent):
    parent = Path(parent)
    parent.mkdir(exist_ok=True, parents=True)
    target = parent / 'pklot_1000'
    if target.exists():
        check(target)
        return target
    with tempfile.TemporaryDirectory(dir=parent) as tmp, zipfile.ZipFile(archive) as z:
        files = [(i, i.filename.replace(chr(92), '/')) for i in z.infolist() if not i.is_dir()]
        names = [n for _, n in files if n.split('/')[-2:] == ['pklot_1000','nhan.json'] and '__MACOSX' not in n.split('/')]
        if len(names)!=1:
            raise ValueError('ZIP cần đúng một pklot_1000/nhan.json.')
        prefix = names[0][:-len('nhan.json')]
        staging = Path(tmp)/'pklot_1000'
        for info, name in files:
            if not name.startswith(prefix): continue
            rel = name[len(prefix):]
            if rel!='nhan.json' and not rel.startswith('anh/'): continue
            if ':' in rel or any(p in ('','.','..') for p in rel.split('/')):
                raise ValueError('Tên tệp không hợp lệ')
            path = staging/rel
            path.parent.mkdir(parents=True,exist_ok=True)
            with z.open(info) as src, path.open('xb') as dst:
                shutil.copyfileobj(src,dst)
        check(staging)
        staging.rename(target)
    return target

if __name__=='__main__':
    try:
        parent=ROOT/'du_lieu'
        if (parent/'pklot_1000').exists():
            check(parent/'pklot_1000')
        else:
            path=input('Dan duong dan den du_lieu.zip, sau do nhan Enter: ').strip().strip('"')
            import_zip(path,parent)
    except Exception as e:
        print('Lỗi:',e)
        raise SystemExit(1)
