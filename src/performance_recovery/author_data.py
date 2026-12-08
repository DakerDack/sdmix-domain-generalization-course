"""Fetch the licensed official DSADS archive and reconstruct aligned NPYs locally."""
from pathlib import Path
import shutil
from urllib.request import urlopen
import numpy as np
from src.data.acquire import unpack, digest
from src.data.rebuild_dsads import read_segments
from src.training.author_check import snapshot
from .common import write


def main():
    snapshot()
    root=Path('.tools/recovery');root.mkdir(parents=True,exist_ok=True)
    archive=root/'dsads_256.zip'
    if not archive.exists():
        partial=archive.with_suffix('.zip.partial')
        with urlopen('https://archive.ics.uci.edu/static/public/256/daily+and+sports+activities.zip',timeout=60) as response,partial.open('wb') as stream:
            shutil.copyfileobj(response,stream, length=16384)
        if digest(partial)['sha256']!='f42ad7744ecf14151c9fa3a86dfb5b24de9d7cb7ffe956ef5de242983459c77e':
            raise ValueError('DSADS archive mismatch')
        partial.rename(archive)
    if digest(archive)['sha256']!='f42ad7744ecf14151c9fa3a86dfb5b24de9d7cb7ffe956ef5de242983459c77e':
        raise ValueError('DSADS archive mismatch')
    unpack(archive,root/'raw_dsads')
    for inner in (root/'raw_dsads').rglob('*.zip'):unpack(inner,inner.parent)
    marker,=(root/'raw_dsads').rglob('a01/p1/s01.txt')
    dest=root/'dsads/dsads'
    if dest.exists():raise FileExistsError('Preserve existing rebuild')
    x,y=read_segments(marker.parents[2]);dest.mkdir(parents=True)
    np.save(dest/'dsads_x.npy',x);np.save(dest/'dsads_y.npy',y)
    write(root/'acquisition/dsads.json',{'archive':digest(archive),'arrays':[digest(dest/('dsads_'+k+'.npy')) for k in ('x','y')],
          'segments':9120,'shape':list(x.shape),'labels_shape':list(y.shape),'license':'CC BY 4.0; UCI DOI 10.24432/C5C59F','original_npy_parity':'UNKNOWN'})
    print('PASS DSADS integrity/rebuild',x.shape,y.shape,flush=True)


if __name__=='__main__':main()
