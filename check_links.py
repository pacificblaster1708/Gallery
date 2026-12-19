"""Check live benchmark URLs and ScanObjectNN members without training or saving data."""
from pathlib import Path
import sys
import time
import urllib.request
import urllib.parse
import zipfile
import zlib

from sources import MODEL, SCANS
from scan import RemoteArchive, MEMBERS
from gesture import ARCHIVES, download_urls
from datasets import AUDIO_URL, CHECK

# Sizes of the same public gzip files pinned by the MD5 checks in datasets.py.
AUDIO_BYTES={'shd_train':130839480,'shd_test':38137408,
             'ssc_train':1189043998,'ssc_test':323314788}
HDF5=b'\x89HDF\r\n\x1a\n'

def check_gzip(url,size,audio=False):
    headers={'Accept-Encoding':'identity'}
    if not audio:headers['Range']='bytes=0-'
    req=urllib.request.Request(url,headers=headers)
    with urllib.request.urlopen(req,timeout=50) as r:
        host=urllib.parse.urlsplit(r.geturl()).hostname
        if r.status==206:
            if r.headers.get('Content-Range')!=f'bytes 0-{size-1}/{size}':
                raise ValueError('unexpected release size or partial range')
        elif r.status!=200:
            raise ValueError('unexpected HTTP status '+str(r.status))
        length=r.headers.get('Content-Length')
        if length and int(length)!=size:raise ValueError('unexpected archive size')
        sample=r.read(16384)
    if not sample.startswith(b'\x1f\x8b'):raise ValueError('expected gzip data')
    prefix=zlib.decompressobj(16+zlib.MAX_WBITS).decompress(sample,512)
    if len(prefix)<512:raise ValueError('short archive prefix')
    if audio:
        if not prefix.startswith(HDF5):raise ValueError('expected an HDF5 file')
    elif prefix[257:262]!=b'ustar':
        raise ValueError('expected a tar archive')
    return f'{host}, valid archive prefix, {size:,} expected bytes'

def check_scan():
    verified=0
    with RemoteArchive() as remote,zipfile.ZipFile(remote) as archive:
        for key,(folder,variant) in SCANS.items():
            suffix='_objectdataset'+('_augmentedrot_scale75' if variant=='pb' else '')+'.h5'
            for split,expected in zip(('training','test'),MEMBERS[key],strict=True):
                name=f'h5_files/{folder}/{split}{suffix}'
                item=archive.getinfo(name)
                if (item.file_size,item.CRC)!=expected:raise ValueError('changed member '+name)
                with archive.open(item) as f:
                    if f.read(len(HDF5))!=HDF5:raise ValueError('wrong HDF5 prefix '+name)
                verified+=1
    return f'{verified} HDF5 members with matching ZIP sizes, CRC entries and file signatures'

def verify(study):
    failed=[]
    def run(label,fn,*args):
        for attempt in range(2):
            try:
                print('OK',label,fn(*args),flush=True)
                return True
            except (OSError,ValueError,zlib.error,zipfile.BadZipFile,KeyError) as ex:
                if attempt==0:
                    time.sleep(2)
                    continue
                print('UNAVAILABLE',label,type(ex).__name__,str(ex)[:160],flush=True)
        return False
    if study in ('gallery','meter'):
        if not run('ModelNet10/40',check_gzip,MODEL[0],MODEL[1]):failed.append('ModelNet')
        if not run('ScanObjectNN',check_scan):failed.append('ScanObjectNN')
    if study in ('meter','refine'):
        for key in CHECK:
            if not run(key,check_gzip,AUDIO_URL+key+'.h5.gz',AUDIO_BYTES[key],True):
                failed.append(key)
        for split,(name,size,_) in ARCHIVES.items():
            routes=[run('DVS '+split+' route '+str(i+1),check_gzip,url,size)
                    for i,url in enumerate(download_urls(name))]
            if not any(routes):failed.append('DVS '+split)
    if failed:raise SystemExit('Unavailable datasets: '+', '.join(failed)+'. See DATA.md for offline staging.')
    print('All required datasets have a live route. Preparation verifies file contents and checksums.')

if __name__=='__main__':
    study=Path(__file__).with_name('STUDY').read_text(encoding='utf8').strip()
    if study not in ('gallery','meter','refine'):sys.exit('Invalid STUDY file')
    verify(study)
