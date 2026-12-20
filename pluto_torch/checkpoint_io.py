"""Bounded hashing and independent, atomic publication of large checkpoints.

Darwin clonefile(2) has signature ``int clonefile(const char *, const char *,
int)`` and creates a distinct inode whose data blocks are copy-on-write. A
hardlink is unsuitable for latest.pt: writing through it would alter the
immutable version. Unsupported cloning falls back to a preflighted real copy.
"""
from pathlib import Path
import ctypes
import errno
import hashlib
import os
import shutil
import stat
import sys
import tempfile


CHUNK_BYTES=8*1024*1024
CLONE_UNSUPPORTED=frozenset((errno.ENOTSUP,errno.EOPNOTSUPP,errno.EXDEV,errno.ENOSYS))


def file_sha256(path,*,chunk_size=CHUNK_BYTES):
    """Hash a file in bounded chunks without materializing a checkpoint in RAM."""
    if type(chunk_size) is not int or chunk_size<1:raise ValueError('positive integer hash chunk size required')
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        while chunk:=stream.read(chunk_size):digest.update(chunk)
    return digest.hexdigest()


def _clonefile(source,destination):
    if sys.platform!='darwin':raise OSError(errno.ENOTSUP,'clonefile requires Darwin',str(destination))
    library=ctypes.CDLL(None,use_errno=True)
    try:clone=library.clonefile
    except AttributeError as exc:
        raise OSError(errno.ENOTSUP,'Darwin clonefile symbol is unavailable',str(destination)) from exc
    clone.argtypes=(ctypes.c_char_p,ctypes.c_char_p,ctypes.c_int)
    clone.restype=ctypes.c_int
    if clone(os.fsencode(source),os.fsencode(destination),0)!=0:
        code=ctypes.get_errno() or errno.EIO
        raise OSError(code,os.strerror(code),str(destination))


def _identity(info):
    return info.st_dev,info.st_ino,info.st_size,info.st_mtime_ns,info.st_ctime_ns


def _copy_file(source,destination,source_info,*,reserve_bytes=0):
    # Creating a new checkpoint must fit before the old latest is replaced.
    # The old file cannot be subtracted: readers retain it until publication.
    free=shutil.disk_usage(destination.parent).free
    if free<source_info.st_size+reserve_bytes:
        raise OSError(errno.ENOSPC,
            f'checkpoint copy requires {source_info.st_size} free bytes plus {reserve_bytes} reserved; only {free} available',str(destination))
    with source.open('rb') as incoming,destination.open('xb') as outgoing:
        shutil.copyfileobj(incoming,outgoing,length=CHUNK_BYTES)
        outgoing.flush();os.fsync(outgoing.fileno())
    os.chmod(destination,stat.S_IMODE(source_info.st_mode))


def publish_latest(source,destination,*,reserve_bytes=0):
    """Atomically publish an independent checkpoint, preserving existing latest.

    The source must remain immutable while publishing. Changes detected before
    commit abort the operation. Cloning errors indicating unsupported operation
    or a different volume permit a copy; ENOSPC, permissions, and other genuine
    failures propagate. All preparation occurs in a unique private directory on
    the destination filesystem, and only the final replacement changes latest.
    """
    if type(reserve_bytes) is not int or reserve_bytes<0:raise ValueError('nonnegative integer storage reserve required')
    source=Path(source).resolve(strict=True)
    destination=Path(destination)
    destination=destination.parent.resolve(strict=True)/destination.name
    if source==destination:raise ValueError('latest destination must differ from immutable source')
    before=source.stat()
    if not stat.S_ISREG(before.st_mode):raise ValueError('checkpoint source must be a regular file')
    with tempfile.TemporaryDirectory(prefix=f'.{destination.name}.publish-',dir=destination.parent) as directory:
        candidate=Path(directory)/'checkpoint'
        method='clonefile'
        try:_clonefile(source,candidate)
        except OSError as exc:
            if exc.errno not in CLONE_UNSUPPORTED:raise
            # clonefile is atomic, but remove partial output from a nonconforming
            # implementation before the exclusive real-copy creation.
            candidate.unlink(missing_ok=True)
            _copy_file(source,candidate,before,reserve_bytes=reserve_bytes);method='copy'
        after=source.stat();prepared=candidate.stat()
        if (prepared.st_dev,prepared.st_ino)==(after.st_dev,after.st_ino):
            raise RuntimeError('latest checkpoint must have an independent inode; hardlink rejected')
        if _identity(before)!=_identity(after):raise RuntimeError('checkpoint source changed during latest publication')
        if not stat.S_ISREG(prepared.st_mode) or prepared.st_size!=before.st_size:
            raise RuntimeError('prepared latest checkpoint size or file type differs from source')
        # Sync the cloned data/metadata before the sole publication mutation.
        # Copies were already synced, but this also checks the readable result.
        with candidate.open('rb') as stream:os.fsync(stream.fileno())
        report={'method':method,'bytes':prepared.st_size}
        os.replace(candidate,destination)
    return report


atomic_publish_latest=publish_latest
