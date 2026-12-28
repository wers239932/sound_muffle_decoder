"""Local-only, allowlisted existing dependency overlay; no installation or network.

This verifier contains no third-party package code. The owner-supplied overlay is
separate and must be sealed in the private run lock. Public release may include
versions/provenance only.
"""
import hashlib,json,os,stat
from pathlib import Path
from importlib.machinery import PathFinder
VERSIONS={'typing-extensions':'4.13.2','packaging':'25.0','colorama':'0.4.6'}
MANIFEST_SHA='362c04ad19611927e885a984e13052b0b3322d69ed8dfedc2b7615b6851953eb'
PACKAGE_FILES={
    'typing-extensions':{'typing_extensions.py'},
    'packaging':{'packaging/'+n for n in ('__init__.py','_elffile.py','_manylinux.py','_musllinux.py','_parser.py','_structures.py','_tokenizer.py','licenses/__init__.py','licenses/_spdx.py','markers.py','metadata.py','py.typed','requirements.py','specifiers.py','tags.py','utils.py','version.py')},
    'colorama':{'colorama/'+n for n in ('__init__.py','ansi.py','ansitowin32.py','initialise.py','win32.py','winterm.py')}}
for name,di,licenses in (('typing-extensions','typing_extensions-4.13.2.dist-info',('licenses/LICENSE',)),('packaging','packaging-25.0.dist-info',('licenses/LICENSE','licenses/LICENSE.APACHE','licenses/LICENSE.BSD')),('colorama','colorama-0.4.6.dist-info',('licenses/LICENSE.txt',))):
    PACKAGE_FILES[name]|={di+'/'+n for n in ('METADATA','WHEEL',*licenses)}
ALLOWED_NAMES=('typing_extensions','packaging','colorama')

def req(ok,msg):
    if not ok:raise ValueError(msg)

def hashfile(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def regular_path(p):
    return not p.is_symlink() and not (getattr(p.lstat(),'st_file_attributes',0)&0x400)

def verify_overlay(private_parent,expected_manifest_sha):
    """Only approved files enter the isolated interpreter, and only after byte verification."""
    root=Path(private_parent).resolve(strict=True)
    mpath=root/'dependency_overlay_v3_manifest_private.json'
    opath=root/'dependency_overlay_v3'
    req(regular_path(mpath) and regular_path(opath) and opath.is_dir(),'overlay_root')
    req(expected_manifest_sha==MANIFEST_SHA and hashfile(mpath)==expected_manifest_sha,'overlay_manifest_digest')
    m=json.loads(mpath.read_bytes())
    req(m['schema']==1 and m['versions']==VERSIONS and m['record_verified'] is True and tuple(m['allowed_top_level'])==ALLOWED_NAMES,'overlay_role')
    expected={rel:k for k,ss in PACKAGE_FILES.items() for rel in ss}
    req(set(m['files'])==set(expected),'overlay_whitelist')
    all_entries=list(opath.rglob('*'))
    req(all(regular_path(p) and p.resolve().is_relative_to(opath) for p in all_entries),'overlay_reparse_or_external_path')
    files={p.relative_to(opath).as_posix():p for p in all_entries if p.is_file()}
    req(set(files)==set(expected),'overlay_extra_or_missing_files')
    # No empty extra directories either.
    dirs={p.relative_to(opath).as_posix() for p in all_entries if p.is_dir()}
    allowed_dirs={Path(rel).parent.as_posix() for rel in expected if Path(rel).parent!=Path('.')}
    allowed_dirs|={q.as_posix() for rel in tuple(allowed_dirs) for q in Path(rel).parents if q!=Path('.')}
    req(dirs==allowed_dirs,'overlay_extra_or_missing_dirs')
    for rel,p in files.items():
        e=m['files'][rel]
        req(stat.S_ISREG(p.lstat().st_mode) and e['distribution']==expected[rel] and p.stat().st_size==e['size'] and hashfile(p)==e['sha256'],'overlay_file_digest')
    for name in ALLOWED_NAMES:
        spec=PathFinder.find_spec(name,[str(opath)])
        req(spec is not None and Path(spec.origin).resolve().is_relative_to(opath),'overlay_import_resolution')
    return opath
