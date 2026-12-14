#!/usr/bin/env python3
import argparse
import os
import shutil
import sys

import yaml

def find_yaml(src):
    if os.path.isfile(src):
        if not src.endswith(('.yaml', '.yml')):
            raise SystemExit('맵 YAML 이 아니다: %s' % src)
        return src
    if not os.path.isdir(src):
        raise SystemExit('그런 폴더가 없다: %s' % src)
    found = sorted(os.path.join(src, n) for n in os.listdir(src)
                   if n.endswith(('.yaml', '.yml')))
    if not found:
        raise SystemExit('%s 안에 맵 YAML 이 없다' % src)
    if len(found) > 1:
        raise SystemExit('%s 안에 YAML 이 여러 개다, 쓸 파일을 직접 지정한다: %s'
                         % (src, ', '.join(os.path.basename(f) for f in found)))
    return found[0]


def find_image(yaml_path, meta):
    base = os.path.dirname(os.path.abspath(yaml_path))
    named = meta.get('image')
    if isinstance(named, str):
        candidate = os.path.join(base, os.path.basename(named))
        if candidate.lower().endswith('.pgm') and os.path.isfile(candidate):
            return candidate
    images = sorted(os.path.join(base, n) for n in os.listdir(base)
                    if n.lower().endswith('.pgm') and os.path.isfile(os.path.join(base, n)))
    if len(images) == 1:
        return images[0]
    if not images:
        raise SystemExit('맵 이미지를 못 찾았다 (image: %r, %s 안에 PGM 파일 없음)'
                         % (named, base))
    raise SystemExit('이미지가 여러 개다, YAML 의 image 값을 맞춘 뒤 다시 실행한다: %s'
                     % ', '.join(os.path.basename(i) for i in images))


def copy_map(src, dest_dir):
    yaml_path = find_yaml(src)
    with open(yaml_path) as fh:
        meta = yaml.safe_load(fh)
    if not isinstance(meta, dict):
        raise SystemExit('맵 YAML 을 읽을 수 없다: %s' % yaml_path)
    for key in ('resolution', 'origin'):
        if key not in meta:
            raise SystemExit('맵 YAML 에 %s 가 없다: %s' % (key, yaml_path))
    image_path = find_image(yaml_path, meta)
    image_name = 'map.pgm'
    os.makedirs(dest_dir, exist_ok=True)
    out_image = os.path.join(dest_dir, image_name)
    out_yaml = os.path.join(dest_dir, 'map.yaml')
    meta['image'] = image_name
    if same_map(image_path, meta, out_image, out_yaml):
        # The same map is already installed (e.g. with a path computed in advance):
        # keep every byte, so the PASS recorded for it stays valid - but only if it
        # IS a valid PASS; a leftover global_path.npz from a failed build would make
        # rr skip the path step and then refuse to drive (review 12-14).
        if path_ready(dest_dir) is not True:
            stale = retire_stale_path(dest_dir)
            return {'yaml_in': yaml_path, 'image_in': image_path, 'yaml_out': out_yaml,
                    'image_out': out_image, 'resolution': meta['resolution'],
                    'origin': meta['origin'], 'stale': stale, 'unchanged': True}
        return {'yaml_in': yaml_path, 'image_in': image_path, 'yaml_out': out_yaml,
                'image_out': out_image, 'resolution': meta['resolution'],
                'origin': meta['origin'], 'stale': None, 'unchanged': True}
    if os.path.abspath(image_path) != os.path.abspath(out_image):
        shutil.copyfile(image_path, out_image)
    with open(out_yaml, 'w') as fh:
        try:
            yaml.safe_dump(meta, fh, default_flow_style=None, sort_keys=False,
                           allow_unicode=True)
        except TypeError:  # PyYAML < 5.1 (LIMO1 host, Ubuntu 18.04) has no sort_keys
            fh.seek(0)
            fh.truncate()
            yaml.safe_dump(meta, fh, default_flow_style=None, allow_unicode=True)
    stale = retire_stale_path(dest_dir)
    return {'yaml_in': yaml_path, 'image_in': image_path, 'yaml_out': out_yaml,
            'image_out': out_image, 'resolution': meta['resolution'],
            'origin': meta['origin'], 'stale': stale}


def same_map(image_path, meta, out_image, out_yaml):
    """True if out_image has the same bytes and out_yaml the same content."""
    try:
        with open(image_path, 'rb') as a, open(out_image, 'rb') as b:
            if a.read() != b.read():
                return False
        with open(out_yaml) as fh:
            return yaml.safe_load(fh) == meta
    except (OSError, yaml.YAMLError):
        return False


STALE = ('global_path.npz', '.path_session.json', 'start_pose.yaml')


def path_ready(dest_dir):
    """True if dest_dir holds a PASS path for exactly these map files, None if there
    is no path at all, otherwise the reason it is not usable."""
    if not os.path.exists(os.path.join(dest_dir, 'global_path.npz')):
        return None
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    try:
        import map_session
        map_session.require_ready(dest_dir)
    except Exception as exc:  # any failure means: do not trust the file
        return str(exc)
    return True


def retire_stale_path(dest_dir):
    """A new map makes the old route invalid; move it aside so rr builds a new one.

    Without this rr skips the path step (global_path.npz exists) and the race launch
    then refuses with 'map or trajectory changed after PASS'."""
    present = [n for n in STALE if os.path.exists(os.path.join(dest_dir, n))]
    if not present:
        return None
    import time
    old = os.path.join(dest_dir, 'old_' + time.strftime('%Y%m%d_%H%M%S'))
    os.makedirs(old, exist_ok=True)
    for name in present:
        shutil.move(os.path.join(dest_dir, name), os.path.join(old, name))
    return old


def main(argv=None):
    here = os.path.dirname(os.path.abspath(__file__))
    repo = os.path.abspath(os.path.join(here, '..', '..', '..'))
    parser = argparse.ArgumentParser()
    parser.add_argument('source')
    parser.add_argument('--map-name', default='exam')
    parser.add_argument('--repo', default=repo)
    args = parser.parse_args(argv)
    dest = os.path.join(args.repo, 'real/race/maps', args.map_name)
    done = copy_map(args.source, dest)
    print('맵 YAML   %s -> %s' % (done['yaml_in'], done['yaml_out']))
    print('맵 이미지 %s -> %s' % (done['image_in'], done['image_out']))
    if done.get('unchanged') and not done.get('stale'):
        print('같은 맵이 이미 설치돼 있다 — 파일과 미리 계산한 경로(PASS)를 그대로 둔다')
    if done.get('stale'):
        print('이전 경로 파일 -> %s (새 맵이라 rr 이 경로를 다시 만든다)' % done['stale'])
    print('image: %s, resolution %s, origin %s'
          % (os.path.basename(done['image_out']), done['resolution'], done['origin']))
    print('다음: ep (경로 계산) -> er (주행)')
    return 0


if __name__ == '__main__':
    sys.exit(main())
