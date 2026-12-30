"""AWS RoboMaker small warehouse world (SDF, MIT-0) -> Brio room: scene.xml (MJCF), report.json.
Each world model becomes one fixed top-level body; each connected piece of its collision
mesh becomes one box (its bounding box in the model's frame)."""
import sys, os, json, math, re
import xml.etree.ElementTree as ET
import numpy as np, trimesh

root, world, out = sys.argv[1], sys.argv[2], sys.argv[3]
tree = ET.parse(world)
objs = []
for m in tree.getroot().iter('model'):
    inc = m.find('include')
    if inc is None: continue
    uri = inc.find('uri').text.replace('model://', '')
    pose = [float(v) for v in (m.find('pose').text.split() if m.find('pose') is not None else '0 0 0 0 0 0'.split())]
    objs.append((m.get('name'), uri, pose))

def pieces(uri):
    sdf = ET.parse(os.path.join(root, 'models', uri, 'model.sdf')).getroot()
    out = []
    for col in sdf.iter('collision'):
        mesh = col.find('geometry/mesh')
        cpose = [float(v) for v in col.find('pose').text.split()] if col.find('pose') is not None else [0]*6
        if mesh is None:
            box = col.find('geometry/box/size')
            if box is not None:
                s = np.array([float(v) for v in box.text.split()])
                out.append((np.array(cpose[:3]) - s/2, np.array(cpose[:3]) + s/2))
            continue
        path = os.path.join(root, mesh.find('uri').text.replace('file://', '').replace('model://', 'models/'))
        scale = [float(v) for v in mesh.find('scale').text.split()] if mesh.find('scale') is not None else [1, 1, 1]
        sc = trimesh.load(path, force='scene')
        g = sc.to_geometry() if hasattr(sc, 'to_geometry') else sc.dump(concatenate=True)
        u = re.search(r'<unit[^>]*meter="([0-9.eE+-]+)"', open(path, errors='ignore').read(4000))
        if g.bounds[1].max() > 50 and u: g.apply_scale(float(u.group(1)))  # the loader left the file's centimetres
        g.apply_scale(scale)
        T = trimesh.transformations.euler_matrix(*cpose[3:]); T[:3, 3] = cpose[:3]
        g.apply_transform(T)
        for p in g.split(only_watertight=False):
            lo, hi = p.bounds
            out.append((lo, hi))
    return out

def merge(boxes, limit=12):
    # keep it small: drop slivers, then merge the smallest boxes into their nearest neighbour
    boxes = [(lo, hi) for lo, hi in boxes if np.all(hi - lo > 1e-4) or np.prod(np.maximum(hi - lo, 0.01)) > 1e-5]
    boxes = [(lo, np.maximum(hi, lo + 0.02)) for lo, hi in boxes]
    while len(boxes) > limit:
        vols = [np.prod(hi - lo) for lo, hi in boxes]
        i = int(np.argmin(vols)); lo, hi = boxes.pop(i); c = (lo + hi) / 2
        j = int(np.argmin([np.linalg.norm((l + h) / 2 - c) for l, h in boxes]))
        boxes[j] = (np.minimum(boxes[j][0], lo), np.maximum(boxes[j][1], hi))
    return boxes

colors = {'Shelf': '0.85 0.45 0.1 1', 'Wall': '0.75 0.75 0.72 1', 'Desk': '0.5 0.35 0.2 1', 'Clutter': '0.7 0.6 0.4 1',
          'Bucket': '0.2 0.4 0.8 1', 'Trash': '0.3 0.3 0.3 1', 'Pallet': '0.8 0.2 0.2 1'}
bodies, report, floor = [], [], None
for name, uri, pose, *pre in objs:
    x, y, z, r, p, yaw = pose
    short = re.sub('aws_robomaker_warehouse_', '', name).lower()
    if (uri and 'Lamp' in uri) or z > 5 or z < -1: continue
    bx = pre[0] if pre else pieces(uri)
    uri = uri or 'Wall'
    if not bx: continue
    lo = np.min([b[0] for b in bx], 0); hi = np.max([b[1] for b in bx], 0)
    if 'Ground' in uri or 'Roof' in uri:
        if 'Ground' in uri: floor = (lo + [x, y, 0], hi + [x, y, 0])
        continue
    if 'Wall' in uri and not pre:
        # one object per wall piece, or the walls' bounding box would fill the whole room
        for k, (l, h) in enumerate(merge(bx, 8)):
            print('wall piece', l.round(2), h.round(2))
            if (h - l)[0] > 3 and (h - l)[1] > 3: continue  # a slab (ceiling or floor), not a wall
            objs.append((f'wall_{k}', None, pose, [(l, h)]))
        continue
    bx = merge(bx)
    c = (lo + hi) / 2; size = hi - lo
    cy, sy = math.cos(yaw), math.sin(yaw)
    R = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    wc = R @ c + [x, y, z]
    # sit on the floor: nothing below z = 0
    dz = max(0.0, 0.001 - (wc[2] - size[2] / 2)); wc[2] += dz
    col = next((v for k, v in colors.items() if k in uri), '0.6 0.6 0.6 1')
    geoms = []
    for i, (l, h) in enumerate(bx):
        gc = (l + h) / 2 - c; gs = (h - l) / 2
        geoms.append(f'      <geom name="{short}_g{i}" type="box" pos="{gc[0]:.4f} {gc[1]:.4f} {gc[2]:.4f}" size="{gs[0]:.4f} {gs[1]:.4f} {gs[2]:.4f}" rgba="{col}"/>')
    bodies.append(f'    <body name="{short}" pos="{wc[0]:.4f} {wc[1]:.4f} {wc[2]:.4f}" quat="{math.cos(yaw/2):.6f} 0 0 {math.sin(yaw/2):.6f}">\n' + '\n'.join(geoms) + '\n    </body>')
    report.append({"name": short, "position": [round(float(v), 4) for v in wc], "size": [round(float(v), 4) for v in size],
                   "yaw": round(yaw, 6), "movable": False})

flo, fhi = floor if floor else (np.array([-12, -12, 0]), np.array([12, 12, 0]))
fc = (flo + fhi) / 2; fs = (fhi - flo) / 2 + 1.0
xml = f'''<mujoco model="small_warehouse">
  <!-- Stand-in for our own site: layout of the AWS RoboMaker Small Warehouse World
       (github.com/aws-robotics/aws-robomaker-small-warehouse-world, MIT-0), collision
       geometry as boxes. Metres, z up, floor top at z = 0. -->
  <compiler meshdir="assets" angle="radian"/>
  <option timestep="0.002"/>
  <visual><headlight ambient="0.5 0.5 0.5" diffuse="0.6 0.6 0.6"/></visual>
  <asset>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.55 0.55 0.55" rgb2="0.5 0.5 0.5" width="512" height="512"/>
    <material name="floor" texture="grid" texrepeat="10 10" reflectance="0.05"/>
  </asset>
  <worldbody>
    <light pos="0 0 8" dir="0 0 -1" diffuse="0.8 0.8 0.8"/>
    <geom name="floor" type="box" pos="{fc[0]:.3f} {fc[1]:.3f} -0.1" size="{fs[0]:.3f} {fs[1]:.3f} 0.1" material="floor" friction="1 0.005 0.0001"/>
''' + '\n'.join(bodies) + '''
  </worldbody>
</mujoco>
'''
os.makedirs(os.path.join(out, 'assets'), exist_ok=True)
open(os.path.join(out, 'assets', 'README.txt'), 'w').write('No meshes: every object is boxes in scene.xml.\n')
open(os.path.join(out, 'scene.xml'), 'w').write(xml)
json.dump({"objects": report}, open(os.path.join(out, 'report.json'), 'w'), indent=1)
print(len(report), 'objects', sum(b.count('<geom') for b in bodies), 'boxes; floor', flo, fhi)
for o in report: print(o['name'], o['position'], o['size'])
import mujoco
m = mujoco.MjModel.from_xml_path(os.path.join(out, 'scene.xml')); print('mujoco loads it: nbody', m.nbody, 'ngeom', m.ngeom)
