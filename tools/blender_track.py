"""blender -b -P blender_track.py -- prefix track.obj cams.json"""
import bpy, sys, json, math, mathutils
argv = sys.argv[sys.argv.index('--') + 1:]
prefix, obj, camf = argv
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.wm.obj_import(filepath=obj, forward_axis='NEGATIVE_Z', up_axis='Y')
for m in bpy.data.materials:
    if not m.node_tree: continue
    m.use_backface_culling = True   # like AC
    b = m.node_tree.nodes.get('Principled BSDF')
    if b:
        b.inputs['Roughness'].default_value = 0.9
        b.inputs['Specular IOR Level'].default_value = 0.1
        if b.inputs['Alpha'].is_linked:
            m.surface_render_method = 'BLENDED' if 'shadow' in m.name else 'DITHERED'
            try: m.blend_method = 'CLIP'
            except Exception: pass
sc = bpy.context.scene
sc.render.engine = 'BLENDER_EEVEE'
sc.render.resolution_x, sc.render.resolution_y = 960, 540
w = bpy.data.worlds.new('w'); sc.world = w; w.use_nodes = True
bg = w.node_tree.nodes['Background']; bg.inputs[0].default_value = (0.55, 0.7, 0.95, 1); bg.inputs[1].default_value = 0.9
sun = bpy.data.lights.new('sun', 'SUN'); sun.energy = 4.0
so = bpy.data.objects.new('sun', sun); sc.collection.objects.link(so); so.rotation_euler = (math.radians(45), 0, math.radians(-40))
cam = bpy.data.cameras.new('c'); cam.clip_end = 40000; cam.clip_start = 0.3
co = bpy.data.objects.new('c', cam); sc.collection.objects.link(co); sc.camera = co
sc.view_settings.view_transform = 'Standard'
for k, c in enumerate(json.load(open(camf))):
    pos = mathutils.Vector(c['pos']); tgt = mathutils.Vector(c['tgt'])
    co.location = pos; co.rotation_euler = (tgt - pos).to_track_quat('-Z', 'Y').to_euler()
    cam.lens = c.get('lens', 24)
    sc.render.filepath = '%s_%d.png' % (prefix, k)
    bpy.ops.render.render(write_still=True)
