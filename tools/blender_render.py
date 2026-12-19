"""blender -b -P blender_render.py -- out_prefix dist obj1 [obj2...] : renders 4 views (workbench, texture colours)"""
import bpy, sys, math, mathutils
argv = sys.argv[sys.argv.index('--') + 1:]
prefix, dist, objs = argv[0], float(argv[1]), argv[2:]
bpy.ops.wm.read_factory_settings(use_empty=True)
for p in objs: bpy.ops.wm.obj_import(filepath=p, forward_axis='NEGATIVE_Z', up_axis='Y')
sc = bpy.context.scene
sc.render.engine = 'BLENDER_WORKBENCH'
sc.display.shading.color_type = 'TEXTURE'; sc.display.shading.light = 'STUDIO'
sc.display.shading.show_shadows = False
sc.render.resolution_x, sc.render.resolution_y = 1000, 600
world = bpy.data.worlds.new('w'); sc.world = world
cam = bpy.data.cameras.new('c'); co = bpy.data.objects.new('c', cam); sc.collection.objects.link(co); sc.camera = co
cam.clip_end = 50000
views = [(35, 12), (90, 5), (150, 15), (215, 30), (0, 80)]
for k, (az, el) in enumerate(views):
    a, e = math.radians(az), math.radians(el)
    pos = mathutils.Vector((dist * math.sin(a) * math.cos(e), -dist * math.cos(a) * math.cos(e), dist * math.sin(e) + 0.6))
    co.location = pos
    d = mathutils.Vector((0, 0, 0.6)) - pos
    co.rotation_euler = d.to_track_quat('-Z', 'Y').to_euler()
    sc.render.filepath = '%s_%d.png' % (prefix, k)
    bpy.ops.render.render(write_still=True)
