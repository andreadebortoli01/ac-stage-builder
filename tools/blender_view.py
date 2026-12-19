import bpy, sys
argv = sys.argv[sys.argv.index('--') + 1:]
for o in list(bpy.data.objects): bpy.data.objects.remove(o)
for p in argv:
    bpy.ops.wm.obj_import(filepath=p, forward_axis='NEGATIVE_Z', up_axis='Y')
for m in bpy.data.materials:
    if m.node_tree:
        b = m.node_tree.nodes.get('Principled BSDF')
        if b:
            b.inputs['Roughness'].default_value = 0.35
            if b.inputs['Alpha'].default_value < 1: m.surface_render_method = 'BLENDED'
            if b.inputs['Alpha'].is_linked: m.surface_render_method = 'DITHERED'
def setup():
    for a in bpy.context.screen.areas:
        if a.type == 'VIEW_3D':
            for s in a.spaces:
                if s.type == 'VIEW_3D': s.shading.type = 'MATERIAL'; s.clip_end = 40000; s.clip_start = 0.5
            with bpy.context.temp_override(area=a, region=[r for r in a.regions if r.type == 'WINDOW'][0]):
                bpy.ops.view3d.view_all()
    return None
bpy.app.timers.register(setup, first_interval=1.5)
