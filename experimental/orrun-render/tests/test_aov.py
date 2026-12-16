"""Passes for compositing in Blender: light passes and light groups, data passes, Cryptomatte, and the
multilayer OpenEXR read back by OpenEXR and by Blender's own compositor."""

import textwrap

import numpy as np

from orrunrender.aov import crypto_hash, murmur3_32


def test_murmur3_known_values():
    assert murmur3_32(b"") == 0
    assert murmur3_32(b"hello") == 0x248BFA47
    assert murmur3_32(b"Hello, world!") == 0xC0363E43
    for name in ("box", "hero/body", "splats"):  # ids are never inf, NaN or denormal as float32
        f = np.array([crypto_hash(name)], dtype=np.uint32).view(np.float32)[0]
        assert np.isfinite(f) and (f == 0 or abs(f) >= np.finfo(np.float32).tiny)


BALL_ROWS = slice(11, 22)  # S.materials(48, 32): the balls' middle rows


BLENDER_COMPOSITE = textwrap.dedent('''
    import sys, json
    import bpy, numpy as np
    path, out, matte, w, h = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
    img = bpy.data.images.load(path)
    sc = bpy.context.scene
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.cycles.samples = 1
    sc.render.compositor_device = "CPU"
    sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = w, h, 100
    tree = bpy.data.node_groups.new("Comp", "CompositorNodeTree")
    sc.compositing_node_group = tree
    im = tree.nodes.new("CompositorNodeImage")
    im.image = img
    sockets = [o.name for o in im.outputs]
    cm = tree.nodes.new("CompositorNodeCryptomatteV2")
    cm.source = "IMAGE"
    cm.image = img
    cm.layer_name = "ViewLayer.CryptoObject"  # an error here = Blender did not find our Cryptomatte layers
    cm.matte_id = matte
    tree.links.new(im.outputs["Combined"], cm.inputs["Image"])
    go = tree.nodes.new("NodeGroupOutput")
    tree.interface.new_socket("Image", in_out="OUTPUT", socket_type="NodeSocketColor")
    tree.links.new(cm.outputs["Matte"], go.inputs[0])
    sc.render.filepath = out + ".exr"
    sc.render.image_settings.file_format = "OPEN_EXR"
    bpy.ops.render.render(write_still=True)
    r = bpy.data.images.load(out + ".exr")
    px = np.array(r.pixels[:], dtype=np.float32).reshape(h, w, 4)[::-1, :, 0]
    np.save(out + ".npy", px)
    open(out + ".json", "w").write(json.dumps({"sockets": sockets}))
''')


