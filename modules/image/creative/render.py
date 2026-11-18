"""Rendu CPU d'une scène GLB autonome, avec cadrage sur ses maillages."""
import math
import sys

import bpy
from mathutils import Vector

source, destination = sys.argv[sys.argv.index("--") + 1:]
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=source)
scene = bpy.context.scene
points = [obj.matrix_world @ Vector(corner) for obj in scene.objects if obj.type == "MESH" for corner in obj.bound_box]
if not points:
    raise ValueError("La scène ne contient aucun maillage.")
low, high = [Vector([f(p[i] for p in points) for i in range(3)]) for f in (min, max)]
center, radius = (low + high) / 2, max((high - low).length / 2, 0.01)
camera_data = bpy.data.cameras.new("Caméra")
camera = bpy.data.objects.new("Caméra", camera_data)
scene.collection.objects.link(camera)
camera.location = center + Vector((1, -1.5, 1)).normalized() * radius * 4.5
camera.rotation_euler = (center - camera.location).to_track_quat("-Z", "Y").to_euler()
camera_data.clip_start, camera_data.clip_end = radius / 100, radius * 20
scene.camera = camera
sun = bpy.data.lights.new("Soleil", type="SUN")
sun.energy, sun.angle = 3.0, math.radians(20)
light = bpy.data.objects.new("Soleil", sun)
scene.collection.objects.link(light)
light.rotation_euler = camera.rotation_euler
scene.world = bpy.data.worlds.new("Ambiance")
scene.world.color = (0.3, 0.3, 0.3)
scene.render.engine = "CYCLES"
scene.cycles.device, scene.cycles.samples = "CPU", 8
scene.render.resolution_x, scene.render.resolution_y, scene.render.resolution_percentage = 1280, 720, 100
scene.render.filepath = destination
bpy.ops.render.render(write_still=True)
