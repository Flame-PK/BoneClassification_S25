"""

This script is based on https://github.com/panmari/stanford-shapenet-renderer/blob/master/render_blender.py

It has been modified to generate 200 views of a 3D object from various angles.



# Summary:

- Imports a 3D `.obj` file into Blender.

- Sets up a camera and rotates it around the object in a **spherical pattern**.

- Captures images from different viewpoints.

- Saves the images in a specified output folder.

- Uses Blender's render engine.



# Usage:

blender -b --python image_render.py -- --views <Number of images to generate> "<Input object>" --output_folder "<Output folder>" --shader <Shader to use>

Example: blender -b --python image_render.py -- --views
 25 "D:/Tuan Minh/purdue/Spring 2025/VIP 279/Bone Classification project/BoneClassification_S25/Deer_Bone_Dataset/Complete_Data/Box1/4270-29-6-tibia
-distal.obj" --output_folder "D:/Tuan Minh/purdue/Spring 2025/VIP 279/Bone Classification project/BoneClassification_S25/Deer_Bone_Dataset_Rendered/Tibia_Distal/4270-29-6-tibia-distal" --shader XRAY

"""

import argparse
import sys
import os
import math
import bpy
import numpy as np
# import mathutils
# from mathutils import Vector

# PARSE ARGUMENTS
parser = argparse.ArgumentParser(description='Render views of a 3D object from different angles.')
parser.add_argument('--views', type=int, default=1, help='Number of views to render.')
parser.add_argument('obj', type=str, help='Path to the OBJ file.')
parser.add_argument('--output_folder', type=str, default='./renders', help='Folder to save images.')
parser.add_argument('--resolution', type=int, default=600, help='Resolution of the images.')
parser.add_argument('--engine', type=str, default='BLENDER_EEVEE_NEXT', help='Rendering engine: CYCLES or BLENDER_EEVEE.')
parser.add_argument('--shader', type=str, default="ORIGINAL",
                    choices=["ORIGINAL", "DEPTH", "NORMAL_MAP", "SILHOUETTE", "XRAY", "AO"],
                    help="Choose which shader to render: ORIGINAL, DEPTH, NORMAL_MAP, SILHOUETTE, XRAY, or AO (default: ORIGINAL)")

args = parser.parse_args(sys.argv[sys.argv.index("--") + 1:])

# SETUP BLENDER SCENE
scene = bpy.context.scene
render = scene.render
render.engine = args.engine
render.image_settings.color_mode = 'RGBA'
render.image_settings.file_format = 'PNG'
render.resolution_x = args.resolution
render.resolution_y = args.resolution
render.resolution_percentage = 100
render.film_transparent = True  # Transparent background

# # ENABLE AMBIENT OCCLUSION FOR SOFT SHADOWS
# scene.world.light_settings.use_ambient_occlusion = True
# scene.world.light_settings.ao_factor = 0.7

# CLEAR DEFAULT OBJECTS
bpy.ops.object.select_all(action='SELECT')
bpy.ops.object.delete()

# IMPORT OBJ FILE
bpy.ops.wm.obj_import(filepath=args.obj)
obj = bpy.context.selected_objects[0]

# MOVE THE OBJECT TO THE CENTER
obj.location = (0, 0, 0)
bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

# STORE ORIGINAL MATERIAL
original_material = obj.active_material

# GET BONE DIMENSIONS FROM BOUNDING BOX
matrix_world = np.array(obj.matrix_world)  # Convert to NumPy array

# GET BONE DIMENSIONS FROM BOUNDING BOX USING NUMPY
bbox_corners = np.array([matrix_world @ np.append(corner, [1]) for corner in obj.bound_box])[:, :3]

# Compute min/max for each axis
min_x, max_x = bbox_corners[:, 0].min(), bbox_corners[:, 0].max()
min_y, max_y = bbox_corners[:, 1].min(), bbox_corners[:, 1].max()
min_z, max_z = bbox_corners[:, 2].min(), bbox_corners[:, 2].max()

bone_length = max_x - min_x  # Longest axis
bone_width = max_y - min_y
bone_height = max_z - min_z

# COMPUTE IDEAL CAMERA DISTANCE BASED ON OBJECT SIZE
base_distance = max(bone_length, bone_width, bone_height) * 2.0  # Start with a safe default distance
# print(base_distance)
# CREATE AN EMPTY OBJECT TO ROTATE THE CAMERA AROUND
cam_empty = bpy.data.objects.new("Empty", None)
cam_empty.location = (0, 0, 0)
cam_empty.rotation_euler = (0, 0, 0)
bpy.context.scene.collection.objects.link(cam_empty)

# CREATE A CAMERA
bpy.ops.object.camera_add(location=(0, -base_distance, 0))
camera = bpy.context.object
camera.parent = cam_empty  # Attach camera to empty object
bpy.context.scene.camera = camera

# SET CAMERA TO TRACK OBJECT
cam_constraint = camera.constraints.new(type='TRACK_TO')
cam_constraint.target = cam_empty
cam_constraint.track_axis = 'TRACK_NEGATIVE_Z'
cam_constraint.up_axis = 'UP_Y'

# ADD A SUNLIGHT AT THE CORRECT POSITION
light_distance = 100  # 2× the camera distance (adjust if needed)

light_positions = [
    (light_distance, -light_distance, light_distance),   # Key light (main source)
    (-light_distance, light_distance, light_distance), # Fill light (soften shadows)
#    (-light_distance, light_distance, -light_distance), # Back light (depth and contrast)
    (0, 0, light_distance),  # Top light (overall brightness)
#    (0, 0, -light_distance)  # Bottom light (overall brightness)
]

for pos in light_positions:
    bpy.ops.object.light_add(type='SUN', location=pos)
    sun = bpy.context.object
    sun.data.energy = 7  # Adjust brightness (increase if too dark)
    sun.data.use_shadow = False  # Enable shadows for better contrast
    sun.data.shadow_soft_size = 2
    # Define rotation angles in radians (45 degrees in radians)
    angle_x = np.radians(45)  # Rotate around X-axis
    angle_y = np.radians(45)  # Rotate around Y-axis
    angle_z = np.radians(0)  # Rotate around Z-axis

    # Apply rotation using numpy
    sun.rotation_euler = (angle_x, angle_y, angle_z)

    # Add a fill light
    bpy.ops.object.light_add(type='SUN', location=(0, 0, 0))
    fill_light = bpy.context.object
    fill_light.data.energy = 3  # Lower energy for fill light

    # Rotate fill light in the opposite direction
    fill_light.rotation_euler = (-angle_x, -angle_y, angle_z)

# bpy.context.scene.eevee.shadow_method = 'ESM'  # Use Exponential Shadow Maps
# bpy.context.scene.eevee.shadow_cube_size = '4096'  # Higher resolution shadows
# bpy.context.scene.eevee.shadow_threshold = 0.02  # Reduce shadow contrast

# bpy.context.scene.world.use_nodes = True
# bg = bpy.context.scene.world.node_tree.nodes["Background"]
# bg.inputs[1].default_value = 3.0  # Increase brightness of world light


# CREATE OUTPUT DIRECTORY
os.makedirs(args.output_folder, exist_ok=True)
base_path = os.path.join(args.output_folder, "view")
# GENERATE 100 RENDERED VIEWS IN A SPHERICAL ORBIT
# print(args.views)
# horizontal_steps = int(math.sqrt(args.views))  # Number of horizontal angles
# vertical_steps = int(args.views / horizontal_steps)  # Number of vertical angles
# print(horizontal_steps)
# print(vertical_steps)

# for h in range(horizontal_steps):
#     for v in range(vertical_steps):
#         h_angle = (h / horizontal_steps) * 360  # Full 360° rotation
#         v_angle = ((v / vertical_steps) * 180) - 90  # Elevation from -90° to +90°
#
#         # Adjust camera distance dynamically based on the angle
#         angle_factor = abs(math.cos(math.radians(v_angle)))  # Closer when looking top-down
#         camera_distance = base_distance * (1.2 - 0.5 * angle_factor) # Adjust dynamically
#
#         # Compute camera position
#         cam_x = camera_distance * math.cos(math.radians(h_angle)) * math.cos(math.radians(v_angle))
#         cam_y = camera_distance * math.sin(math.radians(h_angle)) * math.cos(math.radians(v_angle))
#         cam_z = camera_distance * math.sin(math.radians(v_angle))
#
#         # Move camera
#         camera.location = (cam_x, cam_y, cam_z)
#
#         # Manually compute camera rotation to always face (0,0,0)
#         direction = np.array([0, 0, 0]) - np.array([cam_x, cam_y, cam_z])  # Vector from camera to origin
#         direction /= np.linalg.norm(direction)  # Normalize direction
#
#         # Compute yaw (horizontal rotation) and pitch (vertical rotation)
#         yaw = math.atan2(direction[1], direction[0])  # Rotation in XY plane
#         pitch = math.atan2(direction[2], math.sqrt(direction[0]**2 + direction[1]**2))  # Elevation angle
#
#         # Apply rotation (Blender uses Z-up coordinate system)
#         camera.rotation_euler = (-pitch, 0, -yaw)
#
#         # Compute correct FOV angle based on isosceles right triangle rule
#         fov_degrees = 45
#         fov_radians = math.radians(fov_degrees)
#
#         # Set camera to perspective mode and adjust settings
#         camera.data.type = 'PERSP'  # Ensure it's in perspective mode
#         camera.data.lens_unit = 'FOV'
#         camera.data.angle = fov_radians  # Set correct FOV
#
#         # Set render path
#         render_file_path = os.path.join(args.output_folder, f"view_{h:02d}_{v:02d}.png")
#         scene.render.filepath = render_file_path
#
#         # Render and save image
#         bpy.ops.render.render(write_still=True)

# MATERIAL SHADERS
def create_shader(shader_type):
    """Creates a material based on the specified shader type."""
    mat = bpy.data.materials.new(name=shader_type)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links

    # Clear existing nodes
    for node in nodes:
        nodes.remove(node)

    # Create Shader Output Node
    output_node = nodes.new(type="ShaderNodeOutputMaterial")
    output_node.location = (400, 0)

    if shader_type == "NORMAL_MAP":
        normal_node = nodes.new(type="ShaderNodeNormalMap")
        normal_node.location = (0, 0)
        links.new(normal_node.outputs[0], output_node.inputs[0])

    elif shader_type == "DEPTH":
        geometry_node = nodes.new(type="ShaderNodeNewGeometry")
        geometry_node.location = (0, 0)
        links.new(geometry_node.outputs["Position"], output_node.inputs["Surface"])

    elif shader_type == "SILHOUETTE":
        diffuse_node = nodes.new(type="ShaderNodeBsdfDiffuse")
        diffuse_node.inputs["Color"].default_value = (0, 0, 0, 1)  # Black silhouette
        diffuse_node.location = (0, 0)
        links.new(diffuse_node.outputs[0], output_node.inputs[0])

    elif shader_type == "XRAY":
        transparency_node = nodes.new(type="ShaderNodeBsdfTransparent")
        mix_node = nodes.new(type="ShaderNodeMixShader")
        diffuse_node = nodes.new(type="ShaderNodeBsdfDiffuse")

        transparency_node.location = (-200, 200)
        diffuse_node.location = (-200, -200)
        mix_node.location = (100, 0)

        links.new(transparency_node.outputs[0], mix_node.inputs[1])
        links.new(diffuse_node.outputs[0], mix_node.inputs[2])
        links.new(mix_node.outputs[0], output_node.inputs[0])


    elif shader_type == "AO":  # Ambient Occlusion Shader
        ao_node = nodes.new(type="ShaderNodeAmbientOcclusion")
        ao_node.location = (-200, 0)

        mix_node = nodes.new(type="ShaderNodeMixShader")
        mix_node.location = (50, 0)

        diffuse_node = nodes.new(type="ShaderNodeBsdfDiffuse")
        diffuse_node.location = (-200, -200)

        links.new(ao_node.outputs[0], mix_node.inputs[0])
        links.new(diffuse_node.outputs[0], mix_node.inputs[1])
        links.new(output_node.inputs[0], mix_node.outputs[0])

    return mat

# CREATE MATERIALS
normal_mat = create_shader("NORMAL_MAP")
depth_mat = create_shader("DEPTH")
silhouette_mat = create_shader("SILHOUETTE")
xray_mat = create_shader("XRAY")
ao_mat = create_shader("AO")

# CAMERA POSITIONS
def fibonacci_sphere(samples=1, radius=1.0):
    points = []
    phi = math.pi * (3. - math.sqrt(5.))

    for i in range(samples):
        y = 1 - (i / float(samples - 1)) * 2
        radius_xy = math.sqrt(1 - y * y)
        theta = phi * i

        x = math.cos(theta) * radius_xy
        z = math.sin(theta) * radius_xy

        points.append((x * radius, y * radius, z * radius))

    return points


camera_positions = fibonacci_sphere(samples=args.views, radius=base_distance)

# RENDER LOOP
for i, (cam_x, cam_y, cam_z) in enumerate(camera_positions):
    camera.location = (cam_x, cam_y, cam_z)

    # Compute camera orientation
    direction = np.array([0, 0, 0]) - np.array([cam_x, cam_y, cam_z])
    direction /= np.linalg.norm(direction)

    yaw = math.atan2(direction[1], direction[0])
    pitch = math.atan2(direction[2], np.sqrt(direction[0]**2 + direction[1]**2))

    camera.rotation_euler = (-pitch, 0, -yaw)

    # Determine file name based on shader type
    file_suffix = args.shader.lower()

    # Assign material based on shader type
    if args.shader == "ORIGINAL":
        obj.active_material = None  # Use default material
        render.filepath = f"{base_path}_{i:03d}.png"
        bpy.ops.render.render(write_still=True)

    if args.shader == "NORMAL_MAP":
        obj.active_material = normal_mat
        obj.data.materials.clear()  # Remove existing materials
        obj.data.materials.append(normal_mat)  # Apply new material
        render.filepath = f"{base_path}_{i:03d}_normal_map.png"
        bpy.ops.render.render(write_still=True)

    if args.shader == "DEPTH":
        obj.active_material = depth_mat
        obj.data.materials.clear()
        obj.data.materials.append(depth_mat)
        render.filepath = f"{base_path}_{i:03d}_depth.png"
        bpy.ops.render.render(write_still=True)

    if args.shader == "SILHOUETTE":
        obj.active_material = silhouette_mat
        obj.data.materials.clear()
        obj.data.materials.append(silhouette_mat)
        render.filepath = f"{base_path}_{i:03d}_silhouette.png"
        bpy.ops.render.render(write_still=True)

    if args.shader == "XRAY":
        obj.active_material = xray_mat
        obj.data.materials.clear()
        obj.data.materials.append(xray_mat)
        render.filepath = f"{base_path}_{i:03d}_xray.png"
        bpy.ops.render.render(write_still=True)

    if args.shader == "AO":  # Ambient Occlusion Rendering
        obj.active_material = ao_mat
        obj.data.materials.clear()
        obj.data.materials.append(ao_mat)
        render.filepath = f"{base_path}_{i:03d}_ao.png"
        bpy.ops.render.render(write_still=True)

print("Rendering completed!")