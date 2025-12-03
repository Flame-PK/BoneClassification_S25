import os
import argparse
import subprocess

# Parse command-line arguments
parser = argparse.ArgumentParser(description="Batch render all .obj files and organize by class.")
parser.add_argument("--input_root", type=str, required=True,
                    help="Path to the input dataset (folder containing .obj files).")
parser.add_argument("--output_root", type=str, required=True,
                    help="Path to the output folder where rendered images will be saved.")
parser.add_argument("--render_script", type=str, required=True,
                    help="Path to the Blender rendering script (image_render.py).")
parser.add_argument("--views", type=int, default=25, help="Number of views to render per object.")
parser.add_argument("--shader", type=str, default="XRAY",
                    choices=["ORIGINAL", "DEPTH", "NORMAL_MAP", "SILHOUETTE", "XRAY", "AO"],
                    help="Shader to apply for rendering.")

args = parser.parse_args()

# Define object classes based on filenames
CLASS_MAP = {
    "tibia-distal": "Tibia_Distal",
    "radius-proximal": "Radius_Proximal"
}

# Get all .obj files in the dataset
obj_files = []
for root, _, files in os.walk(args.input_root):
    for file in files:
        if file.endswith(".obj"):
            obj_files.append(os.path.join(root, file))

# Process each .obj file
for obj_path in obj_files:
    print(f"Processing: {obj_path}")
    obj_filename = os.path.basename(obj_path)

    # Determine the class of the bone
    class_name = "Unknown_Class"
    for key, value in CLASS_MAP.items():
        if key in obj_filename.lower():
            class_name = value
            break

    # Define the output directory for this object
    bone_id = obj_filename.replace(".obj", "")
    output_folder = os.path.join(args.output_root, class_name, bone_id)
    os.makedirs(output_folder, exist_ok=True)

    # Run the image_render.py script for this object
    command = [
        "blender", "-b", "--python", args.render_script, "--",
        "--views", str(args.views),
        obj_path,
        "--output_folder", output_folder,
        "--shader", args.shader
    ]

    print(f"Rendering: {obj_filename} -> {output_folder}")
    subprocess.run(command)

print("Batch rendering completed for all objects!")
