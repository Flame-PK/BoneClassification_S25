# How to Use Script in Blender Easily  

## Description  
This guide explains how to run a Blender script without needing additional setups like PyCharm, VS Code, or manually configuring a Python interpreter.  

## Prerequisites  
- **Blender installed** on your system  
- **Required script downloaded**  
- **Windows PowerShell** (Run as Administrator)  

## Usage Instructions  

1. **Open Windows PowerShell** in Administrator mode.  

2. Run the following command, replacing placeholders with your actual file paths:  

    ```powershell
   & "Your Blender.exe Path" -b --python "Path to Your Script" -- --views 25 "Path to Your 3D Object" --output_folder "Path to Save Images" --shader "Type of Shader"

3. Example command:
    ```powershell
    & "D:\Blender\blender.exe" -b --python "D:\BoneClassification_S25\boneclassification_s25\render\image_render.py" -- --views 25 "D:\BoneClassification_S25\boneclassification_s25\Deer_Bone_Dataset\Complete_Data\Box1\4270-29-10-radius-proximal.obj" --output_folder "D:\BoneClassification_S25\boneclassification_s25\Deer_Bone_Dataset_Rendered\Tibia_Distal\4270-29-10-radius-proximal" --shader XRAY

4. After running the command, Blender will process your 3D object and store the rendered images in the specified output folder.
