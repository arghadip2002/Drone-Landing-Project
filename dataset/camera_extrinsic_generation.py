
import bpy
from mathutils import Matrix
from pathlib import Path
import csv


# ============================================================
# CONFIGURATION
# ============================================================

DRONE_NAME = "Drone"

CAMERAS = [
    "Camera_0",
    "Camera_45",
    "Camera_90",
]

# Output file
OUTPUT_DIR = bpy.path.abspath("//Ship_Dataset_Main_YawRot")
OUTPUT_CSV = Path(OUTPUT_DIR) / "camera_extrinsics.csv"


# ============================================================
# CHECK OBJECTS
# ============================================================

drone = bpy.data.objects.get(DRONE_NAME)

if drone is None:
    raise ValueError(
        f"Drone object '{DRONE_NAME}' not found in Blender scene!"
    )

camera_objects = []

for camera_name in CAMERAS:

    camera = bpy.data.objects.get(camera_name)

    if camera is None:
        raise ValueError(
            f"Camera '{camera_name}' not found in Blender scene!"
        )

    camera_objects.append(camera)


# ============================================================
# UPDATE SCENE
# ============================================================

bpy.context.view_layer.update()


# ============================================================
# EXTRACT FIXED CAMERA-TO-DRONE EXTRINSICS
# ============================================================

camera_extrinsics = {}

csv_rows = []

for camera in camera_objects:

    # Transform of camera relative to drone body
    T_BC_blender = (
        drone.matrix_world.inverted()
        @ camera.matrix_world
    )

    camera_extrinsics[camera.name] = T_BC_blender.copy()

    position = T_BC_blender.translation
    quaternion = T_BC_blender.to_quaternion()
    rotation_matrix = T_BC_blender.to_3x3()

    print("\n" + "=" * 50)
    print(f"CAMERA: {camera.name}")
    print("=" * 50)

    print("\nPosition relative to Drone:")
    print(f"X = {position.x:.6f}")
    print(f"Y = {position.y:.6f}")
    print(f"Z = {position.z:.6f}")

    print("\nQuaternion (W, X, Y, Z):")
    print(
        f"{quaternion.w:.6f}, "
        f"{quaternion.x:.6f}, "
        f"{quaternion.y:.6f}, "
        f"{quaternion.z:.6f}"
    )

    print("\nRotation Matrix:")
    for row in rotation_matrix:
        print(
            f"{row[0]: .6f}  "
            f"{row[1]: .6f}  "
            f"{row[2]: .6f}"
        )

    print("\n4x4 Transformation Matrix:")
    for row in T_BC_blender:
        print(
            "  ".join(f"{value: .6f}" for value in row)
        )

    # Store values for CSV
    csv_rows.append([
        camera.name,
        position.x,
        position.y,
        position.z,
        quaternion.w,
        quaternion.x,
        quaternion.y,
        quaternion.z,
    ])


# ============================================================
# SAVE EXTRINSICS TO CSV
# ============================================================

with open(OUTPUT_CSV, "w", newline="") as file:

    writer = csv.writer(file)

    writer.writerow([
        "Camera_Name",
        "X",
        "Y",
        "Z",
        "QW",
        "QX",
        "QY",
        "QZ",
    ])

    writer.writerows(csv_rows)


# ============================================================
# COMPLETION
# ============================================================

print("\n" + "=" * 50)
print("CAMERA EXTRINSICS EXTRACTION COMPLETED")
print("=" * 50)

print(f"\nSaved CSV: {OUTPUT_CSV}")

print("\nNumber of cameras:", len(camera_extrinsics))
