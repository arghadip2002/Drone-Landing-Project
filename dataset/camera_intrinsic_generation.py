
import bpy
from pathlib import Path


# ============================================================
# CONFIGURATION
# ============================================================

CAMERA_NAMES = [
    "Camera_0",
    "Camera_45",
    "Camera_90"
]

OUTPUT_DIR = bpy.path.abspath("//Ship_Dataset_Main_YawRot")


# ============================================================
# GET CAMERA INTRINSICS
# ============================================================

def get_camera_intrinsics(camera_name):

    scene = bpy.context.scene
    cam = bpy.data.objects.get(camera_name)

    if cam is None:
        raise ValueError(f"Camera not found: {camera_name}")

    data = cam.data

    width = (
        scene.render.resolution_x
        * scene.render.resolution_percentage / 100
    )

    height = (
        scene.render.resolution_y
        * scene.render.resolution_percentage / 100
    )

    sensor_fit = data.sensor_fit

    if sensor_fit == 'AUTO':
        sensor_fit = (
            'HORIZONTAL'
            if width * scene.render.pixel_aspect_x >=
               height * scene.render.pixel_aspect_y
            else 'VERTICAL'
        )

    if sensor_fit == 'HORIZONTAL':
        sensor_size = data.sensor_width
    else:
        sensor_size = data.sensor_height

    view_fac = (
        width
        if sensor_fit == 'HORIZONTAL'
        else height * scene.render.pixel_aspect_x
        / scene.render.pixel_aspect_y
    )

    fx = data.lens * view_fac / sensor_size

    fy = (
        fx * scene.render.pixel_aspect_x
        / scene.render.pixel_aspect_y
    )

    cx = width * 0.5 - data.shift_x * view_fac

    cy = (
        height * 0.5
        + data.shift_y * view_fac
        / (
            scene.render.pixel_aspect_x
            / scene.render.pixel_aspect_y
        )
    )

    return {
        "width": int(round(width)),
        "height": int(round(height)),
        "fx": fx,
        "fy": fy,
        "cx": cx,
        "cy": cy
    }


# ============================================================
# VERIFY IDENTICAL INTRINSICS
# ============================================================

def verify_intrinsics():

    reference = get_camera_intrinsics(CAMERA_NAMES[0])

    tolerance = 1e-6

    for camera_name in CAMERA_NAMES[1:]:

        current = get_camera_intrinsics(camera_name)

        for key in reference:

            if abs(reference[key] - current[key]) > tolerance:

                raise ValueError(
                    f"Intrinsic mismatch detected!\n"
                    f"Camera: {camera_name}\n"
                    f"Parameter: {key}\n"
                    f"Reference: {reference[key]}\n"
                    f"Current: {current[key]}"
                )

    print("All cameras have identical intrinsics.")

    return reference


# ============================================================
# SAVE COLMAP CAMERA FILE
# ============================================================

def save_colmap_cameras():

    params = verify_intrinsics()

    output_path = Path(OUTPUT_DIR)

    output_path.mkdir(
        parents=True,
        exist_ok=True
    )

    cameras_file = output_path / "cameras.txt"

    with open(cameras_file, "w") as file:

        file.write(
            "# Camera list with one line per camera:\n"
        )

        file.write(
            "# CAMERA_ID MODEL WIDTH HEIGHT PARAMS[]\n"
        )

        file.write(
            f"1 PINHOLE "
            f"{params['width']} "
            f"{params['height']} "
            f"{params['fx']:.12f} "
            f"{params['fy']:.12f} "
            f"{params['cx']:.12f} "
            f"{params['cy']:.12f}\n"
        )

    print("\nCOLMAP cameras.txt saved successfully!")
    print(cameras_file)


# ============================================================
# EXECUTION
# ============================================================

save_colmap_cameras()
