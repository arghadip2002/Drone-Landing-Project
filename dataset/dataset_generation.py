
import bpy
import csv
import math
import re
from pathlib import Path
from mathutils import Matrix


# ============================================================
# CONFIGURATION
# ============================================================

SHIP_REFERENCE_NAME = "Ship_Reference"
DRONE_NAME = "Drone"

CAMERAS = [
    ("Camera_0", 0, "cam0"),
    ("Camera_45", 45, "cam45"),
    ("Camera_90", 90, "cam90"),
]

RADII = [10.0, 20.0, 40.0, 80.0]

AZIMUTH_START = 0
AZIMUTH_END = 360
AZIMUTH_STEP = 10

ELEVATION_START = 0
ELEVATION_END = 80
ELEVATION_STEP = 10

# Elevation limit when radius > 30
LARGE_RADIUS_ELEVATION_END = 50

OUTPUT_DIR = Path(
    bpy.path.abspath("//Ship_Dataset_Main_YawRot")
)

CSV_PATH = OUTPUT_DIR / "ground_truth.csv"

USE_GPU = True


# ============================================================
# CSV CONFIGURATION - 14 COLUMNS
# ============================================================

HEADER = [
    "Image_name",
    "Radius",
    "Azimuth",
    "Elevation",
    "X", "Y", "Z",
    "Roll", "Pitch", "Yaw",
    "QW", "QX", "QY", "QZ"
]


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def load_existing_records(csv_path, total_poses):

    """
    Read and validate the existing 14-column CSV.

    Existing records are preserved without modification.
    """

    records = {}

    if not csv_path.exists() or csv_path.stat().st_size == 0:
        return records

    with open(
        csv_path,
        "r",
        newline="",
        encoding="utf-8-sig"
    ) as f:

        reader = csv.DictReader(f)

        if reader.fieldnames != HEADER:

            raise ValueError(
                f"Unexpected CSV header: {reader.fieldnames}\n"
                f"Expected: {HEADER}"
            )

        for line_number, row in enumerate(reader, start=2):

            image_name = (row.get("Image_name") or "").strip()

            if not image_name:
                raise ValueError(
                    f"Missing Image_name at CSV line {line_number}"
                )

            match = re.fullmatch(
                r"pose_(\d{6})\.png",
                image_name
            )

            if not match:

                raise ValueError(
                    f"Invalid Image_name at line {line_number}: "
                    f"{image_name}"
                )

            pose_number = int(match.group(1))

            if pose_number >= total_poses:

                raise ValueError(
                    f"{image_name} is outside the configured "
                    f"dataset range."
                )

            if image_name in records:

                raise ValueError(
                    f"Duplicate CSV record: {image_name}"
                )

            # Validate all numerical values.
            try:

                for key in HEADER[1:]:

                    value = float(row[key])

                    if not math.isfinite(value):

                        raise ValueError(
                            f"Non-finite value in {key}"
                        )

            except (TypeError, ValueError, KeyError) as exc:

                raise ValueError(
                    f"Invalid data at CSV line {line_number}: "
                    f"{image_name} ({exc})"
                )

            # Validate quaternion normalization.
            q_values = [
                float(row[k])
                for k in ("QW", "QX", "QY", "QZ")
            ]

            q_norm = math.sqrt(
                sum(v * v for v in q_values)
            )

            if not (0.98 <= q_norm <= 1.02):

                raise ValueError(
                    f"Invalid quaternion at line {line_number}: "
                    f"{image_name}, norm={q_norm}"
                )

            # Validate image index and sampling metadata.
            records[image_name] = {
                key: row[key]
                for key in HEADER
            }

    return records


def make_ground_truth_record(
    image_name,
    world_matrix,
    radius,
    azimuth_deg,
    elevation_deg
):

    """
    Generate position, Euler angles, quaternion
    and sampling parameters from the drone pose.
    """

    position = world_matrix.translation

    rotation_euler = world_matrix.to_euler("XYZ")

    quaternion = world_matrix.to_quaternion()
    quaternion.normalize()

    return {

        "Image_name": image_name,

        "Radius": f"{radius:.6f}",
        "Azimuth": f"{azimuth_deg:.6f}",
        "Elevation": f"{elevation_deg:.6f}",

        "X": f"{position.x:.6f}",
        "Y": f"{position.y:.6f}",
        "Z": f"{position.z:.6f}",

        "Roll": f"{math.degrees(rotation_euler.x):.6f}",
        "Pitch": f"{math.degrees(rotation_euler.y):.6f}",
        "Yaw": f"{math.degrees(rotation_euler.z):.6f}",

        "QW": f"{quaternion.w:.6f}",
        "QX": f"{quaternion.x:.6f}",
        "QY": f"{quaternion.y:.6f}",
        "QZ": f"{quaternion.z:.6f}"
    }


def image_is_valid(image_path):

    return (
        image_path.exists()
        and image_path.is_file()
        and image_path.stat().st_size > 0
    )


# ============================================================
# VALIDATE CONFIGURATION AND OBJECTS
# ============================================================

if AZIMUTH_STEP <= 0 or ELEVATION_STEP <= 0:
    raise ValueError("Sampling steps must be positive.")

if AZIMUTH_END < AZIMUTH_START:
    raise ValueError("Invalid azimuth range.")

if ELEVATION_END < ELEVATION_START:
    raise ValueError("Invalid elevation range.")

if LARGE_RADIUS_ELEVATION_END < ELEVATION_START:
    raise ValueError("Invalid large-radius elevation range.")

if not RADII or any(radius <= 0 for radius in RADII):
    raise ValueError("All radii must be positive.")

if len(set(RADII)) != len(RADII):
    raise ValueError("Duplicate radius values are not allowed.")

if len({folder for _, _, folder in CAMERAS}) != len(CAMERAS):
    raise ValueError("Camera folder names must be unique.")

ship = bpy.data.objects.get(SHIP_REFERENCE_NAME)
drone = bpy.data.objects.get(DRONE_NAME)

if ship is None:
    raise ValueError(
        f"Cannot find object: {SHIP_REFERENCE_NAME}"
    )

if drone is None:
    raise ValueError(
        f"Cannot find object: {DRONE_NAME}"
    )

if drone.parent is not None:
    raise ValueError("Drone must be unparented.")

camera_objects = []

for camera_name, angle, folder_name in CAMERAS:

    camera = bpy.data.objects.get(camera_name)

    if camera is None or camera.type != "CAMERA":

        raise ValueError(
            f"Camera not found or invalid: {camera_name}"
        )

    camera_objects.append(
        (camera, angle, folder_name)
    )


# ============================================================
# PREPARE OUTPUT DIRECTORIES
# ============================================================

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

for camera, angle, folder_name in camera_objects:

    (OUTPUT_DIR / folder_name).mkdir(
        parents=True,
        exist_ok=True
    )

CSV_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# SCENE AND RENDER SETTINGS
# ============================================================

scene = bpy.context.scene

scene.render.engine = "CYCLES"

scene.cycles.device = (
    "GPU" if USE_GPU else "CPU"
)

scene.render.resolution_x = 1280
scene.render.resolution_y = 720
scene.render.resolution_percentage = 100

scene.render.image_settings.file_format = "PNG"
scene.render.image_settings.color_mode = "RGB"

scene.render.use_file_extension = True


# ============================================================
# SHIP REFERENCE POSITION
# ============================================================

bpy.context.view_layer.update()

target = ship.matrix_world.translation.copy()


# ============================================================
# CAMERA CONFIGURATION
# ============================================================

for camera, angle, folder_name in camera_objects:

    camera.parent = drone

    camera.matrix_parent_inverse = Matrix.Identity(4)

    camera.location = (0.0, 0.0, 0.0)

    camera.rotation_mode = "XYZ"

    camera.rotation_euler = (
        math.radians(angle),
        0.0,
        0.0
    )


# ============================================================
# SAMPLE ANGLES AND BUILD POSE LIST
# ============================================================

azimuths = range(
    AZIMUTH_START,
    AZIMUTH_END + 1,
    AZIMUTH_STEP
)

sample_poses = []

for radius in RADII:

    if radius > 30:

        elevations = range(
            ELEVATION_START,
            LARGE_RADIUS_ELEVATION_END + 1,
            ELEVATION_STEP
        )

    else:

        elevations = range(
            ELEVATION_START,
            ELEVATION_END + 1,
            ELEVATION_STEP
        )

    for azimuth_deg in azimuths:

        for elevation_deg in elevations:

            sample_poses.append(
                (radius, azimuth_deg, elevation_deg)
            )


total_poses = len(sample_poses)

total_images = (
    total_poses * len(camera_objects)
)


# ============================================================
# READ EXISTING CSV
# ============================================================

existing_records = load_existing_records(
    CSV_PATH,
    total_poses
)


# ============================================================
# GENERATION INFORMATION
# ============================================================

print("\n==============================================")
print("SHIP DATASET GENERATION - RESUME MODE")
print("==============================================")

print(f"Ship reference: {tuple(target)}")
print(f"Radii: {RADII}")

for radius in RADII:

    elevation_limit = (
        LARGE_RADIUS_ELEVATION_END
        if radius > 30
        else ELEVATION_END
    )

    print(
        f"Radius {radius}: Elevation "
        f"{ELEVATION_START} to {elevation_limit}"
    )

print(f"Total poses: {total_poses}")
print(f"Total images: {total_images}")

print(f"Existing CSV records: {len(existing_records)}")

print(f"CSV: {CSV_PATH}")
print(f"Output: {OUTPUT_DIR}")


# ============================================================
# GENERATE / RESUME DATASET
# ============================================================

new_records = 0
rendered_images = 0
skipped_images = 0

pose_index = 0

csv_mode = (
    "a"
    if CSV_PATH.exists() and CSV_PATH.stat().st_size > 0
    else "w"
)

with open(
    CSV_PATH,
    csv_mode,
    newline="",
    encoding="utf-8"
) as csv_file:

    writer = csv.DictWriter(
        csv_file,
        fieldnames=HEADER
    )

    if csv_mode == "w":

        writer.writeheader()
        csv_file.flush()

    for radius in RADII:

        print(f"\nStarting radius: {radius}")

        # --------------------------------------------
        # RADIUS-DEPENDENT ELEVATION
        # --------------------------------------------

        if radius > 30:

            elevations = range(
                ELEVATION_START,
                LARGE_RADIUS_ELEVATION_END + 1,
                ELEVATION_STEP
            )

        else:

            elevations = range(
                ELEVATION_START,
                ELEVATION_END + 1,
                ELEVATION_STEP
            )

        print(
            f"Elevation range: "
            f"{ELEVATION_START} to {elevations[-1]}"
        )

        for azimuth_deg in azimuths:

            azimuth = math.radians(azimuth_deg)

            for elevation_deg in elevations:

                elevation = math.radians(elevation_deg)

                image_name = (
                    f"pose_{pose_index:06d}.png"
                )

                # --------------------------------------------
                # DRONE POSITION
                # --------------------------------------------

                drone_x = (
                    target.x
                    + radius
                    * math.cos(elevation)
                    * math.cos(azimuth)
                )

                drone_y = (
                    target.y
                    + radius
                    * math.cos(elevation)
                    * math.sin(azimuth)
                )

                drone_z = (
                    target.z
                    + radius * math.sin(elevation)
                )

                drone.location = (
                    drone_x,
                    drone_y,
                    drone_z
                )

                # --------------------------------------------
                # DRONE ORIENTATION - YAW ONLY
                # --------------------------------------------

                dx = target.x - drone_x
                dy = target.y - drone_y

                yaw = math.atan2(dy, dx) - math.pi / 2

                drone.rotation_mode = "XYZ"

                drone.rotation_euler = (
                    0.0,
                    0.0,
                    yaw
                )

                # Update world transformation.
                bpy.context.view_layer.update()

                world_matrix = drone.matrix_world.copy()

                # --------------------------------------------
                # CHECK EXISTING CAMERA IMAGES
                # --------------------------------------------

                missing_cameras = []

                for camera, angle, folder_name in camera_objects:

                    image_path = (
                        OUTPUT_DIR
                        / folder_name
                        / image_name
                    )

                    if image_is_valid(image_path):

                        skipped_images += 1

                    else:

                        missing_cameras.append(
                            (camera, angle, image_path)
                        )

                # --------------------------------------------
                # RENDER ONLY MISSING IMAGES
                # --------------------------------------------

                for camera, angle, image_path in missing_cameras:

                    scene.camera = camera

                    scene.render.filepath = str(image_path)

                    bpy.ops.render.render(
                        write_still=True
                    )

                    if not image_is_valid(image_path):

                        raise RuntimeError(
                            f"Rendering failed: {image_path}"
                        )

                    rendered_images += 1

                # --------------------------------------------
                # UPDATE CSV ONLY IF RECORD IS MISSING
                # --------------------------------------------

                if image_name not in existing_records:

                    record = make_ground_truth_record(
                        image_name,
                        world_matrix,
                        radius,
                        azimuth_deg,
                        elevation_deg
                    )

                    writer.writerow(record)

                    # Save immediately after every record.
                    csv_file.flush()

                    existing_records[image_name] = record

                    new_records += 1

                # --------------------------------------------
                # PROGRESS
                # --------------------------------------------

                pose_index += 1

                if (
                    pose_index % 25 == 0
                    or pose_index == total_poses
                ):

                    print(
                        f"Processed {pose_index}/{total_poses} "
                        f"| New CSV records: {new_records} "
                        f"| Images rendered: {rendered_images} "
                        f"| Images skipped: {skipped_images}",
                        flush=True
                    )


# ============================================================
# FINAL REPORT
# ============================================================

print("\n==============================================")
print("DATASET GENERATION COMPLETE")
print("==============================================")

print(f"CSV: {CSV_PATH}")

print(
    f"Total CSV records: {len(existing_records)}"
)

print(f"New CSV records: {new_records}")

print(
    f"Newly rendered images: {rendered_images}"
)

print(
    f"Existing images skipped: {skipped_images}"
)

print(f"Expected total images: {total_images}")

print("CSV columns: 14")

print("Folders: cam0, cam45, cam90")

if len(existing_records) == total_poses:

    print("CSV record count matches expected dataset size.")

else:

    print(
        f"WARNING: Expected {total_poses} records, "
        f"found {len(existing_records)}."
    )

print("==============================================")
