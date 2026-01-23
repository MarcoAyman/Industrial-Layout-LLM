import os
import json
import random
from pathlib import Path

# --- DYNAMIC CONFIGURATION ---
# This finds the directory where THIS script is currently saved
BASE_DIR = Path(__file__).resolve().parent

# This detects the folder name automatically (e.g., 'First_layout')
FOLDER_NAME = BASE_DIR.name

NUM_LAYOUTS = 500 
# This builds the filename dynamically: "First_layout_base_layout.json"
BASE_LAYOUT_FILENAME = f"{FOLDER_NAME}_base_layout.json"

# Range configurations
workbench_delta_x_range = (0, 135)
workbench_delta_z_range = (-100, 128)
shelf_delta_x_range = (0, 40)
shelf_delta_z_range = (-9, 80)

# --- LOAD BASE LAYOUT ---
# Using / for path joining is safer across Windows and Linux
base_layout_path = BASE_DIR / BASE_LAYOUT_FILENAME

try:
    with open(base_layout_path, "r") as f:
        base_layout = json.load(f)
except FileNotFoundError:
    print(f"Error: {BASE_LAYOUT_FILENAME} not found in {BASE_DIR}")
    # Helps you see what files are actually there if it fails
    print(f"Contents of {BASE_DIR}: {os.listdir(BASE_DIR)}")
    exit(1)

# Used deltas set to ensure uniqueness
used_deltas = {
    "workbench": set(),
    "shelf": set()
}

# --- GENERATION LOOP ---
for i in range(1, NUM_LAYOUTS + 1):
    # Create a deep copy of the base layout
    layout = json.loads(json.dumps(base_layout))

    # Generate unique deltas for workbenches
    while True:
        wb_dx = random.randint(*workbench_delta_x_range)
        wb_dz = random.randint(*workbench_delta_z_range)
        if (wb_dx, wb_dz) not in used_deltas["workbench"]:
            used_deltas["workbench"].add((wb_dx, wb_dz))
            break

    # Update workbench coordinates
    for coord in layout["objects"][0]["object_coordinate"]:
        coord["x"] += wb_dx
        coord["z"] += wb_dz

    # Generate unique deltas for shelves
    while True:
        sh_dx = random.randint(*shelf_delta_x_range)
        sh_dz = random.randint(*shelf_delta_z_range)
        if (sh_dx, sh_dz) not in used_deltas["shelf"]:
            used_deltas["shelf"].add((sh_dx, sh_dz))
            break

    # Update shelf coordinates
    for coord in layout["objects"][1]["object_coordinate"]:
        coord["x"] += sh_dx
        coord["z"] += sh_dz

    # --- SAVE JSON FILE ---
    # Result: First_layout_1.json, First_layout_2.json, etc.
    file_name = f"{FOLDER_NAME}_{i}.json"
    file_path = BASE_DIR / file_name
    
    with open(file_path, "w") as file:
        json.dump(layout, file, separators=(",", ":"))

print(f"Generated {NUM_LAYOUTS} JSON layout files in {BASE_DIR}")