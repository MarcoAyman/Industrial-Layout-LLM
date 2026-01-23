import os
import json
import random
from pathlib import Path

# --- DYNAMIC CONFIGURATION ---
# This automatically finds the directory where this script is located
BASE_DIR = Path(__file__).resolve().parent

# The name of your folder (e.g., "eighth_layout")
FOLDER_NAME = BASE_DIR.name 

NUM_LAYOUTS = 500 
BASE_LAYOUT_FILENAME = f"{FOLDER_NAME}_base_layout.json"

print(f"Running augmentation in: {BASE_DIR}")

# Range configurations
workbench_delta_x_range = (-175, 6)
workbench_delta_z_range = (-215, 90)
shelf_delta_x_range = (0, 30)
shelf_delta_z_range = (-75, 25)

# --- LOAD BASE LAYOUT ---
# We use / to join paths with pathlib (it's cleaner than os.path.join)
base_layout_path = BASE_DIR / BASE_LAYOUT_FILENAME

try:
    with open(base_layout_path, "r") as f:
        base_layout = json.load(f)
except FileNotFoundError:
    print(f"Error: {BASE_LAYOUT_FILENAME} not found in {BASE_DIR}")
    # Optional: print the directory contents to help debug
    print("Files found in directory:", os.listdir(BASE_DIR))
    exit(1)

# Used deltas set to ensure uniqueness
used_deltas = {
    "workbench": set(),
    "shelf": set()
}

# --- GENERATION LOOP ---
for i in range(1, NUM_LAYOUTS + 1):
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
    file_name = f"{FOLDER_NAME}_{i}.json"
    file_path = BASE_DIR / file_name
    
    with open(file_path, "w") as file:
        json.dump(layout, file, separators=(",", ":"))

print(f"Successfully generated {NUM_LAYOUTS} files in {BASE_DIR}")