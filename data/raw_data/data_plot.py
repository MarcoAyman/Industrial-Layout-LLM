import os
import json
import matplotlib.pyplot as plt
import matplotlib.patches as patches

import sys

# Folder of layout JSON files to plot (default: the third base layout next to this script)
input_directory = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "third_layout")
# Function to plot a single layout
def plot_layout(layout, layout_id):
    # Extract total area dimensions
    total_width = layout["total_area"]["width"]
    total_height = layout["total_area"]["depth"]

    # Create the plot
    fig, ax = plt.subplots(figsize=(12, 10))
    ax.set_title(f"Layout {layout_id}", fontsize=16)
    ax.set_xlabel("X Coordinate", fontsize=14)
    ax.set_ylabel("Z Coordinate", fontsize=14)

    # Draw the boundary of the layout
    boundary = patches.Rectangle((0, 0), total_width, total_height, edgecolor='black', facecolor='none', lw=2)
    ax.add_patch(boundary)

    # Track added labels for the legend
    added_labels = set()

    # Plot objects
    for obj in layout["objects"]:
        object_type = obj["object_type"]
        area_width = obj["area"]["x"]
        area_height = obj["area"]["z"]
        for index, coord in enumerate(obj["object_coordinate"], start=1):
            x = coord["x"]
            z = coord["z"]
            # Draw a rectangle for each object
            rect = patches.Rectangle(
                (x, z), area_width, area_height,
                edgecolor='blue' if object_type == "Workbench" else 'green',
                facecolor='blue' if object_type == "Workbench" else 'green',
                alpha=0.5,
                label=object_type if object_type not in added_labels else None
            )
            ax.add_patch(rect)
            added_labels.add(object_type)
            # Add text label for the object dynamically (e.g., WB1, SH2)
            ax.text(x + area_width / 2, z + area_height / 2, f"{obj['id']}{index}",
                    fontsize=10, color="white", ha="center", va="center")

    # Adjust axis limits and aspect ratio
    ax.set_xlim(0, total_width)
    ax.set_ylim(0, total_height)
    ax.set_aspect('equal', adjustable='box')

    # Add a legend outside the plot
    ax.legend(loc='upper right', fontsize=12, frameon=True)

    # Add grid lines for reference
    ax.grid(True, linestyle='--', alpha=0.7)

    plt.tight_layout()
    plt.show()

# Process all JSON files in the directory
json_files = [f for f in os.listdir(input_directory) if f.endswith(".json")]

for i, json_file in enumerate(json_files, start=1):
    json_path = os.path.join(input_directory, json_file)
    with open(json_path, "r") as file:
        layout = json.load(file)
        plot_layout(layout, i)
