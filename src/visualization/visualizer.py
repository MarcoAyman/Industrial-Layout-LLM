import matplotlib.pyplot as plt
import matplotlib.patches as patches
import os
import json
import numpy as np

class LayoutVisualizer:
    def __init__(self, output_dir):
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)
        
        # Professional color palette
        self.colors = {
            "workbench": "#4E79A7",  # Steel Blue
            "shelf": "#F28E2B",      # Orange
            "gate": "#E15759",       # Red
            "default": "#BAB0AC"     # Grey
        }

    def _draw_object(self, ax, obj):
        """Helper to draw a single object on the given axis."""
        obj_type = obj.get("object_type", "").lower()
        if not obj_type and "id" in obj:
            # Fallback if object_type is missing but ID exists (e.g. "WB")
            if "WB" in obj["id"]: obj_type = "workbench"
            elif "SH" in obj["id"]: obj_type = "shelf"
            
        color = self.colors.get(obj_type, self.colors["default"])
        
        # Dimensions
        w = obj.get("width", 0.1)
        d = obj.get("depth", 0.1)
        
        # Coordinates (List of positions for this object group)
        coords = obj.get("object_coordinate", [])
        
        for pos in coords:
            # Check for data integrity
            if not isinstance(pos, dict) or 'x' not in pos: continue
            
            x_center = pos['x']
            z_center = pos['z'] # In 2D top-down, Z is usually the Y-axis on the plot
            
            # Calculate bottom-left corner for Rectangle patch
            x0 = x_center - (w / 2)
            y0 = z_center - (d / 2)
            
            rect = patches.Rectangle(
                (x0, y0), w, d, 
                linewidth=1, 
                edgecolor='black', 
                facecolor=color, 
                alpha=0.8
            )
            ax.add_patch(rect)
            
            # Add label (optional, keeps it clean)
            # ax.text(x_center, z_center, obj_type[:2].upper(), 
            #         ha='center', va='center', fontsize=6, color='white')

    def _setup_axis(self, ax, title):
        """Standardizes the look of the plot."""
        ax.set_title(title, fontsize=10, fontweight='bold')
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect('equal')
        ax.grid(True, linestyle='--', alpha=0.3)
        ax.set_xticks([])
        ax.set_yticks([])
        
        # Draw Boundary
        boundary = patches.Rectangle((0,0), 1, 1, linewidth=2, edgecolor='black', facecolor='none')
        ax.add_patch(boundary)

    def compare_layouts(self, filename, ground_truth, generated_outputs):
        """
        Generates a figure comparing Ground Truth vs All Generated Samples.
        """
        num_gens = len(generated_outputs)
        cols = 1 + num_gens # 1 for GT + N for generations
        
        fig, axes = plt.subplots(1, cols, figsize=(5 * cols, 5))
        if cols == 1: axes = [axes] # Handle single plot case
        
        # 1. Plot Ground Truth
        self._setup_axis(axes[0], "Ground Truth")
        if ground_truth:
            for obj in ground_truth.get("objects", []):
                self._draw_object(axes[0], obj)
        else:
            axes[0].text(0.5, 0.5, "No GT Data", ha='center')

        # 2. Plot Generated Samples
        # Sort keys to ensure json_output1, json_output2 order
        sorted_keys = sorted(generated_outputs.keys())
        
        for i, key in enumerate(sorted_keys):
            ax = axes[i + 1]
            self._setup_axis(ax, f"Prediction ({key})")
            
            layout = generated_outputs[key]
            if layout and isinstance(layout, dict):
                for obj in layout.get("objects", []):
                    self._draw_object(ax, obj)
            else:
                ax.text(0.5, 0.5, "Invalid JSON", ha='center', color='red')

        # Create a shared legend
        handles = [
            patches.Patch(color=self.colors["workbench"], label='Workbench'),
            patches.Patch(color=self.colors["shelf"], label='Shelf')
        ]
        fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(0.5, 1.05), ncol=3)
        
        plt.tight_layout()
        
        # Save
        save_path = os.path.join(self.output_dir, f"{filename.replace('.json', '.png')}")
        plt.savefig(save_path, bbox_inches='tight', dpi=150)
        plt.close(fig)
        print(f"Saved visualization: {save_path}")
