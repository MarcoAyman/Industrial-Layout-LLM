import numpy as np
from typing import Dict, List, Any

class ConsistencyMetrics:
    """
    Implements Prompt Consistency Metrics (Section 5.2.1).
    """
    
    @staticmethod
    def calculate_noc(prompt_spec: Dict, gen_layout: Dict) -> float:
        """
        NOC: Number of Objects Consistency (thesis Eq. 5.1).
        Formula: |N_gen - N_prompt| / N_prompt, computed only when the prompt states the count.
        N_prompt is the prompt's "total_object"; if that field is masked, the count is skipped
        (NaN), as in the thesis. Masked per-object counts are never counted as 1.
        Returns: Error rate (0.0 is perfect consistency), or NaN when the count is masked.
        """
        try:
            n_prompt = prompt_spec.get("total_object")
            if not isinstance(n_prompt, (int, float)) or n_prompt <= 0:
                return float("nan")

            # Generated count: each object's "object_count", else the number of its coordinates
            n_gen = 0
            for obj in gen_layout.get("objects", []):
                count = obj.get("object_count")
                if not isinstance(count, (int, float)):
                    count = len(obj.get("object_coordinate", []))
                n_gen += count

            return abs(n_gen - n_prompt) / n_prompt
        except Exception:
            return float("nan")

    @staticmethod
    def calculate_tac(prompt_spec: Dict, gen_layout: Dict) -> float:
        """
        TAC: Total Area Consistency.
        Formula: 1 - (|A_gen - A_prompt| / A_prompt)
        Returns: Accuracy score (1.0 is perfect).
        """
        try:
            p_area = prompt_spec.get("total_area", {})
            g_area = gen_layout.get("total_area", {})
            
            area_p = p_area.get("width", 0) * p_area.get("depth", 0)
            area_g = g_area.get("width", 0) * g_area.get("depth", 0)
            
            if area_p <= 0: return 0.0
            
            score = 1 - (abs(area_g - area_p) / area_p)
            return max(0.0, score)
        except:
            return 0.0

    @staticmethod
    def calculate_odc(prompt_spec: Dict, gen_layout: Dict) -> float:
        """
        ODC: Object Dimension Consistency.
        Formula: |O_dim - P_dim| / P_dim
        """
        errors = []
        
        # Map prompt objects by ID or Type to generated objects
        # Simplified: We compare objects of the same type sequentially
        p_objs = prompt_spec.get("objects", [])
        g_objs = gen_layout.get("objects", [])
        
        for p_obj in p_objs:
            # Find matching generated objects (simplified matching logic)
            p_type = p_obj.get("object_type", "").lower()
            if not p_type and "id" in p_obj: p_type = "workbench" if "WB" in p_obj["id"] else "shelf" # Fallback
            
            matches = [g for g in g_objs if g.get("object_type", "").lower() == p_type]
            
            if not matches:
                continue # If masked or missing, we skip

            # Compare dimensions for the first match found (Heuristic)
            # In a full system, you might use the Hungarian algorithm for optimal matching
            g_obj = matches[0] 
            
            for dim in ["width", "depth"]:
                if dim in p_obj and p_obj[dim] > 0:
                    p_val = p_obj[dim]
                    g_val = g_obj.get(dim, 0)
                    error = abs(g_val - p_val) / p_val
                    errors.append(error)

        if not errors:
            return 0.0 # No deviations calculated
            
        return sum(errors) / len(errors)


class SpatialMetrics:
    """
    Implements Spatial Accuracy Metrics (Section 5.2.2).
    """
    
    @staticmethod
    def check_overlap(layout: Dict) -> bool:
        """Checks if objects overlap."""
        objects = layout.get("objects", [])
        boxes = []
        
        # convert objects to bounding boxes
        for obj in objects:
            coords = obj.get("object_coordinate", [])
            if not coords: continue
            
            xs = [c['x'] for c in coords]
            zs = [c['z'] for c in coords]
            boxes.append({
                "x_min": min(xs), "x_max": max(xs),
                "z_min": min(zs), "z_max": max(zs)
            })
            
        # Check intersections
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                b1 = boxes[i]
                b2 = boxes[j]
                
                # Check for overlap
                overlap = not (b1['x_max'] < b2['x_min'] or 
                               b1['x_min'] > b2['x_max'] or 
                               b1['z_max'] < b2['z_min'] or 
                               b1['z_min'] > b2['z_max'])
                if overlap:
                    return False # Overlap detected
        return True

    @staticmethod
    def check_linear_arrangement(layout: Dict) -> bool:
        """Checks if shelves are linear."""
        shelves = [o for o in layout.get("objects", []) if "shelf" in o.get("object_type", "").lower()]
        if len(shelves) < 3: return True # Trivial case
        
        # Calculate centroids
        centers_x = []
        centers_z = []
        for s in shelves:
            coords = s.get("object_coordinate", [])
            if coords:
                centers_x.append(np.mean([c['x'] for c in coords]))
                centers_z.append(np.mean([c['z'] for c in coords]))
        
        # Check standard deviation. Low std dev in X OR Z implies alignment.
        return np.std(centers_x) < 0.05 or np.std(centers_z) < 0.05

    @staticmethod
    def check_u_shape(layout: Dict) -> bool:
        """
        Checks if workbenches form a U-shape.
        Heuristic: Workbenches should have significant variance in BOTH X and Z axes,
        and not be purely linear.
        """
        wbs = [o for o in layout.get("objects", []) if "workbench" in o.get("object_type", "").lower()]
        if len(wbs) < 5: return True # Hard to define U-shape with few objects
        
        centers_x = []
        centers_z = []
        for w in wbs:
            coords = w.get("object_coordinate", [])
            if coords:
                centers_x.append(np.mean([c['x'] for c in coords]))
                centers_z.append(np.mean([c['z'] for c in coords]))
                
        std_x = np.std(centers_x)
        std_z = np.std(centers_z)
        
        # If std is high in BOTH directions, it's 2D distributed (likely U or box)
        # If std is low in one direction, it's linear (which is bad for WB)
        return std_x > 0.1 and std_z > 0.1
