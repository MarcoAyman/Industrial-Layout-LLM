import logging

logger = logging.getLogger(__name__)

class LayoutNormalizer:
    """Handles the mathematical normalization of layout coordinates."""
    
    def normalize_sample(self, sample):
        """Standardizes coordinates to a 0.0-1.0 scale based on total area."""
        total_width = sample["total_area"]["width"]
        total_depth = sample["total_area"]["depth"]

        # Normalize objects
        for obj in sample["objects"]:
            # Normalize Object Dimensions
            obj["width"] = round(obj["width"] / total_width, 3)
            obj["depth"] = round(obj["depth"] / total_depth, 3)

            # Normalize Object Coordinates
            for coord in obj["object_coordinate"]:
                coord["x"] = round(coord["x"] / total_width, 3)
                coord["z"] = round(coord["z"] / total_depth, 3)

        # Normalize Total Area Dimensions
        sample["total_area"]["width"] = round(sample["total_area"]["width"] / total_width, 3)
        sample["total_area"]["depth"] = round(sample["total_area"]["depth"] / total_depth, 3)

        return sample
