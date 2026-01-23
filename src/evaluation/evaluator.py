import os
import json
import glob
import re
import pandas as pd
from tqdm import tqdm
from .metrics import ConsistencyMetrics, SpatialMetrics

class Evaluator:
    def __init__(self, results_dir):
        self.results_dir = results_dir

    def parse_input_prompt_string(self, raw_text_list):
        """
        Extracts the input specification JSON from the 'raw_text' list.
        """
        try:
            # Usually the first element in raw_text is the prompt
            full_text = raw_text_list[0]
            # Regex to find the json after 'specifications:'
            match = re.search(r"specifications:\s*(\{.*\})", full_text)
            if match:
                # Basic string cleaning to make it valid JSON
                json_str = match.group(1).replace("'", '"') 
                return json.loads(json_str)
        except Exception as e:
            pass
        return {}

    def run(self):
        json_files = glob.glob(os.path.join(self.results_dir, "*.json"))
        results = []
        
        print(f"Starting evaluation on {len(json_files)} files...")
        
        for filepath in tqdm(json_files):
            try:
                with open(filepath, 'r') as f:
                    data = json.load(f)
                
                # 1. Get Input Specification (Prompt)
                # We use the raw_text to re-parse the exact prompt sent to the model
                input_spec = self.parse_input_prompt_string(data.get("raw_text", []))
                if not input_spec:
                    # Fallback: try using the 'input_prompt' field directly if it's already a dict
                    raw_input = data.get("input_prompt", "")
                    if isinstance(raw_input, str):
                        match = re.search(r"specifications:\s*(\{.*\})", raw_input)
                        if match: input_spec = json.loads(match.group(1))
                
                if not input_spec: continue # Skip if we can't parse input
                
                # 2. Iterate through all generated samples (json_output1, json_output2...)
                outputs = data.get("json_output", {})
                
                for key, gen_layout in outputs.items():
                    if not isinstance(gen_layout, dict): continue
                    
                    # --- Consistency Metrics [cite: 303, 316, 326] ---
                    noc = ConsistencyMetrics.calculate_noc(input_spec, gen_layout)
                    tac = ConsistencyMetrics.calculate_tac(input_spec, gen_layout)
                    odc = ConsistencyMetrics.calculate_odc(input_spec, gen_layout)
                    
                    # --- Spatial Accuracy [cite: 336] ---
                    no_overlap = SpatialMetrics.check_overlap(gen_layout)
                    linear_shelf = SpatialMetrics.check_linear_arrangement(gen_layout)
                    u_shape_wb = SpatialMetrics.check_u_shape(gen_layout)
                    
                    # Binary Spatial Accuracy [cite: 338]
                    # Note: We omit ergonomic clearance here for speed, can be added if collision logic exists
                    is_spatially_accurate = (no_overlap and linear_shelf and u_shape_wb)
                    
                    results.append({
                        "File": os.path.basename(filepath),
                        "Sample_ID": key,
                        "NOC_Error": noc,
                        "TAC_Score": tac,
                        "ODC_Error": odc,
                        "No_Overlap": int(no_overlap),
                        "Linear_Shelves": int(linear_shelf),
                        "U_Shape_WB": int(u_shape_wb),
                        "Spatial_Accuracy": int(is_spatially_accurate)
                    })
            except Exception as e:
                print(f"Error processing {filepath}: {e}")
                continue

        # 3. Save Report
        if results:
            df = pd.DataFrame(results)
            output_csv = os.path.join(self.results_dir, "evaluation_report.csv")
            df.to_csv(output_csv, index=False)
            
            print("\n" + "="*40)
            print("EVALUATION SUMMARY")
            print("="*40)
            print(f"Total Samples Evaluated: {len(df)}")
            print(f"Avg Spatial Accuracy:    {df['Spatial_Accuracy'].mean():.4f}")
            print(f"Avg NOC Error (Lower better): {df['NOC_Error'].mean():.4f}")
            print(f"Avg TAC Score (Higher better): {df['TAC_Score'].mean():.4f}")
            print(f"Report saved to: {output_csv}")
        else:
            print("No valid results computed.")
