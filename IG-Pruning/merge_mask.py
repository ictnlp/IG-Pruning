import os
import json
import glob
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import argparse
from transformers import AutoConfig

def merge_cluster_masks(base_dir):
    """
    Merge mask files for all clusters in the specified directory.
    """
    # Get all cluster directories
    cluster_dirs = glob.glob(os.path.join(base_dir, "cluster_*"))
    
    if not cluster_dirs:
        print(f"No cluster directories found in {base_dir}")
        return None
    
    all_masks = []
    
    # Process each cluster directory
    for cluster_dir in sorted(cluster_dirs, key=lambda x: int(x.split("_")[-1])):
        cluster_id = int(os.path.basename(cluster_dir).split("_")[-1])
        mask_files = glob.glob(os.path.join(cluster_dir, "*mask*.json"))
        
        if not mask_files:
            print(f"No mask files found in {cluster_dir}")
            continue
        
        # Use the most recently modified mask file
        latest_mask_file = max(mask_files, key=os.path.getmtime)
        print(f"Processing mask file for cluster {cluster_id}: {latest_mask_file}")
        
        try:
            with open(latest_mask_file, 'r', encoding='utf-8') as f:
                mask_data = json.load(f)
            
            # Ensure the mask structure is correct
            if "mlp" in mask_data and "attn" in mask_data:
                all_masks.append(mask_data)
            else:
                print(f"The mask file {latest_mask_file} has an incorrect structure")
        except Exception as e:
            print(f"Error processing {latest_mask_file}: {e}")
    
    return all_masks

def visualize_masks(masks, output_dir):
    """
    Visualize multiple masks.
    """
    if not masks:
        return
    
    os.makedirs(output_dir, exist_ok=True)
    
    num_masks = len(masks)
    num_layers = len(masks[0]["mlp"]) 
    
    mlp_heatmap = np.zeros((num_masks, num_layers))
    attn_heatmap = np.zeros((num_masks, num_layers))
    
    for i, mask in enumerate(masks):
        mlp_heatmap[i] = mask["mlp"]
        attn_heatmap[i] = mask["attn"]
    
    plt.figure(figsize=(15, 10))
    
    plt.subplot(2, 1, 1)
    sns.heatmap(mlp_heatmap, cmap="YlGnBu", cbar_kws={'label': 'Mask Value'})
    plt.title("MLP Masks Across Clusters")
    plt.xlabel("Layer")
    plt.ylabel("Cluster")
    
    plt.subplot(2, 1, 2)
    sns.heatmap(attn_heatmap, cmap="YlGnBu", cbar_kws={'label': 'Mask Value'})
    plt.title("Attention Masks Across Clusters")
    plt.xlabel("Layer")
    plt.ylabel("Cluster")
    
    plt.tight_layout()
    
    plt.savefig(os.path.join(output_dir, "mask_visualization.png"), dpi=300)
    plt.close()
    
    print(f"Mask visualization has been saved to {os.path.join(output_dir, 'mask_visualization.png')}")

def create_router_config(base_dir, cluster_dir, model_path, num_clusters):
    try:
        config = AutoConfig.from_pretrained(model_path)
        hidden_size = config.hidden_size
        num_hidden_layers = config.num_hidden_layers
    except Exception as e:
        print(f"Can't find configuration, using default configuration {e}")
        hidden_size = 4096
        num_hidden_layers = 32
    
    router_config = {
        "hidden_size": hidden_size,
        "mlp_bias": True,
        "out_size": num_clusters,
        "num_hidden_layers": num_hidden_layers,
        "cluster_centers_path": cluster_dir
    }
    
    config_path = os.path.join(base_dir, "router_config.json")
    with open(config_path, 'w', encoding='utf-8') as f:
        json.dump(router_config, f, indent=2)
    
    print(f"Router config has been saved to {config_path}")
    return router_config

def main():
    # Create argument parser
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_dir", type=str, required=True,
                      help="Base directory path containing cluster directories")
    parser.add_argument("--model_path", type=str, default="/data/qiaokangyu/models/Meta-Llama-3-8B",
                      help="Model path for retrieving model configuration")
    parser.add_argument("--cluster_data_dir", type=str, default="none",)
    # Parse command-line arguments
    args = parser.parse_args()
    base_dir = args.base_dir
    model_path = args.model_path
    
    print(f"Processing directory: {base_dir}")
    
    # Merge masks
    all_masks = merge_cluster_masks(base_dir)
    
    if all_masks:
        # Get number of clusters
        num_clusters = len(all_masks)
        
        # Save merged masks to a new file
        output_file = os.path.join(base_dir, "router_mask.json")
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(all_masks, f, indent=2)
        
        print(f"Merging completed! A total of {num_clusters} masks have been saved to {output_file}")
        
        # Create router configuration
        router_config = create_router_config(base_dir, args.cluster_data_dir, model_path, num_clusters)
    
        # Visualization
        visualize_masks(all_masks, base_dir)
    else:
        print("No valid mask files found or all files failed to process")

if __name__ == "__main__":
    main()