import os
import matplotlib.pyplot as plt
import seaborn as sns
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def setup_plot_style():
    """Sets a clean, modern aesthetic style for Matplotlib/Seaborn plots."""
    sns.set_theme(style="whitegrid")
    plt.rcParams['font.sans-serif'] = 'Arial'
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['figure.titlesize'] = 16
    plt.rcParams['axes.titlesize'] = 14
    plt.rcParams['axes.labelsize'] = 12
    plt.rcParams['xtick.labelsize'] = 10
    plt.rcParams['ytick.labelsize'] = 10

def plot_category_distribution(df, category_col, save_dir):
    """Generates and saves the distribution of ticket categories."""
    logging.info("Plotting category distribution...")
    setup_plot_style()
    os.makedirs(save_dir, exist_ok=True)
    
    plt.figure(figsize=(10, 6))
    counts = df[category_col].value_counts()
    
    # Premium color palette
    palette = sns.color_palette("viridis", len(counts))
    
    ax = sns.barplot(x=counts.values, y=counts.index, palette=palette, hue=counts.index, legend=False)
    
    # Add values on bars
    for i, v in enumerate(counts.values):
        ax.text(v + (max(counts.values) * 0.01), i, f" {v:,}", va='center', fontweight='bold', fontsize=10)
        
    plt.title("Customer Support Tickets Category Distribution", fontsize=15, pad=15, fontweight='bold')
    plt.xlabel("Number of Tickets", fontweight='bold')
    plt.ylabel("Ticket Type", fontweight='bold')
    plt.tight_layout()
    
    save_path = os.path.join(save_dir, "category_distribution.png")
    plt.savefig(save_path, dpi=300)
    plt.close()
    logging.info(f"Category distribution plot saved to {save_path}")

def plot_priority_distribution(priority_series, save_dir):
    """Generates and saves the distribution of rule-based priorities."""
    logging.info("Plotting priority distribution...")
    setup_plot_style()
    os.makedirs(save_dir, exist_ok=True)
    
    plt.figure(figsize=(8, 6))
    counts = priority_series.value_counts()
    
    # Reorder categories logically if possible
    order = ['High', 'Medium', 'Low']
    counts = counts.reindex(order).fillna(0)
    
    # Warm premium palette corresponding to priorities (Red, Orange/Yellow, Green/Blue)
    colors = ['#E63946', '#F4A261', '#2A9D8F'] 
    
    ax = sns.barplot(x=counts.index, y=counts.values, palette=colors, hue=counts.index, legend=False)
    
    # Add values above bars
    for i, v in enumerate(counts.values):
        ax.text(i, v + (max(counts.values) * 0.01), f"{int(v):,}", ha='center', fontweight='bold', fontsize=10)
        
    plt.title("Rule-Based Assigned Ticket Priorities", fontsize=15, pad=15, fontweight='bold')
    plt.xlabel("Priority Level", fontweight='bold')
    plt.ylabel("Number of Tickets", fontweight='bold')
    plt.tight_layout()
    
    save_path = os.path.join(save_dir, "priority_distribution.png")
    plt.savefig(save_path, dpi=300)
    plt.close()
    logging.info(f"Priority distribution plot saved to {save_path}")
