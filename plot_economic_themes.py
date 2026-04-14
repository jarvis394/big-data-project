import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

def create_plot():
    # Load the extracted data
    try:
        df = pd.read_csv("economic_themes_data.csv")
    except FileNotFoundError:
        print("Error: `economic_themes_data.csv` not found. Please run extraction first.")
        return
        
    # Convert 'month_year' (e.g., 202201) to datetime
    df['date'] = pd.to_datetime(df['month_year'].astype(str), format='%Y%m')
    df = df.sort_values('date')
    
    # Set dark aesthetic for a premium look
    plt.style.use('dark_background')
    fig, ax1 = plt.subplots(figsize=(15, 8))

    # Define a vibrant color palette
    c_sanctions = '#ff4b4b' # Neon Red
    c_energy = '#00f0ff'    # Neon Cyan
    c_trade = '#ffb300'     # Neon Amber/Gold

    ax1.set_xlabel('Timeline (Months)', fontsize=13, labelpad=12, color='#e0e0e0')
    ax1.set_ylabel('Theme Frequency (Mentions)', fontsize=13, labelpad=12, color='#e0e0e0')
    
    # Plotting lines with distinct markers and widths
    ax1.plot(df['date'], df['sanctions_count'], color=c_sanctions, marker='o', 
             linewidth=3, markersize=7, label='Sanctions (ECON_SANCTIONS)')
    ax1.plot(df['date'], df['energy_count'], color=c_energy, marker='s', 
             linewidth=3, markersize=7, label='Energy Extracts')
    ax1.plot(df['date'], df['trade_count'], color=c_trade, marker='^', 
             linewidth=3, markersize=7, label='Trade (WB_698_TRADE)')
    
    # Adjust axis text styling
    ax1.tick_params(axis='y', labelcolor='white', labelsize=11)
    ax1.tick_params(axis='x', labelcolor='white', labelsize=11)
        
    # Better date formatting (tick every 3 months)
    ax1.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    ax1.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    
    plt.title('Economic Theme Frequencies in Global Media (2022-2024)', 
              fontsize=18, pad=20, color='white', fontweight='bold')
              
    # Subdued grid lines
    plt.grid(True, alpha=0.15, linestyle='--')
    
    # Shade the area under the curves for extra visual flair
    ax1.fill_between(df['date'], df['sanctions_count'], 0, color=c_sanctions, alpha=0.15)
    ax1.fill_between(df['date'], df['energy_count'], 0, color=c_energy, alpha=0.1)
    ax1.fill_between(df['date'], df['trade_count'], 0, color=c_trade, alpha=0.1)

    # Style the legend
    legend = ax1.legend(loc='upper right', fontsize=12, framealpha=0.3)
    for text in legend.get_texts():
        text.set_color("white")

    plt.tight_layout()
    output_filename = 'economic_themes_timeline.png'
    plt.savefig(output_filename, dpi=300, facecolor=fig.get_facecolor(), bbox_inches='tight')
    plt.close()
    
    print(f"Plot excellently generated and saved to {output_filename}")

if __name__ == "__main__":
    create_plot()
