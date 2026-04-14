import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

def create_plot():
    df = pd.read_csv("war_sentiment_data.csv")
    
    # Convert 'month_year' (e.g., 202201) to datetime
    df['date'] = pd.to_datetime(df['month_year'].astype(str), format='%Y%m')
    df = df.sort_values('date')
    
    plt.style.use('dark_background') # Better aesthetics
    fig, ax1 = plt.subplots(figsize=(14, 7))

    color_tone = '#ff4b4b'
    ax1.set_xlabel('Timeline (Months)', fontsize=12, labelpad=10)
    ax1.set_ylabel('Average Media Sentiment (AvgTone)', color=color_tone, fontsize=12, labelpad=10)
    
    # Plotting line
    ax1.plot(df['date'], df['avg_tone'], color=color_tone, marker='o', linewidth=2.5, markersize=8, label='AvgTone')
    ax1.tick_params(axis='y', labelcolor=color_tone)
    
    # Annotate significant events based on the timeline if needed
    # Usually Feb 2022 is the invasion
    try:
        invasion_date = pd.to_datetime('2022-02-01')
        ax1.axvline(x=invasion_date, color='white', linestyle='--', alpha=0.5)
        ax1.text(pd.to_datetime('2022-02-15'), df['avg_tone'].max() + 0.1, 'Invasion Start', color='white', rotation=90)
    except Exception:
        pass
        
    # Better date formatting
    ax1.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    ax1.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    
    plt.title('Media Sentiment (AvgTone) Evolution Across War Timeline (2022-2026)', fontsize=16, pad=15)
    plt.grid(True, alpha=0.2, linestyle='--')
    
    # Shade the area under the curve to make it look nicer
    ax1.fill_between(df['date'], df['avg_tone'], min(df['avg_tone']) - 0.5, color=color_tone, alpha=0.1)

    plt.tight_layout()
    plt.savefig('war_sentiment_timeline.png', dpi=300)
    plt.close()
    
    print("Plot saved to war_sentiment_timeline.png")

if __name__ == "__main__":
    create_plot()
