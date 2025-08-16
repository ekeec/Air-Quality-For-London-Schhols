
# -*- coding: utf-8 -*-
"""
Created on Thu Aug  7 16:49:25 2025

@author: eceke
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Statistical Libraries
from scipy import stats

# Optional Libraries
try:
    from statsmodels.tsa.seasonal import seasonal_decompose
    from statsmodels.tsa.stattools import adfuller
    STATSMODELS_AVAILABLE = True
except ImportError:
    print("Statsmodels not available. Statistical features will be limited.")
    STATSMODELS_AVAILABLE = False

# Visualization
plt.style.use('default')
sns.set_palette("husl")

# Global flag for verbose printing
VERBOSE_MODE = True

def print_verbose(message):
    """Prints a message only if VERBOSE_MODE is True."""
    if VERBOSE_MODE:
        print(message)


# PHASE 1: DATA ACQUISITION AND INITIAL PREPROCESSING
def _load_and_process_pollutant_data(paths, site_coords, pollutant_type):
    """Helper to load and process data for a single pollutant type."""
    all_dfs = []
    site_names = list(site_coords.keys())
    
    # Check if number of paths matches number of site coordinates
    if len(paths) != len(site_names):
        print_verbose(f"Warning: Number of {pollutant_type} files ({len(paths)}) does not match the number of sites in coordinates dictionary ({len(site_names)}). This may cause data mismatch.")

    for i, path in enumerate(paths):
        # Use site names from the dictionary keys for consistency
        site_name = site_names[i] if i < len(site_names) else f'Unknown_{pollutant_type}_Site_{i+1}'
        try:
            df = pd.read_csv(path, encoding='latin1')
        except UnicodeDecodeError:
            print_verbose(f"Error decoding file {path}. Trying a different encoding.")
            df = pd.read_csv(path, encoding='cp1252')
            
        df.rename(columns={'ReadingDateTime': 'datetime', 'Value': site_name}, inplace=True)
        df['datetime'] = pd.to_datetime(df['datetime'], format='mixed', dayfirst=True, errors='coerce')
        df[site_name] = pd.to_numeric(df[site_name], errors='coerce')
        df.dropna(subset=['datetime'], inplace=True)

        if df.empty:
            print_verbose(f"  Warning: Data for {pollutant_type} site '{site_name}' is empty after cleaning.")
            df_daily_resampled = pd.DataFrame(columns=['datetime', site_name])
        else:
            df.set_index('datetime', inplace=True)
            df_daily_resampled = df.resample('D').mean(numeric_only=True).reset_index()
            
            # Simple imputation
            missing_count = df_daily_resampled[site_name].isnull().sum()
            if missing_count > 0:
                site_mean = df_daily_resampled[site_name].mean()
                df_daily_resampled[site_name].fillna(site_mean if pd.notna(site_mean) else 0, inplace=True)
                print_verbose(f"  - Imputed {missing_count} NaNs in '{site_name}'.")
        
        all_dfs.append(df_daily_resampled[[site_name, 'datetime']])
    return all_dfs

def load_and_preprocess_data(no2_paths, pm25_paths, weather_path, schools_df_input, monitoring_station_coords):
    """Load and preprocess all raw datasets."""
    print_verbose("PHASE 1: DATA ACQUISITION AND INITIAL PREPROCESSING")
    print_verbose("="*60)

    try:
        weather_df = pd.read_csv(weather_path, encoding='latin1')
        
        # New renaming logic for the updated weather file columns
        weather_df.rename(columns={
            'time': 'datetime',
            'tavg': 'avg_temp',
            'tmin': 'min_temp',
            'tmax': 'max_temp',
            'wspd': 'wind_speed',
            'prcp': 'rainfall',
            'pres': 'atmospheric_pressure',
            'tsun': 'sunshine_duration'
        }, inplace=True)

        weather_df['datetime'] = pd.to_datetime(weather_df['datetime'], format='mixed', errors='coerce')
        weather_df.dropna(subset=['datetime'], inplace=True)
        weather_df.set_index('datetime', inplace=True)
        for col in weather_df.columns:
            if col != 'datetime':
                weather_df[col] = pd.to_numeric(weather_df[col], errors='coerce')
        weather_df = weather_df.resample('D').mean(numeric_only=True).reset_index()
        print_verbose(f"Weather data loaded: {weather_df.shape}")

        all_no2_dfs = _load_and_process_pollutant_data(no2_paths, monitoring_station_coords['NO2'], 'NO2')
        all_pm25_dfs = _load_and_process_pollutant_data(pm25_paths, monitoring_station_coords['PM2.5'], 'PM2.5')
        
        merged_time_series_df = weather_df.copy()
        for df_pollutant in all_no2_dfs + all_pm25_dfs:
            merged_time_series_df = pd.merge(merged_time_series_df, df_pollutant, on='datetime', how='outer')
        
        # Aggregate pollutant data
        no2_site_cols = [site for site in monitoring_station_coords['NO2'].keys() if site in merged_time_series_df.columns]
        pm25_site_cols = [site for site in monitoring_station_coords['PM2.5'].keys() if site in merged_time_series_df.columns]

        if no2_site_cols:
            merged_time_series_df['NO2'] = merged_time_series_df[no2_site_cols].mean(axis=1)
            print_verbose(f"  - Aggregated NO2 from {len(no2_site_cols)} sites.")
        else:
            merged_time_series_df['NO2'] = np.nan

        if pm25_site_cols:
            merged_time_series_df['PM2.5'] = merged_time_series_df[pm25_site_cols].mean(axis=1)
            print_verbose(f"  - Aggregated PM2.5 from {len(pm25_site_cols)} sites.")
        else:
            merged_time_series_df['PM2.5'] = np.nan

        print_verbose(f"Combined time-series shape: {merged_time_series_df.shape}")
        
        schools_df = schools_df_input.copy()
        print_verbose(f"Schools data loaded: {schools_df.shape}")

    except FileNotFoundError as e:
        print(f"File not found: {e}")
        return None, None

    merged_time_series_df.dropna(subset=['datetime'], inplace=True)
    merged_time_series_df.sort_values('datetime', inplace=True)
    merged_time_series_df.reset_index(drop=True, inplace=True)
    print_verbose(f"Final merged dataset shape: {merged_time_series_df.shape}")

    schools_df['Easting'] = pd.to_numeric(schools_df['Easting'], errors='coerce')
    schools_df['Northing'] = pd.to_numeric(schools_df['Northing'], errors='coerce')
    schools_df.replace([np.inf, -np.inf], np.nan, inplace=True)
    schools_df.dropna(subset=['Easting', 'Northing'], inplace=True)
    print_verbose("Phase 1 Complete.")
    return merged_time_series_df, schools_df


# PHASE 2: EXPLORATORY DATA ANALYSIS

class ExploratoryDataAnalysis:
    """EDA for air pollution time series data with advanced features."""
    def __init__(self, df, monitoring_station_coords):
        self.df = df
        self.pollutant_cols = ['PM2.5', 'NO2']
        self.weather_cols = [col for col in df.columns
                             if col not in self.pollutant_cols + ['datetime'] and not any(s in col for s in monitoring_station_coords['NO2'].keys() | monitoring_station_coords['PM2.5'].keys())]

    def analyze_time_series_behavior(self):
        """Analyze time-series behavior including trend and patterns."""
        print_verbose("\n" + "="*60)
        print_verbose("PHASE 2: EXPLORATORY DATA ANALYSIS (EDA)")
        print_verbose("="*60)

        if STATSMODELS_AVAILABLE:
            for pollutant in self.pollutant_cols:
                if pollutant in self.df.columns:
                    print_verbose(f"Seasonal Decomposition for {pollutant}...")
                    daily_data = self.df.groupby('datetime')[pollutant].mean().dropna()
                    
                    if len(daily_data) > 14:  # Need at least 2 weeks
                        decomposition = seasonal_decompose(daily_data, model='additive', period=7)
                        fig = decomposition.plot()
                        fig.set_size_inches(12, 8)
                        fig.suptitle(f'Seasonal Decomposition of {pollutant}', y=1.02)
                        plt.tight_layout()
                        plt.show()
                    else:
                        print_verbose(f"  Not enough data for decomposition: {pollutant}")
                    
                    # ADF Test
                    if len(daily_data) > 0:
                        adf_result = adfuller(daily_data.values)
                        print_verbose(f"  ADF Test {pollutant}: Statistic={adf_result[0]:.2f}, p-value={adf_result[1]:.2f}")
                        
        # Print basic statistics for each pollutant
        for pollutant in self.pollutant_cols:
            if pollutant in self.df.columns:
                data = self.df[pollutant].dropna()
                if not data.empty:
                    print_verbose(f"{pollutant} Stats: Mean: {data.mean():.2f}, Median: {data.median():.2f}, Std: {data.std():.2f}")

    def plot_correlation_analysis(self):
        """Create correlation analysis between pollutants and weather variables."""
        print_verbose("\n2. CORRELATION ANALYSIS")
        
        # Use only aggregated pollutants and weather columns for correlation
        cols_for_corr = self.pollutant_cols + self.weather_cols
        # Exclude 'wdir' and 'snow' as requested
        cols_for_corr = [col for col in cols_for_corr if col not in ['wdir', 'snow']]
        cols_for_corr = [col for col in cols_for_corr if col in self.df.columns and pd.api.types.is_numeric_dtype(self.df[col])]
        
        # Drop columns where all values are NaN to prevent a heatmap full of NaNs
        df_for_corr = self.df[cols_for_corr].dropna(axis=1, how='all')

        if df_for_corr.empty: 
            print_verbose("No numeric columns for correlation after dropping NaNs."); return
            
        correlation_matrix = df_for_corr.corr()

        fig, axes = plt.subplots(1, 2, figsize=(18, 8))
        fig.suptitle('Correlation Analysis: Pollutants and Meteorological Variables',
                     fontsize=16, fontweight='bold')

        # Full correlation heatmap
        sns.heatmap(correlation_matrix, annot=True, cmap='RdBu_r', center=0,
                    square=True, ax=axes[0], fmt='.2f', cbar_kws={'shrink': 0.8})
        axes[0].set_title('Full Correlation Matrix')

        # Focused pollutant-weather correlation
        weather_numeric = [col for col in df_for_corr.columns if col not in self.pollutant_cols]
        if weather_numeric and self.pollutant_cols:
            pollutant_weather_corr = correlation_matrix.loc[self.pollutant_cols, weather_numeric]
            sns.heatmap(pollutant_weather_corr, annot=True, cmap='RdBu_r', center=0,
                        ax=axes[1], fmt='.2f', cbar_kws={'shrink': 0.8})
            axes[1].set_title('Pollutants vs Weather Variables')
        else:
            axes[1].text(0.5, 0.5, 'No numeric weather/pollutant\nvariables found for focused correlation',
                        ha='center', va='center', transform=axes[1].transAxes)
        plt.tight_layout()
        plt.show()
        
        print_verbose("Key correlations with pollutants:")
        for pollutant in self.pollutant_cols:
            if pollutant in correlation_matrix.columns:
                corr_series = correlation_matrix[pollutant].abs().sort_values(ascending=False)
                print_verbose(f"\n{pollutant} - Top 5 correlations:")
                count = 0
                for var, corr in corr_series.items():
                    if var != pollutant and count < 5:
                        print_verbose(f"  {var}: {corr:.3f}")
                        count += 1
                if count == 0:
                    print_verbose(f"  No correlations found for {pollutant} (excluding self).")

    def identify_pollution_episodes(self, threshold_percentile=95):
        """Identify pollution episodes (extreme values) in the data."""
        print_verbose(f"\n3. POLLUTION EPISODES IDENTIFICATION")
        print_verbose("-"*40)

        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('Pollution Episodes Analysis', fontsize=16, fontweight='bold')

        for i, pollutant in enumerate(self.pollutant_cols):
            if pollutant in self.df.columns:
                data = self.df[pollutant].dropna()
                if data.empty:
                    print_verbose(f"Skipping pollution episode analysis for {pollutant}: No data available.")
                    continue
                threshold = np.percentile(data, threshold_percentile)
                episodes = self.df[self.df[pollutant] > threshold]

                # Time series with episodes highlighted
                axes[i, 0].plot(self.df['datetime'], self.df[pollutant], alpha=0.7, color='blue')
                axes[i, 0].scatter(episodes['datetime'], episodes[pollutant], color='red', s=20, alpha=0.8, label=f'Episodes (>{threshold:.1f})')
                axes[i, 0].axhline(y=threshold, color='red', linestyle='--', alpha=0.7)
                axes[i, 0].set_title(f'{pollutant} - Pollution Episodes')
                axes[i, 0].set_ylabel(f'{pollutant} (μg/m³)')
                axes[i, 0].legend()
                axes[i, 0].grid(True, alpha=0.3)
                axes[i, 0].tick_params(axis='x', rotation=45)

                # Distribution with threshold
                axes[i, 1].hist(data, bins=50, alpha=0.7, color='blue', edgecolor='black')
                axes[i, 1].axvline(x=threshold, color='red', linestyle='--', label=f'{threshold_percentile}th percentile')
                axes[i, 1].set_title(f'{pollutant} - Distribution')
                axes[i, 1].set_xlabel(f'{pollutant} (μg/m³)')
                axes[i, 1].set_ylabel('Frequency')
                axes[i, 1].legend()

                print_verbose(f"{pollutant} Episodes:")
                print_verbose(f"  Threshold ({threshold_percentile}th percentile): {threshold:.2f} μg/m³")
                print_verbose(f"  Number of episodes: {len(episodes)} ({len(episodes)/len(self.df)*100:.1f}%)")
                print_verbose(f"  Maximum value: {data.max():.2f} μg/m³")
        
        plt.tight_layout()
        plt.show()

    def run_complete_eda(self):
        """Run the complete EDA pipeline with new features."""
        self.analyze_time_series_behavior()
        self.plot_correlation_analysis()
        self.identify_pollution_episodes()
        print_verbose("\nEDA COMPLETE!")


# MAIN EXECUTION
def main():
    """Main function to run the analysis pipeline up to EDA only."""

    # --- INPUT DATA PATHS AND CONFIGURATION ---
    NO2_FILES = [
        r"C:\Users\eceke\Downloads\NO2_site_one.csv",
        r"C:\Users\eceke\Downloads\NO2_site_two.csv",
        r"C:\Users\eceke\Downloads\NO2_site_three.csv",
        r"C:\Users\eceke\Downloads\NO2_site_four.csv"
    ]
    PM25_FILES = [
        r"C:\Users\eceke\Downloads\PM2.5_site_one.csv",
        r"C:\Users\eceke\Downloads\PM2.5_site_two.csv",
        r"C:\Users\eceke\Downloads\PM2.5_site_three.csv",
        r"C:\Users\eceke\Downloads\PM2.5_site_four.csv"
    ]
    
    WEATHER_FILE = r"C:\Users\eceke\London_Weather_2024.csv"
    
    SCHOOLS_RAW_FILE = r"C:\Users\eceke\filtered_schools_geocoded_boroughs.csv"

    # Station coordinates
    MONITORING_STATION_COORDS = {
        'NO2': {
            'Greenwich Westhorne Avenue': (51.456357, 0.040725),
            'Lewisham Honor Oak Park': (51.449674, -0.037418),
            'Bromley Harwood Avenue': (51.405546, 0.018882),
            'Croydon Norbury Manor': (51.4117, -0.1256)
        },
        'PM2.5': {
            'Greenwich Westhorne Avenue': (51.456357, 0.040725),
            'Lewisham Honor Oak Park': (51.449674, -0.037418),
            'Bromley Harwood Avenue': (51.405546, 0.018882),
            'Croydon Norbury': (51.4122, -0.1275)
        }
    }
    
    # Load schools data 
    try:
        schools_data_df = pd.read_csv(SCHOOLS_RAW_FILE, encoding='latin1')
    except FileNotFoundError:
        print(f"Error: Schools file not found at {SCHOOLS_RAW_FILE}. Please check the path.")
        return

    #PHASE 1: DATA ACQUISITION AND PREPROCESSING 
    merged_time_series_df, schools_df = load_and_preprocess_data(
        NO2_FILES, PM25_FILES, WEATHER_FILE, schools_data_df, MONITORING_STATION_COORDS
    )

    if merged_time_series_df is None or schools_df is None:
        print("Exiting due to data loading errors.")
        return

    #  PHASE 2: EXPLORATORY DATA ANALYSIS
    eda = ExploratoryDataAnalysis(merged_time_series_df.copy(), MONITORING_STATION_COORDS)
    eda.run_complete_eda()
    
    print("\n" + "="*60)
    print("ANALYSIS COMPLETE - STOPPING AT EDA")
    print("="*60)

if __name__ == '__main__':
    main()