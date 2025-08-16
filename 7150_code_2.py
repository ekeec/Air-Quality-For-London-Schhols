# -*- coding: utf-8 -*-
"""
Created on Sat Aug 16 09:29:20 2025

@author: eceke
"""


# IMPORTS AND SETUP

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')
from sklearn.model_selection import TimeSeriesSplit
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.feature_selection import SelectKBest, f_regression
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

#reproducibility
import random
np.random.seed(42)
random.seed(42)
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed(42)

from scipy import stats
from scipy.spatial.distance import cdist
from scipy.interpolate import griddata

try:
    import pyproj
    PYPROJ_AVAILABLE = True
except ImportError:
    print("Pyproj not available. Coordinate transformations will be skipped.")
    PYPROJ_AVAILABLE = False

plt.style.use('default')
sns.set_palette("husl")

# CONFIGURATION
# Station coordinates and files 
STATIONS = {
    'Greenwich Westhorne Avenue': {
        'coords': (51.456357, 0.040725), 
        'no2': r"C:\Users\eceke\Downloads\NO2_site_one.csv", 
        'pm25': r"C:\Users\eceke\Downloads\PM2.5_site_one.csv"
    },
    'Lewisham Honor Oak Park': {
        'coords': (51.449674, -0.037418), 
        'no2': r"C:\Users\eceke\Downloads\NO2_site_two.csv", 
        'pm25': r"C:\Users\eceke\Downloads\PM2.5_site_two.csv"
    },
    'Bromley Harwood Avenue': {
        'coords': (51.405546, 0.018882), 
        'no2': r"C:\Users\eceke\Downloads\NO2_site_three.csv", 
        'pm25': r"C:\Users\eceke\Downloads\PM2.5_site_three.csv"
    },
    'Croydon Norbury': {
        'coords': (51.4117, -0.1256), 
        'no2': r"C:\Users\eceke\Downloads\NO2_site_four.csv", 
        'pm25': r"C:\Users\eceke\Downloads\PM2.5_site_four.csv"
    }
}

# SPATIAL INTERPOLATION
class SpatialInterpolationEngine:
    """Spatial interpolation engine for air quality data"""
    
    def __init__(self, stations_dict):
        self.stations = stations_dict
        self.station_coords = np.array([station['coords'] for station in stations_dict.values()])
        self.station_names = list(stations_dict.keys())
        print(f"Spatial Interpolation Engine initialized with {len(self.stations)} monitoring stations")
        
    def haversine_distance(self, coord1, coord2):
        """Calculate haversine distance between two lat/lon points in km"""
        lat1, lon1 = coord1
        lat2, lon2 = coord2
        
        # Convert to radians
        lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
        
        # Haversine formula
        dlat = lat2 - lat1
        dlon = lon2 - lon1
        a = np.sin(dlat/2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2)**2
        c = 2 * np.arcsin(np.sqrt(a))
        r = 6371  # Earth's radius in km
        
        return c * r
    
    def calculate_spatial_weights(self, school_coords, method='inverse_distance', power=2, max_distance_km=10):
        """Calculate spatial weights for interpolation"""
        if isinstance(school_coords, tuple):
            school_coords = [school_coords]
        
        weights_matrix = []
        distances_matrix = []
        
        for school_coord in school_coords:
            distances = []
            for station_coord in self.station_coords:
                dist = self.haversine_distance(school_coord, station_coord)
                distances.append(dist)
            
            distances = np.array(distances)
            distances_matrix.append(distances.copy())
            
            if method == 'inverse_distance':
                weights = 1.0 / (distances + 0.001) ** power
                weights[distances > max_distance_km] = 0
                if weights.sum() > 0:
                    weights = weights / weights.sum()
                else:
                    weights = np.ones(len(distances)) / len(distances)
            elif method == 'exponential_decay':
                decay_rate = 0.2
                weights = np.exp(-decay_rate * distances)
                weights[distances > max_distance_km] = 0
                if weights.sum() > 0:
                    weights = weights / weights.sum()
                else:
                    weights = np.ones(len(distances)) / len(distances)
            elif method == 'gaussian':
                sigma = 5.0
                weights = np.exp(-(distances**2) / (2 * sigma**2))
                weights[distances > max_distance_km] = 0
                if weights.sum() > 0:
                    weights = weights / weights.sum()
                else:
                    weights = np.ones(len(distances)) / len(distances)
            
            weights_matrix.append(weights)
        
        return np.array(weights_matrix), np.array(distances_matrix)
    
    def interpolate_pollutant_values(self, station_values, school_coords, method='inverse_distance'):
        """Interpolate pollutant values at school locations"""
        valid_mask = ~np.isnan(station_values)
        
        if valid_mask.sum() < 2:
            return np.nanmean(station_values) if valid_mask.sum() > 0 else np.nan
        
        valid_coords = self.station_coords[valid_mask]
        valid_values = station_values[valid_mask]
        
        if isinstance(school_coords, tuple):
            school_coords = [school_coords]
        
        interpolated_values = []
        
        for school_coord in school_coords:
            distances = [self.haversine_distance(school_coord, station_coord) for station_coord in valid_coords]
            distances = np.array(distances)
            
            if method == 'inverse_distance':
                weights = 1.0 / (distances + 0.001) ** 2
                weights = weights / weights.sum()
                interpolated_value = np.sum(weights * valid_values)
            elif method == 'kriging_simple':
                weights = np.exp(-0.1 * distances)
                weights = weights / weights.sum()
                interpolated_value = np.sum(weights * valid_values)
            elif method == 'nearest_neighbor':
                nearest_idx = np.argmin(distances)
                interpolated_value = valid_values[nearest_idx]
            else:  # Default to inverse distance
                weights = 1.0 / (distances + 0.001) ** 2
                weights = weights / weights.sum()
                interpolated_value = np.sum(weights * valid_values)
            
            interpolated_values.append(interpolated_value)
        
        return interpolated_values[0] if len(interpolated_values) == 1 else interpolated_values

# FEATURE ENGINEERING 
class FeatureEngineering:
    """Base class for feature engineering"""
    
    def __init__(self, df):
        self.df = df.copy()
        self.target_cols = ['PM2.5', 'NO2']
        self.feature_names = []
        print(f"Initializing feature engineering with {self.df.shape[0]} rows")

    def create_temporal_features(self):
        """Create temporal features"""
        print("\n1. Creating temporal features...")
        
        self.df['hour'] = self.df['datetime'].dt.hour
        self.df['day_of_week'] = self.df['datetime'].dt.dayofweek
        self.df['month'] = self.df['datetime'].dt.month
        self.df['day_of_year'] = self.df['datetime'].dt.dayofyear

        # Cyclical encoding
        self.df['hour_sin'] = np.sin(2 * np.pi * self.df['hour'] / 24)
        self.df['hour_cos'] = np.cos(2 * np.pi * self.df['hour'] / 24)
        self.df['dow_sin'] = np.sin(2 * np.pi * self.df['day_of_week'] / 7)
        self.df['dow_cos'] = np.cos(2 * np.pi * self.df['day_of_week'] / 7)
        self.df['month_sin'] = np.sin(2 * np.pi * self.df['month'] / 12)
        self.df['month_cos'] = np.cos(2 * np.pi * self.df['month'] / 12)

        # Binary features
        self.df['is_weekend'] = (self.df['day_of_week'] >= 5).astype(int)
        self.df['is_winter'] = ((self.df['month'] >= 12) | (self.df['month'] <= 2)).astype(int)
        self.df['is_summer'] = ((self.df['month'] >= 6) & (self.df['month'] <= 8)).astype(int)

        temporal_features = [
            'hour', 'day_of_week', 'month', 'day_of_year',
            'hour_sin', 'hour_cos', 'dow_sin', 'dow_cos', 'month_sin', 'month_cos',
            'is_weekend', 'is_winter', 'is_summer'
        ]
        self.feature_names.extend(temporal_features)
        print(f"Created {len(temporal_features)} temporal features")

    def create_lag_features(self):
        """Create lag features - minimum 2 day lag"""
        print("2. Creating lag features (minimum 2-day lag for 2-day forecast)...")

        for col in self.target_cols:
            if col in self.df.columns:
                for lag in range(2, 8):  # 2-7 days ago
                    lag_col = f'{col}_lag_{lag}'
                    self.df[lag_col] = self.df.groupby('URN')[col].shift(lag)
                    self.feature_names.append(lag_col)

        print(f"Created lag features with minimum 2-day lag")

    def create_rolling_features(self):
        """Create rolling features with proper temporal boundaries"""
        print("3. Creating rolling features...")
        
        for col in self.target_cols:
            if col in self.df.columns:
                for window in [3, 7, 14]:
                    rolling_data = self.df.groupby('URN')[col].rolling(
                        window=window, min_periods=max(1, window//3)
                    ).mean().reset_index(level=0, drop=True)
                    
                    self.df[f'{col}_rolling_mean_{window}'] = (
                        rolling_data.groupby(self.df['URN']).shift(2)
                    )
                    self.feature_names.append(f'{col}_rolling_mean_{window}')

        print(f"Created rolling features with 2-day shift")

    def add_weather_features(self):
        """Add weather features with pattern detection"""
        print("4. Adding weather features...")
        
        weather_patterns = [
            'temp', 'temperature', 'tavg', 'tmin', 'tmax',
            'wind', 'wspd', 'wdir', 'wpgt',
            'humidity', 'humid', 'rhum',
            'pressure', 'pres', 'slp',
            'rain', 'prcp', 'precipitation',
            'sun', 'tsun', 'solar',
            'visibility', 'vis',
            'cloud', 'coco'
        ]
        
        weather_features = []
        
        for col in self.df.columns:
            col_lower = col.lower()
            if any(pattern in col_lower for pattern in weather_patterns) and \
               pd.api.types.is_numeric_dtype(self.df[col]) and \
               col not in ['datetime', 'URN'] + self.target_cols:
                weather_features.append(col)
                print(f"   Found weather feature: {col}")
        
        if not weather_features:
            print("   No weather patterns found, checking all numeric columns...")
            for col in self.df.columns:
                if pd.api.types.is_numeric_dtype(self.df[col]) and \
                   col not in ['datetime', 'URN'] + self.target_cols + \
                   [f for f in self.feature_names if f in self.df.columns]:
                    weather_features.append(col)
        
        # Create weather interactions
        temp_cols = [c for c in weather_features if any(t in c.lower() for t in ['temp', 'tavg'])]
        wind_cols = [c for c in weather_features if any(w in c.lower() for w in ['wind', 'wspd'])]
        pres_cols = [c for c in weather_features if any(p in c.lower() for p in ['pres', 'pressure'])]
        humid_cols = [c for c in weather_features if any(h in c.lower() for h in ['humid', 'rhum'])]
        
        interaction_count = 0
        if temp_cols and wind_cols:
            self.df['temp_wind_interaction'] = self.df[temp_cols[0]] * self.df[wind_cols[0]]
            weather_features.append('temp_wind_interaction')
            interaction_count += 1
            
        if temp_cols and humid_cols:
            self.df['temp_humid_interaction'] = self.df[temp_cols[0]] * self.df[humid_cols[0]]
            weather_features.append('temp_humid_interaction')
            interaction_count += 1
            
        if pres_cols and wind_cols:
            self.df['pressure_wind_interaction'] = self.df[pres_cols[0]] * self.df[wind_cols[0]]
            weather_features.append('pressure_wind_interaction')
            interaction_count += 1
        
        self.feature_names.extend(weather_features)
        print(f"Added {len(weather_features)} weather features (including {interaction_count} interactions)")

    def _perform_imputation(self):
        """Imputation without data leakage"""
        print("5. Performing imputation...")
        
        for col in self.feature_names:
            if col in self.df.columns and self.df[col].isnull().any():
                # Group-based median
                self.df[col] = self.df.groupby('URN')[col].transform(
                    lambda x: x.fillna(x.median())
                )
                
                # Forward fill within groups
                self.df[col] = self.df.groupby('URN')[col].transform(
                    lambda x: x.fillna(method='ffill')
                )
                
                # Backward fill as backup
                self.df[col] = self.df.groupby('URN')[col].transform(
                    lambda x: x.fillna(method='bfill')
                )
                
                # Global median as last resort
                if self.df[col].isnull().any():
                    global_median = self.df[col].median()
                    if pd.notna(global_median):
                        self.df[col].fillna(global_median, inplace=True)
                    else:
                        self.df[col].fillna(0, inplace=True)

    def create_targets(self, forecast_horizon=2):
        """Create target variables for forecast"""
        print(f"6. Creating targets for {forecast_horizon}-day forecast...")
        
        target_features = {}
        for col in self.target_cols:
            if col in self.df.columns:
                target_name = f'{col}_target_{forecast_horizon}d'
                self.df[target_name] = self.df.groupby('URN')[col].shift(-forecast_horizon)
                target_features[col] = target_name
                print(f"   Created {target_name}")
        
        target_cols = list(target_features.values())
        initial_rows = len(self.df)
        self.df.dropna(subset=target_cols, inplace=True)
        print(f"   Removed {initial_rows - len(self.df)} rows with missing targets")
        
        return target_features

    def run_feature_engineering(self):
        """Run the complete feature engineering pipeline"""
        print(f"\nRunning feature engineering pipeline...")
        
        self.create_temporal_features()
        self.create_lag_features()
        self.create_rolling_features()
        self.add_weather_features()
        
        # Clean feature names
        clean_feature_names = []
        for col in self.feature_names:
            if col in self.df.columns:
                try:
                    test_sample = self.df[col].dropna().head(min(100, len(self.df)))
                    if len(test_sample) > 0:
                        test_conversion = pd.to_numeric(test_sample, errors='coerce')
                        if test_conversion.notna().sum() / len(test_sample) >= 0.5:
                            clean_feature_names.append(col)
                            self.df[col] = pd.to_numeric(self.df[col], errors='coerce')
                except:
                    continue
        
        self.feature_names = clean_feature_names
        print(f"Retained {len(self.feature_names)} clean numeric features")
        
        self._perform_imputation()
        
        return self.df, self.feature_names

class SpatialFeatureEngineering(FeatureEngineering):
    """Feature engineering with spatial interpolation capabilities"""
    
    def __init__(self, df, stations_df, stations_dict):
        super().__init__(df)
        self.stations_df = stations_df
        self.stations_dict = stations_dict
        self.spatial_engine = SpatialInterpolationEngine(stations_dict)
        self.spatial_feature_names = []
        print(f"Spatial Feature Engineering initialized")

    def create_spatial_interpolation_features(self):
        """Create spatial interpolation features for each school"""
        print("\nCreating spatial interpolation features...")
        
        schools_with_coords = self.df[['URN', 'Latitude', 'Longitude']].drop_duplicates()
        schools_with_coords = schools_with_coords.dropna(subset=['Latitude', 'Longitude'])
        
        print(f"Processing {len(schools_with_coords)} schools with valid coordinates")
        
        unique_dates = self.df['datetime'].unique()
        interpolation_results = []
        
        for date in unique_dates:
            date_station_data = self.stations_df[self.stations_df['datetime'] == date]
            
            if len(date_station_data) == 0:
                continue
            
            # Extract station coordinates and values
            station_coords = []
            no2_values = []
            pm25_values = []
            
            for station_name in self.stations_dict.keys():
                station_row = date_station_data[date_station_data['station'] == station_name]
                if len(station_row) > 0:
                    station_coords.append(self.stations_dict[station_name]['coords'])
                    no2_values.append(station_row['NO2'].iloc[0] if pd.notna(station_row['NO2'].iloc[0]) else np.nan)
                    pm25_values.append(station_row['PM2.5'].iloc[0] if pd.notna(station_row['PM2.5'].iloc[0]) else np.nan)
                else:
                    station_coords.append(self.stations_dict[station_name]['coords'])
                    no2_values.append(np.nan)
                    pm25_values.append(np.nan)
            
            station_coords = np.array(station_coords)
            no2_values = np.array(no2_values)
            pm25_values = np.array(pm25_values)
            
            # Interpolate for each school
            for _, school in schools_with_coords.iterrows():
                school_coord = (school['Latitude'], school['Longitude'])
                
                interpolated_no2 = self.spatial_engine.interpolate_pollutant_values(
                    no2_values, school_coord, method='inverse_distance'
                )
                
                interpolated_pm25 = self.spatial_engine.interpolate_pollutant_values(
                    pm25_values, school_coord, method='inverse_distance'
                )
                
                weights, distances = self.spatial_engine.calculate_spatial_weights([school_coord])
                weights = weights[0]
                distances = distances[0]
                
                interpolation_results.append({
                    'datetime': date,
                    'URN': school['URN'],
                    'interpolated_NO2': interpolated_no2,
                    'interpolated_PM2.5': interpolated_pm25,
                    'nearest_station_distance': distances.min(),
                    'avg_station_distance': distances.mean(),
                    'max_weight': weights.max(),
                    'weight_concentration': (weights**2).sum(),
                    'n_nearby_stations': np.sum(distances <= 20)
                })
        
        interpolation_df = pd.DataFrame(interpolation_results)
        
        if len(interpolation_df) > 0:
            self.df = self.df.merge(interpolation_df, on=['datetime', 'URN'], how='left')
            
            spatial_features = [
                'interpolated_NO2', 'interpolated_PM2.5',
                'nearest_station_distance', 'avg_station_distance',
                'max_weight', 'weight_concentration', 'n_nearby_stations'
            ]
            
            self.spatial_feature_names.extend(spatial_features)
            print(f"Created {len(spatial_features)} spatial interpolation features")
        else:
            print("WARNING: No spatial interpolation data could be created")

    def create_spatial_features(self):
        """Create advanced spatial features"""
        print("Creating spatial features...")
        
        valid_coord_mask = self.df['Latitude'].notna() & self.df['Longitude'].notna()
        
        if valid_coord_mask.sum() == 0:
            print("WARNING: No schools with valid coordinates for spatial features")
            return
        
        # Calculate spatial gradients
        if 'interpolated_NO2' in self.df.columns and 'interpolated_PM2.5' in self.df.columns:
            for date in self.df['datetime'].unique():
                date_mask = (self.df['datetime'] == date) & valid_coord_mask
                date_data = self.df[date_mask]
                
                if len(date_data) < 3:
                    continue
                
                coords = date_data[['Latitude', 'Longitude']].values
                no2_values = date_data['interpolated_NO2'].values
                pm25_values = date_data['interpolated_PM2.5'].values
                
                for i, row_idx in enumerate(date_data.index):
                    distances = cdist([coords[i]], coords)[0]
                    nearest_indices = np.argsort(distances)[1:4]
                    
                    if len(nearest_indices) >= 2:
                        nearby_coords = coords[nearest_indices]
                        nearby_no2 = no2_values[nearest_indices]
                        nearby_pm25 = pm25_values[nearest_indices]
                        
                        coord_range = np.ptp(nearby_coords, axis=0).max()
                        no2_range = np.ptp(nearby_no2) if not np.isnan(nearby_no2).all() else 0
                        pm25_range = np.ptp(nearby_pm25) if not np.isnan(nearby_pm25).all() else 0
                        
                        if coord_range > 0:
                            no2_gradient = no2_range / coord_range
                            pm25_gradient = pm25_range / coord_range
                        else:
                            no2_gradient = 0
                            pm25_gradient = 0
                        
                        self.df.loc[row_idx, 'spatial_no2_gradient'] = no2_gradient
                        self.df.loc[row_idx, 'spatial_pm25_gradient'] = pm25_gradient
            
            self.spatial_feature_names.extend(['spatial_no2_gradient', 'spatial_pm25_gradient'])
        
        # Create pollution vs distance relationships
        if 'nearest_station_distance' in self.df.columns:
            if 'interpolated_NO2' in self.df.columns:
                self.df['no2_distance_interaction'] = (
                    self.df['interpolated_NO2'] * self.df['nearest_station_distance']
                )
                self.spatial_feature_names.append('no2_distance_interaction')
            
            if 'interpolated_PM2.5' in self.df.columns:
                self.df['pm25_distance_interaction'] = (
                    self.df['interpolated_PM2.5'] * self.df['nearest_station_distance']
                )
                self.spatial_feature_names.append('pm25_distance_interaction')
        
        # Add coordinate-based features
        if valid_coord_mask.sum() > 0:
            london_center = (51.5074, -0.1278)
            
            def calc_distance_from_center(row):
                if pd.isna(row['Latitude']) or pd.isna(row['Longitude']):
                    return np.nan
                school_coord = (row['Latitude'], row['Longitude'])
                return self.spatial_engine.haversine_distance(london_center, school_coord)
            
            self.df['distance_from_london_center'] = self.df.apply(calc_distance_from_center, axis=1)
            self.spatial_feature_names.append('distance_from_london_center')
            
            # Coordinate transformations
            self.df['lat_normalized'] = (self.df['Latitude'] - self.df['Latitude'].mean()) / self.df['Latitude'].std()
            self.df['lon_normalized'] = (self.df['Longitude'] - self.df['Longitude'].mean()) / self.df['Longitude'].std()
            
            # Quadrant features
            lat_median = self.df['Latitude'].median()
            lon_median = self.df['Longitude'].median()
            
            self.df['is_north'] = (self.df['Latitude'] > lat_median).astype(int)
            self.df['is_east'] = (self.df['Longitude'] > lon_median).astype(int)
            
            self.spatial_feature_names.extend([
                'distance_from_london_center', 'lat_normalized', 'lon_normalized', 
                'is_north', 'is_east'
            ])
        
        print(f"Created {len(self.spatial_feature_names)} total spatial features")

    def run_spatial_feature_engineering(self):
        """Run the feature engineering pipeline with spatial features"""
        print(f"\nRunning spatial feature engineering pipeline...")
        
        # Run base feature engineering
        self.create_temporal_features()
        self.create_lag_features()
        self.create_rolling_features()
        self.add_weather_features()
        
        # Add spatial features
        self.create_spatial_interpolation_features()
        self.create_spatial_features()
        
        # Combine all feature names
        all_feature_names = self.feature_names + self.spatial_feature_names
        
        # Clean feature names
        clean_feature_names = []
        for col in all_feature_names:
            if col in self.df.columns:
                try:
                    test_sample = self.df[col].dropna().head(min(100, len(self.df)))
                    if len(test_sample) > 0:
                        test_conversion = pd.to_numeric(test_sample, errors='coerce')
                        if test_conversion.notna().sum() / len(test_sample) >= 0.5:
                            clean_feature_names.append(col)
                            self.df[col] = pd.to_numeric(self.df[col], errors='coerce')
                except:
                    continue
        
        self.feature_names = clean_feature_names
        self._perform_imputation()
        
        # Feature categorization
        temporal_features = [f for f in self.feature_names if any(t in f for t in ['hour', 'day', 'month', 'weekend', 'winter', 'summer'])]
        lag_features = [f for f in self.feature_names if 'lag' in f]
        rolling_features = [f for f in self.feature_names if 'rolling' in f]
        weather_features = [f for f in self.feature_names if any(w in f.lower() for w in ['temp', 'wind', 'pres', 'rain', 'sun'])]
        spatial_features = [f for f in self.feature_names if f in self.spatial_feature_names]
        
        print(f"\nFEATURE SUMMARY:")
        print(f"   Temporal features: {len(temporal_features)}")
        print(f"   Lag features: {len(lag_features)}")
        print(f"   Rolling features: {len(rolling_features)}")
        print(f"   Weather features: {len(weather_features)}")
        print(f"   Spatial features: {len(spatial_features)}")
        print(f"   Total clean features: {len(self.feature_names)}")
        
        return self.df, self.feature_names

# DATA LOADING FUNCTIONS

def load_and_preprocess_data_with_spatial(stations_dict, weather_path, schools_df, monitoring_station_coords):
    """Data loading with individual station tracking"""
    print("PHASE 1: SPATIAL-AWARE DATA ACQUISITION")
    print("=" * 60)

    def load_pollutant_file_with_station(path, species_name, station_name):
        try:
            df = pd.read_csv(path)
            df.rename(columns={'ReadingDateTime': 'datetime', 'Value': species_name}, inplace=True)
            df['datetime'] = pd.to_datetime(df['datetime'], dayfirst=True, errors='coerce')
            df['datetime'] = df['datetime'].dt.normalize()
            df = df[['datetime', species_name]]
            df = df[df[species_name].between(df[species_name].quantile(0.01), df[species_name].quantile(0.99))]
            df['station'] = station_name
            return df
        except Exception as e:
            print(f"Warning: Could not load {path}: {e}")
            return pd.DataFrame(columns=['datetime', species_name, 'station'])

    def load_weather_file(path):
        weather_df = pd.read_csv(path)
        
        datetime_cols = ['time', 'date', 'datetime', 'Date', 'Time']
        datetime_col = None
        for col in datetime_cols:
            if col in weather_df.columns:
                datetime_col = col
                break
        
        if datetime_col:
            weather_df.rename(columns={datetime_col: 'datetime'}, inplace=True)
        
        weather_df['datetime'] = pd.to_datetime(weather_df['datetime'], dayfirst=True, errors='coerce')
        weather_df['datetime'] = weather_df['datetime'].dt.normalize()

        numeric_columns = []
        for col in weather_df.columns:
            if col != 'datetime':
                weather_df[col] = pd.to_numeric(weather_df[col], errors='coerce')
                if weather_df[col].notna().sum() > 0:
                    numeric_columns.append(col)
        
        weather_df = weather_df[['datetime'] + numeric_columns]
        print(f"Available weather columns: {numeric_columns}")

        weather_df.set_index('datetime', inplace=True)
        if weather_df.index.duplicated().any():
            weather_df = weather_df.resample('D').mean()
        weather_df.reset_index(inplace=True)
        return weather_df

    # Load individual station data
    station_data = {}
    
    for station_name, station_info in stations_dict.items():
        print(f"Loading data for {station_name}...")
        
        no2_df = load_pollutant_file_with_station(
            station_info['no2'], 'NO2', station_name
        )
        
        pm25_df = load_pollutant_file_with_station(
            station_info['pm25'], 'PM2.5', station_name
        )
        
        station_pollutants = no2_df.merge(pm25_df, on=['datetime', 'station'], how='outer')
        station_pollutants['latitude'] = station_info['coords'][0]
        station_pollutants['longitude'] = station_info['coords'][1]
        
        station_data[station_name] = station_pollutants
        print(f"  {station_name}: {station_pollutants.shape[0]} records")
    
    all_stations_df = pd.concat(station_data.values(), ignore_index=True)
    print(f"Combined station data: {all_stations_df.shape}")

    try:
        weather_df = load_weather_file(weather_path)
        print(f"Weather data loaded: {weather_df.shape}")
    except Exception as e:
        print(f"Error loading weather data: {e}")
        date_range = pd.date_range(start='2023-01-01', end='2023-12-31', freq='D')
        weather_df = pd.DataFrame({'datetime': date_range})

    merged_df = weather_df.copy()
    daily_pollutants = all_stations_df.groupby('datetime')[['NO2', 'PM2.5']].mean().reset_index()
    merged_df = merged_df.merge(daily_pollutants, on='datetime', how='left')
    
    print(f"Time-series shape: {merged_df.shape}")
    print(f"Columns: {list(merged_df.columns)}")
    
    return merged_df, schools_df, all_stations_df

def run_spatial_integration(schools_df, monitoring_station_coords):
    """Spatial integration with coordinate conversion"""
    print("\n" + "="*60)
    print("PHASE 2: SPATIAL DATA INTEGRATION")
    print("="*60)

    if PYPROJ_AVAILABLE:
        try:
            bng = pyproj.Proj(init='epsg:27700')
            wgs84 = pyproj.Proj(init='epsg:4326')
            lon, lat = pyproj.transform(bng, wgs84, schools_df['Easting'].values, schools_df['Northing'].values)
            schools_df['Longitude'] = lon
            schools_df['Latitude'] = lat
            print("Coordinates converted to Lat/Lon.")
        except Exception as e:
            print(f"Error in coordinate transformation: {e}")
            schools_df['Longitude'] = np.nan
            schools_df['Latitude'] = np.nan
    else:
        schools_df['Longitude'] = np.nan
        schools_df['Latitude'] = np.nan

    initial_count = len(schools_df)
    schools_df.dropna(subset=['Latitude', 'Longitude'], inplace=True)
    print(f"Removed {initial_count - len(schools_df)} schools with invalid coordinates")
    
    # School selection: Better geographic distribution across boroughs
    selected_schools = []
    target_boroughs = ['Greenwich', 'Lewisham', 'Bromley', 'Croydon']
    schools_per_borough = 5  # 5 schools per borough = 20 total
    
    print(f"Selecting {schools_per_borough} schools from each borough for better distribution...")
    
    for borough in target_boroughs:
        borough_schools = schools_df[schools_df['BoroughName'] == borough]
        
        if len(borough_schools) > 0:
            if len(borough_schools) <= schools_per_borough:
                # Take all schools if fewer than target
                selected = borough_schools
                print(f"  {borough}: Selected all {len(selected)} available schools")
            else:
                # Sample schools with better geographic spread
                # Sort by coordinates to get geographic diversity
                borough_schools_sorted = borough_schools.sort_values(['Latitude', 'Longitude'])
                
                # Select schools with even spacing across the sorted list
                indices = np.linspace(0, len(borough_schools_sorted)-1, schools_per_borough, dtype=int)
                selected = borough_schools_sorted.iloc[indices]
                print(f"  {borough}: Selected {len(selected)} schools with geographic spread")
            
            selected_schools.append(selected)
        else:
            print(f"  {borough}: No schools available")
    
    if selected_schools:
        final_schools_df = pd.concat(selected_schools, ignore_index=True)
    else:
        # Fallback: take first 20 schools if borough-based selection fails
        print("WARNING: Borough-based selection failed, using first 20 schools")
        final_schools_df = schools_df.head(20).reset_index(drop=True)
    
    print(f"FINAL SELECTION: Using {len(final_schools_df)} schools for modeling")
    
    # Show final distribution
    if len(final_schools_df) > 0:
        final_borough_counts = final_schools_df['BoroughName'].value_counts()
        print("Final schools by borough:")
        for borough, count in final_borough_counts.items():
            print(f"  {borough}: {count} schools")
    
    return final_schools_df

def prepare_modeling_dataframe(merged_ts_df, schools_df):
    """Prepare modeling DataFrame"""
    print("\nPreparing modeling DataFrame...")
    all_school_data = []
    core_columns = ['datetime']
    
    potential_weather_columns = [col for col in merged_ts_df.columns 
                               if col not in ['datetime'] and pd.api.types.is_numeric_dtype(merged_ts_df[col])]
    core_columns.extend(potential_weather_columns)
    print(f"Core columns for modeling: {core_columns}")

    for _, school_row in schools_df.iterrows():
        school_ts_data = merged_ts_df[core_columns].copy()
        school_ts_data['URN'] = school_row['URN']
        
        for col in ['EstablishmentName', 'Latitude', 'Longitude', 'SchoolCapacity', 'BoroughName']:
            school_ts_data[col] = school_row[col] if col in school_row.index else np.nan
        all_school_data.append(school_ts_data)

    final_df = pd.concat(all_school_data, ignore_index=True) if all_school_data else pd.DataFrame()
    if not final_df.empty:
        final_df = final_df.sort_values(['URN', 'datetime']).reset_index(drop=True)
    
    print(f"Modeling DataFrame shape: {final_df.shape}")
    return final_df

def time_series_split(df, test_size=0.2, val_size=0.1):
    """Time series split"""
    print("\nCreating time series split...")
    
    df_sorted = df.sort_values('datetime').reset_index(drop=True)
    
    total_rows = len(df_sorted)
    test_start = int(total_rows * (1 - test_size))
    val_start = int(total_rows * (1 - test_size - val_size))
    
    train_idx = list(range(0, val_start))
    val_idx = list(range(val_start, test_start))
    test_idx = list(range(test_start, total_rows))
    
    print(f"   Data split:")
    print(f"     Training: {len(train_idx)} samples")
    print(f"     Validation: {len(val_idx)} samples") 
    print(f"     Test: {len(test_idx)} samples")
    
    return train_idx, val_idx, test_idx

# DEEP LEARNING MODELS
class LSTMModel(nn.Module):
    """LSTM model with attention mechanism"""
    
    def __init__(self, input_size, hidden_size=32, num_layers=1, output_size=1, dropout=0.4):
        super(LSTMModel, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, 
                           batch_first=True, dropout=dropout if num_layers > 1 else 0, bidirectional=False)
        
        self.attention = nn.Linear(hidden_size, 1)
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(hidden_size, hidden_size // 2)
        self.fc2 = nn.Linear(hidden_size // 2, output_size)
        self.relu = nn.ReLU()
        
    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        attention_weights = torch.softmax(self.attention(lstm_out), dim=1)
        context = torch.sum(attention_weights * lstm_out, dim=1)
        
        out = self.dropout(context)
        out = self.relu(self.fc1(out))
        out = self.dropout(out)
        out = self.fc2(out)
        
        return out

class CNNModel(nn.Module):
    """CNN model"""
    
    def __init__(self, input_size, output_size=1, dropout=0.4):
        super(CNNModel, self).__init__()
        
        self.conv1 = nn.Conv1d(input_size, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv1d(32, 16, kernel_size=3, padding=1)
        
        self.bn1 = nn.BatchNorm1d(32)
        self.bn2 = nn.BatchNorm1d(16)
        
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(16, 8)
        self.fc2 = nn.Linear(8, output_size)
        self.relu = nn.ReLU()
        
    def forward(self, x):
        x = x.transpose(1, 2)
        
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.relu(self.bn2(self.conv2(x)))
        
        x = self.pool(x)
        x = x.squeeze(-1)
        x = self.dropout(x)
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        
        return x

# MODEL TRAINING WITH HYPERPARAMETER TUNING
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV

def train_random_forest_with_tuning(X_train, y_train, X_val, y_val, X_test, y_test, 
                                   selected_feature_names, cv_folds=3):
    """Train Random Forest with hyperparameter tuning"""
    print("   Hyperparameter tuning for Random Forest...")
    
    # Define parameter grid for tuning
    param_grid = {
        'n_estimators': [50, 100, 200],
        'max_depth': [3, 5, 7, 10],
        'min_samples_split': [50, 100, 200],
        'min_samples_leaf': [25, 50, 100],
        'max_features': [0.3, 0.5, 0.7, 'sqrt']
    }
    
    # Use RandomizedSearchCV for efficiency
    base_rf = RandomForestRegressor(random_state=42, n_jobs=-1)
    
    # Perform randomized search
    rf_random = RandomizedSearchCV(
        estimator=base_rf,
        param_distributions=param_grid,
        n_iter=20,  # Number of parameter settings sampled
        cv=cv_folds,
        verbose=0,
        random_state=42,
        n_jobs=-1,
        scoring='r2'
    )
    
    rf_random.fit(X_train, y_train)
    
    print(f"     Best parameters found:")
    for param, value in rf_random.best_params_.items():
        print(f"       {param}: {value}")
    print(f"     Best CV score: {rf_random.best_score_:.4f}")
    
    # Get the best model
    best_rf_model = rf_random.best_estimator_
    
    # Make predictions with the best model
    rf_train_pred = best_rf_model.predict(X_train)
    rf_val_pred = best_rf_model.predict(X_val)
    rf_test_pred = best_rf_model.predict(X_test)
    
    # Calculate metrics
    rf_train_metrics = calculate_metrics(y_train, rf_train_pred)
    rf_val_metrics = calculate_metrics(y_val, rf_val_pred)
    rf_test_metrics = calculate_metrics(y_test, rf_test_pred)
    
    # Feature importance
    feature_importance = pd.DataFrame({
        'feature': selected_feature_names,
        'importance': best_rf_model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    return {
        'train_metrics': rf_train_metrics,
        'val_metrics': rf_val_metrics,
        'test_metrics': rf_test_metrics,
        'model': best_rf_model,
        'best_params': rf_random.best_params_,
        'cv_score': rf_random.best_score_,
        'feature_importance': feature_importance,
        'predictions': {
            'train': {'y_true': y_train, 'y_pred': rf_train_pred},
            'val': {'y_true': y_val, 'y_pred': rf_val_pred},
            'test': {'y_true': y_test, 'y_pred': rf_test_pred}
        }
    }

def calculate_metrics(y_true, y_pred):
    """Calculate evaluation metrics"""
    mask = ~(np.isnan(y_true) | np.isnan(y_pred))
    y_true_clean = y_true[mask]
    y_pred_clean = y_pred[mask]
    
    if len(y_true_clean) == 0:
        return {'RMSE': np.nan, 'MAE': np.nan, 'R2': np.nan, 'MAPE': np.nan}
    
    rmse = np.sqrt(mean_squared_error(y_true_clean, y_pred_clean))
    mae = mean_absolute_error(y_true_clean, y_pred_clean)
    r2 = r2_score(y_true_clean, y_pred_clean)
    
    with np.errstate(divide='ignore', invalid='ignore'):
        abs_percentage_errors = np.abs((y_true_clean - y_pred_clean) / np.maximum(np.abs(y_true_clean), 1e-8))
        mape = np.mean(abs_percentage_errors) * 100
        if np.isnan(mape) or np.isinf(mape):
            mape = 100.0
    
    return {'RMSE': rmse, 'MAE': mae, 'R2': r2, 'MAPE': mape}

def create_sequences(data, feature_cols, target_col, sequence_length=5):
    """Create sequences for deep learning models"""
    sequences = []
    targets = []
    
    for urn in data['URN'].unique():
        school_data = data[data['URN'] == urn].sort_values('datetime')
        
        if len(school_data) < sequence_length + 1:
            continue
            
        school_features = school_data[feature_cols].values
        school_targets = school_data[target_col].values
        
        for i in range(len(school_data) - sequence_length):
            seq = school_features[i:i+sequence_length]
            target = school_targets[i+sequence_length]
            
            if not (np.isnan(seq).any() or np.isnan(target)):
                sequences.append(seq)
                targets.append(target)
    
    return np.array(sequences), np.array(targets)

def train_deep_model(model, train_loader, val_loader, epochs=50, lr=0.01):
    """Train deep learning model with early stopping"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.7)
    
    train_losses = []
    val_losses = []
    best_val_loss = float('inf')
    patience_counter = 0
    patience = 10
    
    for epoch in range(epochs):
        # Training
        model.train()
        train_loss = 0.0
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            
            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(outputs.squeeze(), batch_y)
            loss.backward()
            
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss += loss.item()
        
        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                outputs = model(batch_x)
                loss = criterion(outputs.squeeze(), batch_y)
                val_loss += loss.item()
        
        train_loss /= len(train_loader)
        val_loss /= len(val_loader)
        
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        
        scheduler.step(val_loss)
        
        # Early stopping
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            best_model_state = model.state_dict().copy()
        else:
            patience_counter += 1
            
        if epoch % 10 == 0:
            print(f'        Epoch {epoch}: Train Loss = {train_loss:.4f}, Val Loss = {val_loss:.4f}')
            
        if patience_counter >= patience:
            print(f'        Early stopping at epoch {epoch}')
            break
    
    if 'best_model_state' in locals():
        model.load_state_dict(best_model_state)
    return model, train_losses, val_losses

def train_all_models(engineered_df, feature_names, target_features, train_idx, val_idx, test_idx):
    """Train all models for both pollutants"""
    print("\nPHASE 3: TRAINING ALL MODELS")
    print("=" * 60)
    
    results = {}
    
    for pollutant, target_col in target_features.items():
        print(f"\nTraining {pollutant} models...")
        pollutant_results = {}
        
        # Prepare data
        X_full = engineered_df[feature_names].values.astype(np.float32)
        y_full = engineered_df[target_col].values.astype(np.float32)
        
        # Remove rows with NaN
        valid_mask = ~(np.isnan(y_full) | np.isnan(X_full).any(axis=1))
        X_clean = X_full[valid_mask]
        y_clean = y_full[valid_mask]
        
        # Update indices for clean data
        clean_indices = np.where(valid_mask)[0]
        train_mask = np.isin(clean_indices, train_idx)
        val_mask = np.isin(clean_indices, val_idx)
        test_mask = np.isin(clean_indices, test_idx)
        
        X_train = X_clean[train_mask]
        y_train = y_clean[train_mask]
        X_val = X_clean[val_mask]
        y_val = y_clean[val_mask]
        X_test = X_clean[test_mask]
        y_test = y_clean[test_mask]
        
        if len(X_train) < 50:
            print(f"   WARNING: Insufficient data for {pollutant}")
            continue
        
        print(f"   Clean data: Train={len(X_train)}, Val={len(X_val)}, Test={len(X_test)}")
        
        # Feature selection
        n_features = min(15, X_train.shape[1]//3)
        selector = SelectKBest(f_regression, k=n_features)
        X_train_selected = selector.fit_transform(X_train, y_train)
        X_val_selected = selector.transform(X_val)
        X_test_selected = selector.transform(X_test)
        
        selected_feature_names = [feature_names[i] for i in selector.get_support(indices=True)]
        print(f"   Selected {len(selected_feature_names)} features")
        
        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train_selected)
        X_val_scaled = scaler.transform(X_val_selected)
        X_test_scaled = scaler.transform(X_test_selected)
        
        # 1. Random Forest with Hyperparameter Tuning
        print("   Training Random Forest with Hyperparameter Tuning...")
        
        rf_results = train_random_forest_with_tuning(
            X_train_scaled, y_train, X_val_scaled, y_val, X_test_scaled, y_test, 
            selected_feature_names, cv_folds=3
        )
        
        # Add scaler and selector to results
        rf_results['scaler'] = scaler
        rf_results['selector'] = selector
        
        pollutant_results['RandomForest'] = rf_results
        
        rf_test_metrics = rf_results['test_metrics']
        print(f"     RF Results: Train R²={rf_results['train_metrics']['R2']:.3f}, "
              f"Val R²={rf_results['val_metrics']['R2']:.3f}, Test R²={rf_test_metrics['R2']:.3f}")
        
        # Check for overfitting
        train_test_gap = rf_results['train_metrics']['R2'] - rf_test_metrics['R2']
        if train_test_gap > 0.1:
            print(f"     WARNING: Overfitting detected! Gap: {train_test_gap:.3f}")
        else:
            print(f"     Generalization gap: {train_test_gap:.3f}")
        
        # Print best hyperparameters
        print(f"     Best hyperparameters: {rf_results['best_params']}")
        print(f"     Cross-validation score: {rf_results['cv_score']:.4f}")
        
        # 2. Deep Learning Models
        print("   Training Deep Learning Models...")
        try:
            sequence_length = 5
            sequences, targets = create_sequences(
                engineered_df[valid_mask].reset_index(drop=True), 
                selected_feature_names, 
                target_col, 
                sequence_length
            )
            
            if len(sequences) > 50:
                seq_train_size = int(len(sequences) * 0.7)
                seq_val_size = int(len(sequences) * 0.15)
                
                X_seq_train = sequences[:seq_train_size]
                y_seq_train = targets[:seq_train_size]
                X_seq_val = sequences[seq_train_size:seq_train_size+seq_val_size]
                y_seq_val = targets[seq_train_size:seq_train_size+seq_val_size]
                X_seq_test = sequences[seq_train_size+seq_val_size:]
                y_seq_test = targets[seq_train_size+seq_val_size:]
                
                # Scale sequences
                seq_scaler = MinMaxScaler()
                n_samples, n_timesteps, n_features_seq = X_seq_train.shape
                X_seq_train_scaled = seq_scaler.fit_transform(
                    X_seq_train.reshape(-1, n_features_seq)
                ).reshape(n_samples, n_timesteps, n_features_seq)
                
                X_seq_val_scaled = seq_scaler.transform(
                    X_seq_val.reshape(-1, n_features_seq)
                ).reshape(X_seq_val.shape[0], n_timesteps, n_features_seq)
                
                X_seq_test_scaled = seq_scaler.transform(
                    X_seq_test.reshape(-1, n_features_seq)
                ).reshape(X_seq_test.shape[0], n_timesteps, n_features_seq)
                
                # Convert to tensors
                X_seq_train_tensor = torch.FloatTensor(X_seq_train_scaled)
                y_seq_train_tensor = torch.FloatTensor(y_seq_train)
                X_seq_val_tensor = torch.FloatTensor(X_seq_val_scaled)
                y_seq_val_tensor = torch.FloatTensor(y_seq_val)
                X_seq_test_tensor = torch.FloatTensor(X_seq_test_scaled)
                y_seq_test_tensor = torch.FloatTensor(y_seq_test)
                
                # Create data loaders
                train_dataset = TensorDataset(X_seq_train_tensor, y_seq_train_tensor)
                val_dataset = TensorDataset(X_seq_val_tensor, y_seq_val_tensor)
                
                train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
                val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
                
                device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
                
                # Train deep learning models 
                models_to_train = [
                    ('LSTM', LSTMModel(input_size=n_features_seq, hidden_size=32, num_layers=1, output_size=1, dropout=0.4)),
                    ('CNN', CNNModel(input_size=n_features_seq, output_size=1, dropout=0.4))
                ]
                
                for model_name, model in models_to_train:
                    print(f"     Training {model_name}...")
                    
                    trained_model, train_losses, val_losses = train_deep_model(
                        model, train_loader, val_loader, epochs=50, lr=0.01
                    )
                    
                    # Make predictions
                    trained_model.eval()
                    with torch.no_grad():
                        train_pred = trained_model(X_seq_train_tensor.to(device)).cpu().numpy().flatten()
                        val_pred = trained_model(X_seq_val_tensor.to(device)).cpu().numpy().flatten()
                        test_pred = trained_model(X_seq_test_tensor.to(device)).cpu().numpy().flatten()
                    
                    # Calculate metrics
                    train_metrics = calculate_metrics(y_seq_train, train_pred)
                    val_metrics = calculate_metrics(y_seq_val, val_pred)
                    test_metrics = calculate_metrics(y_seq_test, test_pred)
                    
                    pollutant_results[model_name] = {
                        'train_metrics': train_metrics,
                        'val_metrics': val_metrics,
                        'test_metrics': test_metrics,
                        'model': trained_model,
                        'scaler': seq_scaler,
                        'sequence_length': sequence_length,
                        'train_losses': train_losses,
                        'val_losses': val_losses,
                        'predictions': {
                            'train': {'y_true': y_seq_train, 'y_pred': train_pred},
                            'val': {'y_true': y_seq_val, 'y_pred': val_pred},
                            'test': {'y_true': y_seq_test, 'y_pred': test_pred}
                        }
                    }
                    
                    print(f"     {model_name}: Train R²={train_metrics['R2']:.3f}, "
                          f"Val R²={val_metrics['R2']:.3f}, Test R²={test_metrics['R2']:.3f}")
                    
                    gap = train_metrics['R2'] - test_metrics['R2']
                    if gap > 0.1:
                        print(f"     WARNING: {model_name} overfitting detected! Gap: {gap:.3f}")
                
            else:
                print("     WARNING: Insufficient sequence data for deep learning models")
                
        except Exception as e:
            print(f"     ERROR: Deep learning training failed: {e}")
        
        results[pollutant] = pollutant_results
    
    return results


# VISUALIZATION FUNCTIONS
def create_final_visualizations(results, engineered_df, feature_names, target_features):
    """Create comprehensive visualizations"""
    print("\nPHASE 4: CREATING FINAL VISUALIZATIONS")
    print("=" * 60)
    
    # 1. Residuals Analysis
    print("Creating residuals analysis...")
    for pollutant, pollutant_results in results.items():
        n_models = len(pollutant_results)
        if n_models == 0:
            continue
            
        fig, axes = plt.subplots(n_models, 3, figsize=(18, 6*n_models))
        if n_models == 1:
            axes = axes.reshape(1, -1)
        elif n_models == 2:
            axes = axes.reshape(2, -1)
            
        fig.suptitle(f'{pollutant} - Residuals Analysis', fontsize=16, fontweight='bold')
        
        for i, (model_name, model_data) in enumerate(pollutant_results.items()):
            if 'predictions' not in model_data:
                continue
                
            test_preds = model_data['predictions']['test']
            y_true = test_preds['y_true']
            y_pred = test_preds['y_pred']
            residuals = y_true - y_pred
            
            #Residuals vs Predicted
            axes[i, 0].scatter(y_pred, residuals, alpha=0.6, s=20, color='blue')
            axes[i, 0].axhline(y=0, color='red', linestyle='--', alpha=0.8)
            axes[i, 0].set_xlabel('Predicted Values')
            axes[i, 0].set_ylabel('Residuals')
            axes[i, 0].set_title(f'{model_name} - Residuals vs Predicted')
            axes[i, 0].grid(True, alpha=0.3)
            
            #Q-Q plot
            stats.probplot(residuals, dist="norm", plot=axes[i, 1])
            axes[i, 1].set_title(f'{model_name} - Q-Q Plot')
            axes[i, 1].grid(True, alpha=0.3)
            
            #Residuals histogram
            axes[i, 2].hist(residuals, bins=30, alpha=0.7, edgecolor='black', color='skyblue')
            axes[i, 2].set_xlabel('Residuals')
            axes[i, 2].set_ylabel('Frequency')
            axes[i, 2].set_title(f'{model_name} - Residuals Distribution')
            axes[i, 2].axvline(x=0, color='red', linestyle='--', alpha=0.8)
            axes[i, 2].grid(True, alpha=0.3)
            
            # Add statistics
            rmse = np.sqrt(np.mean(residuals**2))
            mae = np.mean(np.abs(residuals))
            mean_res = np.mean(residuals)
            std_res = np.std(residuals)
            
            stats_text = f'RMSE: {rmse:.3f}\nMAE: {mae:.3f}\nMean: {mean_res:.3f}\nStd: {std_res:.3f}'
            axes[i, 2].text(0.02, 0.98, stats_text, 
                           transform=axes[i, 2].transAxes, verticalalignment='top',
                           bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        plt.tight_layout()
        plt.show()
    
    # 2. Feature Importance for Random Forest
    print("Creating Random Forest feature importance plots...")
    for pollutant, pollutant_results in results.items():
        if 'RandomForest' in pollutant_results and 'feature_importance' in pollutant_results['RandomForest']:
            feature_imp = pollutant_results['RandomForest']['feature_importance']
            
            plt.figure(figsize=(12, 8))
            top_features = feature_imp.head(15)
            
            colors = plt.cm.viridis(np.linspace(0, 1, len(top_features)))
            bars = plt.barh(range(len(top_features)), top_features['importance'], color=colors)
            
            plt.yticks(range(len(top_features)), top_features['feature'])
            plt.xlabel('Feature Importance')
            plt.ylabel('Features')
            plt.title(f'{pollutant} - Random Forest Feature Importance (Top 15)')
            plt.grid(True, alpha=0.3, axis='x')
            
            for i, (bar, v) in enumerate(zip(bars, top_features['importance'])):
                plt.text(v + 0.001, bar.get_y() + bar.get_height()/2, f'{v:.3f}', 
                        va='center', ha='left')
            
            plt.tight_layout()
            plt.show()

def create_predicted_vs_actual_plots(results):
    """Create predicted vs actual plots for all models"""
    
    for pollutant, pollutant_results in results.items():
        n_models = len(pollutant_results)
        if n_models == 0:
            continue
        
        if n_models <= 2:
            fig, axes = plt.subplots(1, n_models, figsize=(8*n_models, 6))
            if n_models == 1:
                axes = [axes]
        else:
            fig, axes = plt.subplots(2, 2, figsize=(16, 12))
            axes = axes.flatten()
        
        fig.suptitle(f'{pollutant} - Predicted vs Actual for All Models', fontsize=16, fontweight='bold')
        
        for i, (model_name, model_data) in enumerate(pollutant_results.items()):
            if 'predictions' not in model_data or i >= len(axes):
                continue
                
            test_preds = model_data['predictions']['test']
            y_true = test_preds['y_true']
            y_pred = test_preds['y_pred']
            
            axes[i].scatter(y_true, y_pred, alpha=0.6, s=30, color='blue')
            
            min_val = min(y_true.min(), y_pred.min())
            max_val = max(y_true.max(), y_pred.max())
            axes[i].plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, alpha=0.8, label='Perfect Prediction')
            
            r2 = model_data['test_metrics']['R2']
            rmse = model_data['test_metrics']['RMSE']
            mae = model_data['test_metrics']['MAE']
            
            axes[i].set_xlabel(f'Actual {pollutant}')
            axes[i].set_ylabel(f'Predicted {pollutant}')
            axes[i].set_title(f'{model_name}')
            axes[i].grid(True, alpha=0.3)
            axes[i].legend()
            
            metrics_text = f'R² = {r2:.3f}\nRMSE = {rmse:.3f}\nMAE = {mae:.3f}'
            axes[i].text(0.05, 0.95, metrics_text, 
                        transform=axes[i].transAxes,
                        bbox=dict(boxstyle='round', facecolor='white', alpha=0.8),
                        fontsize=10, fontweight='bold', verticalalignment='top')
        
        for j in range(i+1, len(axes)):
            axes[j].set_visible(False)
        
        plt.tight_layout()
        plt.show()

def create_spatial_analysis_visualizations(results, engineered_df, feature_names, stations_df):
    """Create spatial analysis visualizations"""
    print("\nCREATING SPATIAL ANALYSIS VISUALIZATIONS")
    print("=" * 60)
    
    # 1. Station and School Locations Map
    plt.figure(figsize=(12, 10))
    
    station_coords = np.array([station['coords'] for station in STATIONS.values()])
    station_lats = station_coords[:, 0]
    station_lons = station_coords[:, 1]
    
    plt.scatter(station_lons, station_lats, c='red', s=200, marker='^', 
               label='Monitoring Stations', edgecolor='black', linewidth=2, alpha=0.8)
    
    for i, (name, station_info) in enumerate(STATIONS.items()):
        lat, lon = station_info['coords']
        plt.annotate(name.split()[0], (lon, lat), xytext=(5, 5), 
                    textcoords='offset points', fontsize=9, fontweight='bold')
    
    school_coords = engineered_df[['Longitude', 'Latitude']].drop_duplicates().dropna()
    if len(school_coords) > 0:
        # Color schools by borough if available
        if 'BoroughName' in engineered_df.columns:
            school_borough_data = engineered_df[['Longitude', 'Latitude', 'BoroughName']].drop_duplicates().dropna()
            borough_colors = {'Greenwich': 'blue', 'Lewisham': 'green', 'Bromley': 'orange', 'Croydon': 'purple'}
            
            for borough in school_borough_data['BoroughName'].unique():
                borough_schools = school_borough_data[school_borough_data['BoroughName'] == borough]
                color = borough_colors.get(borough, 'blue')
                plt.scatter(borough_schools['Longitude'], borough_schools['Latitude'], 
                           c=color, s=50, marker='o', label=f'{borough} Schools', alpha=0.6)
        else:
            plt.scatter(school_coords['Longitude'], school_coords['Latitude'], 
                       c='blue', s=50, marker='o', label='Schools', alpha=0.6)
    
    plt.xlabel('Longitude')
    plt.ylabel('Latitude')
    plt.title('Monitoring Stations and School Locations\nSouth East London Boroughs')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()
    
    # 2. Spatial Feature Importance Analysis
    print("Analyzing spatial feature importance...")
    
    spatial_features = [f for f in feature_names if any(spatial_term in f for spatial_term in 
                       ['interpolated', 'distance', 'weight', 'gradient', 'lat', 'lon', 'north', 'east', 'center', 'station'])]
    
    if spatial_features and 'NO2' in results and 'RandomForest' in results['NO2']:
        rf_results = results['NO2']['RandomForest']
        feature_importance = rf_results['feature_importance']
        
        spatial_importance = feature_importance[feature_importance['feature'].isin(spatial_features)]
        
        if len(spatial_importance) > 0:
            plt.figure(figsize=(12, 8))
            
            spatial_importance_sorted = spatial_importance.sort_values('importance', ascending=True)
            
            colors = []
            for feature in spatial_importance_sorted['feature']:
                if 'interpolated' in feature:
                    colors.append('red')
                elif 'distance' in feature:
                    colors.append('blue')
                elif 'weight' in feature or 'station' in feature:
                    colors.append('green')
                elif 'gradient' in feature:
                    colors.append('orange')
                else:
                    colors.append('purple')
            
            bars = plt.barh(range(len(spatial_importance_sorted)), 
                           spatial_importance_sorted['importance'], color=colors, alpha=0.7)
            
            plt.yticks(range(len(spatial_importance_sorted)), spatial_importance_sorted['feature'])
            plt.xlabel('Feature Importance')
            plt.title('Spatial Feature Importance in NO2 Prediction\n(Random Forest Model)')
            plt.grid(True, alpha=0.3, axis='x')
            
            for i, (bar, v) in enumerate(zip(bars, spatial_importance_sorted['importance'])):
                plt.text(v + 0.001, bar.get_y() + bar.get_height()/2, f'{v:.4f}', 
                        va='center', ha='left', fontsize=9)
            
            from matplotlib.patches import Patch
            legend_elements = [
                Patch(facecolor='red', alpha=0.7, label='Interpolated Values'),
                Patch(facecolor='blue', alpha=0.7, label='Distance Features'),
                Patch(facecolor='green', alpha=0.7, label='Weight/Station Features'),
                Patch(facecolor='orange', alpha=0.7, label='Gradient Features'),
                Patch(facecolor='purple', alpha=0.7, label='Location Features')
            ]
            plt.legend(handles=legend_elements, loc='lower right')
            
            plt.tight_layout()
            plt.show()
    
    # 3. Interpolated vs Measured Values Comparison
    print("Comparing interpolated vs measured values...")
    
    if 'interpolated_NO2' in engineered_df.columns and 'NO2' in engineered_df.columns:
        fig, axes = plt.subplots(1, 2, figsize=(16, 6))
        
        # NO2 comparison
        valid_data = engineered_df[['NO2', 'interpolated_NO2']].dropna()
        
        if len(valid_data) > 0:
            axes[0].scatter(valid_data['NO2'], valid_data['interpolated_NO2'], 
                           alpha=0.6, s=20, color='red')
            
            min_val = min(valid_data['NO2'].min(), valid_data['interpolated_NO2'].min())
            max_val = max(valid_data['NO2'].max(), valid_data['interpolated_NO2'].max())
            axes[0].plot([min_val, max_val], [min_val, max_val], 'k--', lw=2, alpha=0.8)
            
            correlation = valid_data['NO2'].corr(valid_data['interpolated_NO2'])
            
            axes[0].set_xlabel('Measured NO2')
            axes[0].set_ylabel('Interpolated NO2')
            axes[0].set_title(f'NO2: Measured vs Interpolated\nCorrelation: {correlation:.3f}')
            axes[0].grid(True, alpha=0.3)
        
        # PM2.5 comparison
        if 'PM2.5' in engineered_df.columns and 'interpolated_PM2.5' in engineered_df.columns:
            valid_data_pm = engineered_df[['PM2.5', 'interpolated_PM2.5']].dropna()
            
            if len(valid_data_pm) > 0:
                axes[1].scatter(valid_data_pm['PM2.5'], valid_data_pm['interpolated_PM2.5'], 
                               alpha=0.6, s=20, color='blue')
                
                min_val = min(valid_data_pm['PM2.5'].min(), valid_data_pm['interpolated_PM2.5'].min())
                max_val = max(valid_data_pm['PM2.5'].max(), valid_data_pm['interpolated_PM2.5'].max())
                axes[1].plot([min_val, max_val], [min_val, max_val], 'k--', lw=2, alpha=0.8)
                
                correlation_pm = valid_data_pm['PM2.5'].corr(valid_data_pm['interpolated_PM2.5'])
                
                axes[1].set_xlabel('Measured PM2.5')
                axes[1].set_ylabel('Interpolated PM2.5')
                axes[1].set_title(f'PM2.5: Measured vs Interpolated\nCorrelation: {correlation_pm:.3f}')
                axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    # 4. Distance Distribution Analysis
    if 'nearest_station_distance' in engineered_df.columns:
        plt.figure(figsize=(12, 6))
        
        distance_data = engineered_df['nearest_station_distance'].dropna()
        
        plt.subplot(1, 2, 1)
        plt.hist(distance_data, bins=30, alpha=0.7, edgecolor='black', color='skyblue')
        plt.xlabel('Distance to Nearest Station (km)')
        plt.ylabel('Frequency')
        plt.title('Distribution of Distance to Nearest Monitoring Station')
        plt.grid(True, alpha=0.3)
        
        mean_dist = distance_data.mean()
        median_dist = distance_data.median()
        plt.axvline(mean_dist, color='red', linestyle='--', label=f'Mean: {mean_dist:.1f}km')
        plt.axvline(median_dist, color='orange', linestyle='--', label=f'Median: {median_dist:.1f}km')
        plt.legend()
        
        plt.subplot(1, 2, 2)
        plt.boxplot(distance_data)
        plt.ylabel('Distance to Nearest Station (km)')
        plt.title('Distance Distribution\n(Box Plot)')
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()

def create_results_table(results):
    """Create comprehensive results table"""
    table_data = []
    
    for pollutant, pollutant_results in results.items():
        for model_name, model_data in pollutant_results.items():
            if 'test_metrics' in model_data:
                table_data.append({
                    'Pollutant': pollutant,
                    'Model': model_name,
                    'R2': round(model_data['test_metrics']['R2'], 4),
                    'RMSE': round(model_data['test_metrics']['RMSE'], 4),
                    'MAE': round(model_data['test_metrics']['MAE'], 4)
                })
    
    results_df = pd.DataFrame(table_data)
    
    print("\n" + "="*60)
    print("MODEL PERFORMANCE RESULTS TABLE")
    print("="*60)
    print(results_df.to_string(index=False))
    print("="*60)
    
    return results_df

# TESTING FUNCTIONS
def test_phase1():
    """Test Phase 1 - Data Loading with Spatial Awareness"""
    print("TESTING PHASE 1: Spatial-Aware Data Loading")
    print("=" * 60)
    
    weather_path = r"C:\Users\eceke\OneDrive - Coventry University\Desktop\london_heathrow_weather_complete_2023.csv"
    schools_raw_path = r"C:\Users\eceke\Downloads\extract (1)\edubasealldata20250619.csv"

    try:
        print("Loading schools data...")
        schools_initial_df = pd.read_csv(schools_raw_path, encoding='latin1', low_memory=False)
        
        column_mapping = {
            'LA (name)': 'BoroughName',
            'NumberOfPupils': 'Number_of_pupils',
            'SchoolCapacity': 'SchoolCapacity',
            'URN': 'URN',
            'EstablishmentName': 'EstablishmentName',
            'PhaseOfEducation (name)': 'PhaseOfEducation'
        }
        
        schools_initial_df.rename(columns=column_mapping, inplace=True)
        
        # Focus on the 4 target boroughs only
        target_boroughs = ['Greenwich', 'Lewisham', 'Bromley', 'Croydon']
        target_phases = ['Primary', 'Secondary', 'Nursery', 'All-through']
        
        print(f"Filtering schools for target boroughs: {target_boroughs}")
        
        schools_initial_df = schools_initial_df[
            schools_initial_df['BoroughName'].isin(target_boroughs) &
            schools_initial_df['PhaseOfEducation'].isin(target_phases)
        ].copy()
        
        print(f"Schools in target boroughs: {schools_initial_df.shape[0]}")
        
        # Print distribution by borough
        borough_counts = schools_initial_df['BoroughName'].value_counts()
        print("Schools by borough:")
        for borough, count in borough_counts.items():
            print(f"   {borough}: {count} schools")
        
        essential_columns = ['URN', 'Easting', 'Northing', 'EstablishmentName']
        schools_initial_df.dropna(subset=essential_columns, inplace=True)
        schools_initial_df.drop_duplicates(subset='URN', inplace=True)
        
        numeric_columns = ['SchoolCapacity', 'Number_of_pupils', 'Easting', 'Northing']
        for col in numeric_columns:
            if col in schools_initial_df.columns:
                schools_initial_df[col] = pd.to_numeric(schools_initial_df[col], errors='coerce')
        
        print(f"Schools data loaded: {schools_initial_df.shape[0]} schools after filtering")

        merged_time_series_df, schools_df_processed, all_stations_df = load_and_preprocess_data_with_spatial(
            STATIONS, weather_path, schools_initial_df, {}
        )
        
        schools_gdf_final = run_spatial_integration(schools_df_processed, {})
        final_modeling_df = prepare_modeling_dataframe(merged_time_series_df, schools_gdf_final)
        
        print(f"\nPHASE 1 COMPLETE!")
        print(f"   Time series shape: {merged_time_series_df.shape}")
        print(f"   Schools retained: {len(schools_gdf_final)}")
        print(f"   Final modeling shape: {final_modeling_df.shape}")
        print(f"   Station data shape: {all_stations_df.shape}")
        
        # Show final school distribution
        if len(schools_gdf_final) > 0:
            final_borough_counts = schools_gdf_final['BoroughName'].value_counts()
            print("Final schools by borough:")
            for borough, count in final_borough_counts.items():
                print(f"   {borough}: {count} schools")
        
        return final_modeling_df, schools_gdf_final, all_stations_df
        
    except Exception as e:
        print(f"PHASE 1 FAILED: {e}")
        import traceback
        traceback.print_exc()
        return None, None, None

def test_phase2(modeling_df, stations_df):
    """Test Phase 2 - Feature Engineering with Spatial Features"""
    print("\nTESTING PHASE 2: Spatial Feature Engineering")
    print("=" * 60)
    
    if modeling_df is None or modeling_df.empty:
        print("ERROR: No modeling dataframe provided from Phase 1")
        return None, None, None, None, None, None
    
    try:
        print("Starting spatial feature engineering...")
        feature_eng = SpatialFeatureEngineering(modeling_df, stations_df, STATIONS)
        engineered_df, feature_names = feature_eng.run_spatial_feature_engineering()
        target_features = feature_eng.create_targets(forecast_horizon=2)
        
        print(f"\nFeature engineering complete:")
        print(f"   Dataset shape: {engineered_df.shape}")
        print(f"   Total features: {len(feature_names)}")
        print(f"   Spatial features: {len(feature_eng.spatial_feature_names)}")
        print(f"   Targets: {list(target_features.keys())}")
        
        train_idx, val_idx, test_idx = time_series_split(engineered_df)
        
        print(f"\nPHASE 2 COMPLETE!")
        print(f"   Engineered dataset: {engineered_df.shape}")
        print(f"   Clean features: {len(feature_names)}")
        print(f"   Target variables: {len(target_features)}")
        print(f"   Ready for model training!")
        
        return engineered_df, feature_names, target_features, train_idx, val_idx, test_idx
        
    except Exception as e:
        print(f"PHASE 2 FAILED: {e}")
        import traceback
        traceback.print_exc()
        return None, None, None, None, None, None

def test_phase3(engineered_df, feature_names, target_features, train_idx, val_idx, test_idx):
    """Test Phase 3 - Model Training with Spatial Features"""
    print("\nTESTING PHASE 3: Model Training with Spatial Features")
    print("=" * 60)
    
    if engineered_df is None:
        print("ERROR: No engineered dataframe provided from Phase 2")
        return None
    
    try:
        results = train_all_models(engineered_df, feature_names, target_features, train_idx, val_idx, test_idx)
        
        print("\n" + "="*80)
        print("PHASE 3 MODEL RESULTS SUMMARY")
        print("="*80)
        
        for pollutant, pollutant_results in results.items():
            print(f"\n{pollutant} - 2-DAY FORECAST RESULTS:")
            print("-" * 50)
            
            model_scores = []
            for model_name, metrics in pollutant_results.items():
                test_r2 = metrics['test_metrics']['R2']
                val_r2 = metrics['val_metrics']['R2']
                train_r2 = metrics['train_metrics']['R2']
                
                overfitting_gap = train_r2 - test_r2
                
                model_scores.append((model_name, test_r2, val_r2, train_r2, overfitting_gap))
            
            model_scores.sort(key=lambda x: x[1], reverse=True)
            
            for rank, (model_name, test_r2, val_r2, train_r2, gap) in enumerate(model_scores, 1):
                medal = "BEST" if rank == 1 else "2ND" if rank == 2 else "3RD" if rank == 3 else "    "
                print(f"  {medal} {rank}. {model_name:15} | Test R²: {test_r2:6.3f} | "
                      f"Val R²: {val_r2:6.3f} | Gap: {gap:+6.3f}")
            
            if model_scores:
                best_model_name = model_scores[0][0]
                best_metrics = pollutant_results[best_model_name]
                print(f"\n    BEST MODEL: {best_model_name}")
                print(f"      Test Metrics:")
                test_m = best_metrics['test_metrics']
                print(f"        R² Score: {test_m['R2']:.4f}")
                print(f"        RMSE:     {test_m['RMSE']:.4f}")
                print(f"        MAE:      {test_m['MAE']:.4f}")
                print(f"        MAPE:     {test_m['MAPE']:.2f}%")
        
        print(f"\nPHASE 3 COMPLETE!")
        print(f"   All models trained successfully with spatial features")
        print(f"   Results available for both pollutants")
        print(f"   Ready for Phase 4 (Visualizations)!")
        
        return results
        
    except Exception as e:
        print(f"PHASE 3 FAILED: {e}")
        import traceback
        traceback.print_exc()
        return None

def test_phase4(model_results, engineered_df, feature_names, target_features, stations_df):
    """Test Phase 4 - Final Visualizations with Spatial Analysis"""
    print("\nTESTING PHASE 4: Final Visualizations with Spatial Analysis")
    print("=" * 60)
    
    if model_results is None:
        print("ERROR: No model results provided from Phase 3")
        return False
    
    try:
        create_final_visualizations(model_results, engineered_df, feature_names, target_features)
        create_predicted_vs_actual_plots(model_results)
        create_spatial_analysis_visualizations(model_results, engineered_df, feature_names, stations_df)
        
        print(f"\nPHASE 4 COMPLETE!")
        print(f"   All visualizations created successfully")
        print(f"   Spatial analysis visualizations: Station-school mapping")
        print(f"   Spatial feature importance: Analysis completed")
        print(f"   Interpolation quality: Measured vs interpolated comparison")
        print(f"   Distance analysis: Station proximity distributions")
        print(f"   Residuals analysis: 3-panel plots for each model")
        print(f"   Predicted vs Actual: All model comparisons")
        
        return True
        
    except Exception as e:
        print(f"PHASE 4 FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False

def run_complete_pipeline():
    """Run the complete pipeline with spatial interpolation"""
    print("RUNNING COMPLETE PIPELINE WITH SPATIAL INTERPOLATION")
    print("=" * 80)
    
    # Phase 1-2: Data loading and feature engineering
    modeling_df, schools_df, stations_df = test_phase1()
    
    if modeling_df is not None:
        print("\nPhase 1 successful!")
        
        engineered_df, feature_names, target_features, train_idx, val_idx, test_idx = test_phase2(modeling_df, stations_df)
        
        if engineered_df is not None:
            print("\nPhase 2 successful!")
            
            # Phase 3: Model Training
            results = test_phase3(engineered_df, feature_names, target_features, train_idx, val_idx, test_idx)
            
            if results is not None:
                print("\nPhase 3 successful!")
                
                # Phase 4: Visualizations
                viz_success = test_phase4(results, engineered_df, feature_names, target_features, stations_df)
                
                if viz_success:
                    print("\nCOMPLETE PIPELINE SUCCESSFUL!")
                    print("=" * 80)
                    print("Spatial interpolation features successfully integrated")
                    print("Distance-weighted pollution estimates for each school")
                    print("Spatial features (gradients, interactions)")
                    print("Location-based features (coordinates, quadrants)")
                    print("Model training with spatial awareness")
                    print("Comprehensive spatial analysis visualizations")
                    print("Station-school spatial relationship mapping")
                    print("Interpolation quality assessment")
                    
                    # Results summary
                    print(f"\nRESULTS SUMMARY:")
                    spatial_features = [f for f in feature_names if any(spatial_term in f for spatial_term in 
                                       ['interpolated', 'distance', 'weight', 'gradient', 'lat', 'lon', 'north', 'east', 'center', 'station'])]
                    
                    print(f"   Total spatial features: {len(spatial_features)}")
                    print(f"   Interpolated pollution estimates: Available for all schools")
                    print(f"   Distance features: Station proximity and relationships")
                    print(f"   Weight features: Spatial influence quantification")
                    print(f"   Gradient features: Spatial pollution variability")
                    print(f"   Location features: Geographic positioning")
                    
                    for pollutant in results.keys():
                        best_model = max(results[pollutant].items(), key=lambda x: x[1]['test_metrics']['R2'])
                        print(f"   Best {pollutant} model: {best_model[0]} (R² = {best_model[1]['test_metrics']['R2']:.3f})")
                    
                    return results, engineered_df, feature_names, spatial_features
                    
                else:
                    print("Phase 4 failed.")
                    return None, None, None, None
            else:
                print("Phase 3 failed.")
                return None, None, None, None
        else:
            print("Phase 2 failed.")
            return None, None, None, None
    else:
        print("Phase 1 failed.")
        return None, None, None, None

# MAIN EXECUTION
if __name__ == "__main__":
    # Run the complete pipeline with spatial interpolation
    print("AIR QUALITY FORECASTING WITH SPATIAL INTERPOLATION")
    print("=" * 80)
    print("Features:")
    print("- Individual monitoring station data loading")
    print("- Spatial interpolation using inverse distance weighting")
    print("- Distance-based features (nearest station, average distance)")
    print("- Spatial weight features (concentration, max weight)")
    print("- Station proximity features (nearby stations count)")
    print("- Spatial features (gradients, interactions)")
    print("- Location-based features (coordinates, quadrants, city center distance)")
    print("- Visualization with spatial analysis")
    print("- Station-school spatial relationship mapping")
    print("- Interpolation quality assessment")
    print("- 4 Machine Learning Models: Random Forest, LSTM, CNN")
    print("- Comprehensive residuals analysis and model diagnostics")
    print("- Data leakage prevention with temporal safeguards")
    print("- 20 schools with geographic distribution (5 per borough)")
    print("=" * 80)
    
    final_results, engineered_df, feature_names, spatial_features = run_complete_pipeline()
    
    if final_results is not None and engineered_df is not None:        
        results_table = create_results_table(final_results)
        
        print("\nSUCCESS! Complete pipeline with spatial interpolation completed!")
        print(f"Total features: {len(feature_names)}")
        print(f"Spatial features: {len(spatial_features) if spatial_features else 0}")
        print(f"Models trained: {sum(len(pollutant_results) for pollutant_results in final_results.values())}")
        print(f"Ready for deployment with spatial awareness!")
        
        # Show spatial feature breakdown
        if spatial_features:
            interpolation_features = [f for f in spatial_features if 'interpolated' in f]
            distance_features = [f for f in spatial_features if 'distance' in f]
            weight_features = [f for f in spatial_features if 'weight' in f or 'station' in f]
            location_features = [f for f in spatial_features if any(loc in f for loc in ['lat', 'lon', 'north', 'east', 'center'])]
            
            print(f"\nSPATIAL FEATURES BREAKDOWN:")
            print(f"   Interpolated values: {len(interpolation_features)}")
            print(f"   Distance-based: {len(distance_features)}")
            print(f"   Weight-based: {len(weight_features)}")
            print(f"   Location-based: {len(location_features)}")
            
            print(f"\nEXAMPLE SPATIAL FEATURES:")
            if interpolation_features:
                print(f"   Interpolated: {interpolation_features}")
            if distance_features[:3]:
                print(f"   Distance: {distance_features[:3]}...")
            if weight_features[:3]:
                print(f"   Weight: {weight_features[:3]}...")
            if location_features[:3]:
                print(f"   Location: {location_features[:3]}...")
    else:
        print("Pipeline failed. Check errors above.")
    
    print("\n" + "=" * 80)
    print("PIPELINE COMPLETE - Air Quality Forecasting with Spatial Features!")