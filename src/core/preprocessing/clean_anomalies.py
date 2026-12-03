import pandas as pd
import numpy as np
from pathlib import Path
import json
import os
from src.core.utils.configs import PathResolver
from src.core.utils.logger import get_logger

class XYAnomalyHandler:
    """Handle scattered XY anomalies in shuttle coordinates."""
    
    def __init__(self, 
                 x_bounds=(-1, 6.5),
                 y_bounds=(-1, 14.5),
                 interp_threshold=5,
                 mask_threshold=10):
        """
        Args:
            x_bounds: Reasonable bounds for X
            y_bounds: Reasonable bounds for Y
            interp_threshold: Band size ≤ this → interpolate
            mask_threshold: Band size > this → split segment
        """
        self.x_min, self.x_max = x_bounds
        self.y_min, self.y_max = y_bounds
        self.interp_threshold = interp_threshold
        self.mask_threshold = mask_threshold
        
        self.stats = {
            'segments_processed': 0,
            'anomalies_interpolated': 0,
            'anomalies_masked': 0,
            'segments_split': 0,
            'frames_interpolated': 0,
            'frames_masked': 0,
            'segments_created': 0
        }
    
    def is_anomalous(self, x, y, z):
        """Check if XY coordinate is anomalous."""
        if pd.isna(x) or pd.isna(y) or pd.isna(z):
            return True  # NaN is treated as anomaly
        return (x < self.x_min or x > self.x_max) or (y < self.y_min or y > self.y_max) or (z < 0 or z > 15)
    
    def find_anomaly_bands(self, x_series, y_series, z_series):
        """
        Identify consecutive anomalous frames.
        
        Returns:
            List of (start_idx, end_idx + 1 (or start idx of new non anomalous series/band), size) tuples
        """
        anomaly_mask = [self.is_anomalous(x, y, z) for x, y, z in zip(x_series, y_series, z_series)]
        
        bands = []
        in_band = False
        start_idx = None
        
        for i, is_anom in enumerate(anomaly_mask):
            if is_anom and not in_band:
                # Start of band
                start_idx = i
                in_band = True
            elif not is_anom and in_band:
                # End of band
                bands.append((start_idx, i, i - start_idx))
                in_band = False
        
        # Handle band that extends to end
        if in_band:
            bands.append((start_idx, len(anomaly_mask), len(anomaly_mask) - start_idx))
        
        return bands
    
    def interpolate_band(self, x_series, y_series, z_series, start, end):
        """Linearly interpolate over anomaly band. returns floating point numbers"""
        x_series = x_series.copy()
        y_series = y_series.copy()
        z_series = z_series.copy()
        
        # Ensure we have valid values to interpolate from
        if start == 0:
            # Band at start, use next valid value
            if end < len(x_series):
                x_series.iloc[start:end] = x_series.iloc[end]
                y_series.iloc[start:end] = y_series.iloc[end]
                z_series.iloc[start:end] = z_series.iloc[end]
        elif end >= len(x_series):
            # Band at end, use last valid value
            x_series.iloc[start:end] = x_series.iloc[start - 1]
            y_series.iloc[start:end] = y_series.iloc[start - 1]
            z_series.iloc[start:end] = z_series.iloc[start - 1]
        else:
            # Band in middle, interpolate between valid values
            x_before = x_series.iloc[start - 1]
            x_after = x_series.iloc[end]
            y_before = y_series.iloc[start - 1]
            y_after = y_series.iloc[end]
            z_before = z_series.iloc[start - 1]
            z_after = z_series.iloc[end]
            
            x_interp = np.linspace(x_before, x_after, end - start + 2)[1:-1]
            y_interp = np.linspace(y_before, y_after, end - start + 2)[1:-1]
            z_interp = np.linspace(z_before, z_after, end - start + 2)[1:-1]
            
            x_series.iloc[start:end] = x_interp
            y_series.iloc[start:end] = y_interp
            z_series.iloc[start:end] = z_interp
        
        return x_series, y_series, z_series
    
    def process_segment(self, seg_df, seg_id, match_id):
        """
        Process single segment for XY anomalies.
        
        Returns:
            List of processed segment dataframes (may be 1 or multiple if split)
        """
        seg_df = seg_df.copy().reset_index(drop=True)
        
        # Find anomaly bands
        bands = self.find_anomaly_bands(seg_df['shuttle_x'], seg_df['shuttle_y'], seg_df['shuttle_z'])
        
        if not bands:
            # No anomalies
            return [seg_df]
        
        # Process bands from end to start (to preserve indices)
        for start, end, size in reversed(bands):
            if size <= self.interp_threshold:
                # Interpolate
                seg_df['shuttle_x'], seg_df['shuttle_y'], seg_df['shuttle_z'] = self.interpolate_band(
                    seg_df['shuttle_x'], seg_df['shuttle_y'], seg_df['shuttle_z'], start, end
                )
                self.stats['anomalies_interpolated'] += 1
                self.stats['frames_interpolated'] += size
            
            elif size <= self.mask_threshold:
                # Mask as NaN
                seg_df.loc[start:end-1, 'shuttle_x'] = np.nan
                seg_df.loc[start:end-1, 'shuttle_y'] = np.nan
                seg_df.loc[start:end-1, 'shuttle_z'] = np.nan
                self.stats['anomalies_masked'] += 1
                self.stats['frames_masked'] += size
            
            else:
                # FIXME: Split segment (large gap)
                # Will handle in main loop after all band processing
                pass
        
        # FIXME: you are checking for bands twice; once in the loop to handle smaller bands and once here for larger
        # ones. Implement a better method

        # Check if any large bands remain (these need segment splitting)
        final_bands = self.find_anomaly_bands(seg_df['shuttle_x'], seg_df['shuttle_y'], seg_df['shuttle_z'])
        large_bands = [b for b in final_bands if b[2] > self.mask_threshold]
        
        if large_bands:
            # Split at each large band boundary
            segments_split = []
            last_end = 0
            
            for start, end, size in large_bands:
                # Keep segment up to anomaly start
                if start > last_end:
                    seg_part = seg_df.iloc[last_end:start].copy()
                    segments_split.append(seg_part)
                
                # Skip the anomaly band (start to end)
                last_end = end
                self.stats['segments_split'] += 1
            
            # Keep remaining segment after last anomaly
            if last_end < len(seg_df):
                seg_part = seg_df.iloc[last_end:].copy()
                segments_split.append(seg_part)
            
            # Renumber segment IDs for split segments
            for i, seg in enumerate(segments_split):
                seg = seg.astype({'segment_idx': object})
                seg.loc[:,'segment_idx'] = f"{seg_id}_split{i}"
                segments_split[i] = seg
            
            # ? is this stat for new segments created calculated correctly?
            self.stats['segments_created'] += len(segments_split)
            
            # ? Is this return format correct?
            # * yes, segements_split is a list of dataframes that was created if there are larger bands that need to be broken
            return segments_split
        
        # * here, seg_df is a df for a single segment that has been processed according to anomalous bands inside it
        # * since no large bands were found, no new segments were created
        # * hence, the function here returns a list containing the single processed segment
        return [seg_df]
    
    def process_dataframe(self, df):
        """
        Process entire dataframe.
        
        Returns:
            Cleaned dataframe with NaN-masked anomalies
        """
        results = []
        mapping = {}
        
        for match_id in df['match_id'].unique():
            match_df = df[df['match_id'] == match_id]
            seg_counter = 1
            if hasattr(match_id, 'item'):
                match_id = match_id.item()
            mapping[match_id] = {}
            
            for seg_id in match_df['segment_idx'].unique():
                seg_df = match_df[match_df['segment_idx'] == seg_id]
                
                # Process segment
                seg_results = self.process_segment(seg_df, seg_id, match_id)

                for result in seg_results:
                    curr_id = result["segment_idx"].iloc[0]
                    if hasattr(curr_id, 'item'):
                        curr_id = curr_id.item()
                    mapping[match_id][curr_id] = seg_counter
                    result["segment_idx"] = seg_counter
                    seg_counter += 1
                    results.append(result)
                
                
                self.stats['segments_processed'] += 1

        df_cleaned = pd.concat(results, ignore_index=True)
        return df_cleaned, self.stats, mapping

class CleanDatasetPipeline:
    """Main preprocessing pipeline."""
    
    def __init__(self):
        self.path_resolver = PathResolver()
        self.logger = get_logger(__name__)
        self.input_file = self.path_resolver.get_path("dataset_creation.transformer_dataset_csv")
        self.output_file = self.path_resolver.get_path("tranSPORTmer.data.cleaned_csv")
        self.stats_file = self.path_resolver.get_path("tranSPORTmer.data.cleaning_stats")
        self.mapping_file = self.path_resolver.get_path("tranSPORTmer.data.segment_mapping_json")
    
    def _run(self):
        os.makedirs(os.path.dirname(self.output_file), exist_ok=True)
        
        # Load
        self.logger.info("STEP 1: Cleaning XY Anomalies")
        self.logger.info(f"\n[1/3] Loading data from {self.input_file}...")
        df = pd.read_csv(self.input_file)
        self.logger.info(f"      Loaded {len(df):,} rows × {len(df.columns)} columns")
        
        # Process
        self.logger.info(f"\n[2/3] Cleaning XY anomalies...")
        self.logger.info(f"      Strategy: interpolate ≤5 | mask 5-10 | split >10 frames")
        self.handler = XYAnomalyHandler(
            x_bounds=(-1, 6.5),
            y_bounds=(-1, 14.5),
            interp_threshold=5,
            mask_threshold=10
        )
        df_cleaned, stats, mapping = self.handler.process_dataframe(df)
        
        self.logger.info(f"\n      Results:")
        self.logger.info(f"        Segments processed: {stats['segments_processed']}")
        self.logger.info(f"        Anomalies interpolated: {stats['anomalies_interpolated']} "
            f"({stats['frames_interpolated']} frames)")
        self.logger.info(f"        Anomalies masked: {stats['anomalies_masked']} "
            f"({stats['frames_masked']} frames)")
        self.logger.info(f"        Segments split: {stats['segments_split']} "
            f"({stats['segments_created']} new segments created)")
        
        # Validate
        self.logger.info(f"\n[3/3] Saving cleaned data to {self.output_file}...")
        df_cleaned.to_csv(self.output_file, index=False)
        self.logger.info(f"      ✓ Saved {len(df_cleaned):,} rows")
        
        # Save stats
        with open(self.stats_file, 'w') as f:
            json.dump(stats, f, indent=2)
        
        with open(self.mapping_file, 'w') as f:
            json.dump(mapping, f, indent=2)

        self.logger.info(f"      ✓ Stats saved to {self.stats_file}")
        self.logger.info(f"      ✓ Mappings saved to {self.mapping_file}")

        print("✓ XY ANOMALY CLEANING COMPLETE")



