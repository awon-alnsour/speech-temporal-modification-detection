"""
Tempo Modification Detection Classifier

This script trains a classifier to detect tempo modifications in speech recordings
using filterbank (FBANK) features. The classifier distinguishes between five
tempo categories: very slow, slow, normal, fast, and very fast.

Author: Awon Alnsour
Date: 12/11/2025
"""

import argparse
from pathlib import Path
import joblib
import numpy as np
from sklearn.preprocessing import RobustScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.base import BaseEstimator, TransformerMixin



# Global Constants
N_CHANNELS = 64
N_FRAMES = 101


class FBANKFeatureExtractor(BaseEstimator, TransformerMixin):
    """
    Feature engineering pipeline for FBANK data tailored to tempo detection.
    
    This class extracts multiple feature sets from FBANK representations:
    1. Temporal statistics per frequency band
    2. Delta (rate of change) features
    3. Frequency band energy ratios
    4. Temporal modulation features (phoneme rate)
    5. Temporal segmentation features
    6. Peak timing features
    7. MFCC-based features (including deltas and enhanced variants)
    8. Vowel/consonant rhythm features
    
    Parameters
    ----------
    n_channels : int, default=64
        Number of frequency channels in FBANK features
    include_stats : bool, default=True
        Whether to include temporal statistics features
    include_deltas : bool, default=True
        Whether to include delta (rate of change) features
    include_ratios : bool, default=True
        Whether to include frequency band ratio features
    include_modulation : bool, default=True
        Whether to include temporal modulation features
    include_segmentation : bool, default=True
        Whether to include temporal segmentation features
    include_peak_timing : bool, default=True
        Whether to include peak timing features
    include_mfcc : bool, default=True
        Whether to include MFCC features
    include_mfcc_deltas : bool, default=True
        Whether to include MFCC delta features
    include_mfcc_enhanced : bool, default=True
        Whether to include enhanced MFCC features
    include_vowel_features : bool, default=True
        Whether to include vowel/consonant rhythm features
    n_mfcc_coeffs : int, default=13
        Number of MFCC coefficients to extract
    """
    
    def __init__(self, 
                 n_channels: int = 64,
                 include_stats: bool = True,
                 include_deltas: bool = True,
                 include_ratios: bool = True,
                 include_modulation: bool = True,
                 include_segmentation: bool = True,
                 include_peak_timing: bool = True,
                 include_mfcc: bool = True,
                 include_mfcc_deltas: bool = True,
                 include_mfcc_enhanced: bool = True,
                 include_vowel_features: bool = True,
                 n_mfcc_coeffs: int = 13):
        
        self.n_channels = n_channels
        self.include_stats = include_stats
        self.include_deltas = include_deltas
        self.include_ratios = include_ratios
        self.include_modulation = include_modulation
        self.include_segmentation = include_segmentation
        self.include_peak_timing = include_peak_timing
        self.include_mfcc = include_mfcc
        self.include_mfcc_deltas = include_mfcc_deltas
        self.include_mfcc_enhanced = include_mfcc_enhanced
        self.include_vowel_features = include_vowel_features
        self.n_mfcc_coeffs = n_mfcc_coeffs
    
    def fit(self, X, y=None):
        """
        Fit method required by scikit-learn API (no actual fitting needed).
        
        Parameters
        ----------
        X : array-like
            Input data
        y : array-like, default=None
            Target labels (unused)
            
        Returns
        -------
        self : object
            Returns self
        """
        return self
    
    def transform(self, X: np.ndarray) -> np.ndarray:
        """
        Transform method required by scikit-learn API.
        
        Parameters
        ----------
        X : np.ndarray
            Input data of shape (n_samples, n_channels * n_frames)
            
        Returns
        -------
        np.ndarray
            Extracted features
        """
        return self.extract_features(X)
    
    def extract_features(self, X: np.ndarray) -> np.ndarray:
        """
        Extract all requested features from FBANK data.
        
        Parameters
        ----------
        X : np.ndarray
            Flattened FBANK features of shape (n_samples, n_channels * n_frames)
            
        Returns
        -------
        np.ndarray
            Concatenated feature matrix
        """
        n_samples = X.shape[0]
        
        # Reshape to 3D: (n_samples, n_channels, n_frames)
        n_frames = X.shape[1] // self.n_channels
        X_3d = X.reshape(n_samples, self.n_channels, n_frames)
        
        features_list = []
        
        # Extract requested feature sets
        if self.include_stats:
            stats_features = self._extract_temporal_stats(X_3d)
            features_list.append(stats_features)
        
        if self.include_deltas:
            delta_features = self._extract_delta_features(X_3d)
            features_list.append(delta_features)
        
        if self.include_ratios:
            ratio_features = self._extract_band_ratios(X_3d)
            features_list.append(ratio_features)
        
        if self.include_modulation:
            modulation_features = self._extract_modulation_features(X_3d)
            features_list.append(modulation_features)
        
        if self.include_segmentation:
            segmentation_features = self._extract_segmentation_features(X_3d)
            features_list.append(segmentation_features)
        
        if self.include_peak_timing:
            peak_timing_features = self._extract_peak_timing_features(X_3d)
            features_list.append(peak_timing_features)
        
        if self.include_mfcc:
            mfcc_features = self._extract_mfcc_features(X_3d)
            features_list.append(mfcc_features)
            
            if self.include_mfcc_deltas:
                mfcc_delta_features = self._extract_mfcc_delta_features(X_3d)
                features_list.append(mfcc_delta_features)
            
            if self.include_mfcc_enhanced:
                mfcc_enhanced_features = self._extract_enhanced_mfcc_features(X_3d)
                features_list.append(mfcc_enhanced_features)
        
        if self.include_vowel_features:
            vowel_features = self._extract_vowel_consonant_features(X_3d)
            features_list.append(vowel_features)
        
        # Combine all feature sets
        return np.hstack(features_list) if features_list else np.array([])
    
    def _extract_temporal_stats(self, X_3d: np.ndarray) -> np.ndarray:
        """
        Extract temporal statistics for each frequency band.
        
        Parameters
        ----------
        X_3d : np.ndarray
            3D FBANK data of shape (n_samples, n_channels, n_frames)
            
        Returns
        -------
        np.ndarray
            Statistics features of shape (n_samples, n_channels * 7)
            Each band contributes: std, slope, range, p25, p50, p75, MAD
        """
        n_samples, n_channels, n_frames = X_3d.shape
        stats = []
        
        for i in range(n_samples):
            sample_stats = []
            for ch in range(n_channels):
                band_data = X_3d[i, ch, :]
                
                # Standard deviation
                std_val = np.std(band_data)
                
                # Linear trend (slope)
                if n_frames > 1:
                    x = np.arange(n_frames)
                    slope, _ = np.polyfit(x, band_data, 1)
                else:
                    slope = 0
                
                # Range
                range_val = np.max(band_data) - np.min(band_data)
                
                # Percentiles (25th, 50th, 75th)
                p25, p50, p75 = np.percentile(band_data, [25, 50, 75])
                
                # Mean Absolute Difference (temporal variation)
                if n_frames > 1:
                    mad = np.mean(np.abs(np.diff(band_data)))
                else:
                    mad = 0
                
                sample_stats.extend([std_val, slope, range_val, p25, p50, p75, mad])
            
            stats.append(sample_stats)
        
        return np.array(stats)
    
    def _extract_delta_features(self, X_3d: np.ndarray) -> np.ndarray:
        """
        Extract delta (first derivative) and acceleration (second derivative) features.
        
        Parameters
        ----------
        X_3d : np.ndarray
            3D FBANK data of shape (n_samples, n_channels, n_frames)
            
        Returns
        -------
        np.ndarray
            Delta features of shape (n_samples, (n_channels/4) * 5)
            Subsamples every 4th band to reduce dimensionality
        """
        n_samples, n_channels, n_frames = X_3d.shape
        deltas = []
        
        for i in range(n_samples):
            sample_deltas = []
            
            # Subsample bands to reduce dimensionality
            for ch in range(0, n_channels, 4):
                band_data = X_3d[i, ch, :]
                
                # Delta features (first derivative)
                if n_frames > 1:
                    delta = np.diff(band_data)
                    delta_mean = np.mean(delta)
                    delta_std = np.std(delta)
                    delta_abs_mean = np.mean(np.abs(delta))
                else:
                    delta_mean = delta_std = delta_abs_mean = 0
                
                # Acceleration features (second derivative)
                if n_frames > 2:
                    acceleration = np.diff(delta)
                    accel_mean = np.mean(acceleration)
                    accel_std = np.std(acceleration)
                else:
                    accel_mean = accel_std = 0
                
                sample_deltas.extend([delta_mean, delta_std, delta_abs_mean, 
                                      accel_mean, accel_std])
            
            deltas.append(sample_deltas)
        
        return np.array(deltas)
    
    def _extract_band_ratios(self, X_3d: np.ndarray) -> np.ndarray:
        """
        Extract energy ratios between different frequency bands.
        
        Parameters
        ----------
        X_3d : np.ndarray
            3D FBANK data of shape (n_samples, n_channels, n_frames)
            
        Returns
        -------
        np.ndarray
            Band ratio features of shape (n_samples, 3)
        """
        n_samples = X_3d.shape[0]
        ratios = []
        
        for i in range(n_samples):
            # Mean energy per band across time
            band_means = np.mean(X_3d[i], axis=1)
            
            # Define speech-relevant frequency bands
            low_energy = np.mean(band_means[:16])      # 0-750 Hz (fundamental)
            mid_low_energy = np.mean(band_means[16:36])  # 750-1750 Hz (first formant)
            mid_high_energy = np.mean(band_means[36:51]) # 1750-2500 Hz (second formant)
            high_energy = np.mean(band_means[51:])      # 2500+ Hz
            
            # Avoid division by zero
            eps = 1e-10
            
            # Compute ratios
            low_mid_ratio = low_energy / (mid_low_energy + eps)
            mid_ratio = mid_low_energy / (mid_high_energy + eps)
            high_low_ratio = high_energy / (low_energy + eps)
            
            ratios.append([low_mid_ratio, mid_ratio, high_low_ratio])
        
        return np.array(ratios)
    
    def _extract_modulation_features(self, X_3d: np.ndarray) -> np.ndarray:
        """
        Extract temporal modulation features related to phoneme rate.
        
        Parameters
        ----------
        X_3d : np.ndarray
            3D FBANK data of shape (n_samples, n_channels, n_frames)
            
        Returns
        -------
        np.ndarray
            Modulation features of shape (n_samples, 5)
        """
        n_samples, n_channels, n_frames = X_3d.shape
        mod_features = []
        
        # Focus on formant regions where speech energy is concentrated
        speech_bands = [15, 20, 25, 30]
        
        for i in range(n_samples):
            band_features = []
            
            for band_idx in speech_bands:
                if band_idx >= n_channels:
                    continue
                    
                envelope = X_3d[i, band_idx, :]
                
                # Normalize envelope
                envelope_norm = (envelope - np.min(envelope)) / \
                               (np.max(envelope) - np.min(envelope) + 1e-10)
                
                # Adaptive threshold for peak detection
                threshold = np.median(envelope_norm) + \
                           0.2 * (np.max(envelope_norm) - np.median(envelope_norm))
                
                # Find peaks above threshold
                peak_indices = np.where(envelope_norm > threshold)[0]
                n_peaks = len(peak_indices)
                
                # Peak timing statistics
                if n_peaks > 2:
                    inter_peak_intervals = np.diff(peak_indices)
                    interval_mean = np.mean(inter_peak_intervals)
                    interval_std = np.std(inter_peak_intervals)
                    interval_cv = interval_std / (interval_mean + 1e-10)
                    
                    # Peak prominence
                    peak_heights = envelope_norm[peak_indices] - threshold
                    avg_peak_height = np.mean(peak_heights)
                else:
                    interval_mean = interval_std = interval_cv = avg_peak_height = 0
                
                # Zero-crossing rate on envelope
                envelope_diff = np.diff(envelope_norm)
                zcr = np.sum(np.diff(np.sign(envelope_diff)) != 0) / (n_frames - 1) \
                      if n_frames > 1 else 0
                
                band_features.extend([n_peaks/n_frames, interval_mean, 
                                      interval_cv, avg_peak_height, zcr])
            
            # Average across bands for robustness
            if len(speech_bands) > 0:
                band_features = np.array(band_features).reshape(len(speech_bands), -1)
                avg_features = np.mean(band_features, axis=0)
                mod_features.append(avg_features)
            else:
                mod_features.append([0, 0, 0, 0, 0])
        
        return np.array(mod_features)
    
    def _extract_segmentation_features(self, X_3d: np.ndarray) -> np.ndarray:
        """
        Extract features from temporal segments to capture evolution over time.
        
        Parameters
        ----------
        X_3d : np.ndarray
            3D FBANK data of shape (n_samples, n_channels, n_frames)
            
        Returns
        -------
        np.ndarray
            Segmentation features of shape (n_samples, 2)
        """
        n_samples, n_channels, n_frames = X_3d.shape
        seg_features = []
        
        # Split into 3 temporal segments
        n_segments = 3
        segment_len = n_frames // n_segments
        
        for i in range(n_samples):
            segment_stats = []
            
            for seg in range(n_segments):
                start = seg * segment_len
                end = start + segment_len if seg < n_segments - 1 else n_frames
                
                segment = X_3d[i, :, start:end]
                
                # Segment energy in mid bands (speech region)
                mid_energy = np.mean(segment[15:40, :])
                
                # Spectral centroid (simplified)
                band_weights = np.arange(15, 40)
                weighted_energy = np.sum(segment[15:40, :] * band_weights[:, np.newaxis])
                total_energy = np.sum(segment[15:40, :]) + 1e-10
                centroid = weighted_energy / total_energy
                
                segment_stats.extend([mid_energy, centroid])
            
            # Analyze how features change across segments
            segment_energies = [segment_stats[j] for j in range(0, len(segment_stats), 2)]
            segment_centroids = [segment_stats[j+1] for j in range(0, len(segment_stats), 2)]
            
            if len(segment_energies) > 1:
                time_points = np.arange(len(segment_energies))
                energy_slope, _ = np.polyfit(time_points, segment_energies, 1)
                centroid_slope, _ = np.polyfit(time_points, segment_centroids, 1)
            else:
                energy_slope = centroid_slope = 0
            
            seg_features.append([energy_slope, centroid_slope])
        
        return np.array(seg_features)
    
    def _extract_peak_timing_features(self, X_3d: np.ndarray) -> np.ndarray:
        """
        Extract detailed peak timing features from energy envelope.
        
        Parameters
        ----------
        X_3d : np.ndarray
            3D FBANK data of shape (n_samples, n_channels, n_frames)
            
        Returns
        -------
        np.ndarray
            Peak timing features of shape (n_samples, 5)
        """
        n_samples, n_channels, n_frames = X_3d.shape
        timing_features = []
        
        for i in range(n_samples):
            # Create energy envelope from speech formant region
            speech_envelope = np.mean(X_3d[i, 15:40, :], axis=0)
            
            # Normalize envelope
            envelope_norm = (speech_envelope - np.min(speech_envelope)) / \
                           (np.max(speech_envelope) - np.min(speech_envelope) + 1e-10)
            
            # Find all local maxima
            from scipy.signal import find_peaks
            peaks, properties = find_peaks(envelope_norm, height=0.3, 
                                          distance=5, prominence=0.1)
            
            n_peaks = len(peaks)
            
            if n_peaks > 1:
                # Inter-peak interval statistics
                intervals = np.diff(peaks)
                mean_interval = np.mean(intervals)
                std_interval = np.std(intervals)
                cv_interval = std_interval / (mean_interval + 1e-10)
                
                # Peak regularity (periodicity)
                if len(intervals) > 2:
                    autocorr = np.correlate(intervals - np.mean(intervals), 
                                           intervals - np.mean(intervals), 
                                           mode='full')
                    autocorr = autocorr[len(autocorr)//2:] / (autocorr[len(autocorr)//2] + 1e-10)
                    periodicity = autocorr[1] if len(autocorr) > 1 else 0
                else:
                    periodicity = 0
                
                # Peak height statistics
                peak_heights = properties['peak_heights']
                mean_height = np.mean(peak_heights)
                height_variation = np.std(peak_heights) / (mean_height + 1e-10)
                
                timing_features.append([n_peaks/n_frames, mean_interval, 
                                       cv_interval, periodicity, height_variation])
            else:
                timing_features.append([0, 0, 0, 0, 0])
        
        return np.array(timing_features)
    
    def _extract_mfcc_features(self, X_3d: np.ndarray) -> np.ndarray:
        """
        Extract MFCC features from FBANK data via DCT.
        
        Parameters
        ----------
        X_3d : np.ndarray
            3D FBANK data of shape (n_samples, n_channels, n_frames)
            
        Returns
        -------
        np.ndarray
            MFCC statistics features
        """
        n_samples, n_channels, n_frames = X_3d.shape
        mfcc_features = []
        
        for i in range(n_samples):
            # FBANK is already log filterbank energies
            log_fbank = X_3d[i].T  # Transpose to (n_frames, n_channels)
            
            # Apply DCT to get MFCC coefficients
            from scipy.fftpack import dct
            mfcc = dct(log_fbank, type=2, axis=1, norm='ortho')
            
            # Keep specified number of coefficients
            start_coeff = 1  # Skip 0th coefficient (total energy)
            end_coeff = min(self.n_mfcc_coeffs + 1, n_channels)
            mfcc_reduced = mfcc[:, start_coeff:end_coeff]
            
            sample_mfcc_stats = []
            
            # Extract statistics for each MFCC coefficient
            for coeff_idx in range(mfcc_reduced.shape[1]):
                coeff_series = mfcc_reduced[:, coeff_idx]
                
                coeff_mean = np.mean(coeff_series)
                coeff_std = np.std(coeff_series)
                coeff_range = np.max(coeff_series) - np.min(coeff_series)
                
                # Temporal trend
                if n_frames > 1:
                    x = np.arange(n_frames)
                    coeff_slope, _ = np.polyfit(x, coeff_series, 1)
                else:
                    coeff_slope = 0
                
                # Percentiles
                coeff_p25, coeff_p50, coeff_p75 = np.percentile(coeff_series, [25, 50, 75])
                
                sample_mfcc_stats.extend([coeff_mean, coeff_std, coeff_range, 
                                         coeff_slope, coeff_p25, coeff_p50, coeff_p75])
            
            # Frame-level statistics
            mfcc_vector_means = np.mean(mfcc_reduced, axis=1)
            mfcc_vector_vars = np.var(mfcc_reduced, axis=1)
            
            vector_mean_mean = np.mean(mfcc_vector_means)
            vector_mean_std = np.std(mfcc_vector_means)
            vector_var_mean = np.mean(mfcc_vector_vars)
            vector_var_std = np.std(mfcc_vector_vars)
            
            sample_mfcc_stats.extend([vector_mean_mean, vector_mean_std, 
                                     vector_var_mean, vector_var_std])
            
            mfcc_features.append(sample_mfcc_stats)
        
        return np.array(mfcc_features)
    
    def _extract_mfcc_delta_features(self, X_3d: np.ndarray) -> np.ndarray:
        """
        Extract delta and delta-delta features from MFCC coefficients.
        
        Parameters
        ----------
        X_3d : np.ndarray
            3D FBANK data of shape (n_samples, n_channels, n_frames)
            
        Returns
        -------
        np.ndarray
            Delta MFCC features
        """
        n_samples, n_channels, n_frames = X_3d.shape
        delta_features = []
        
        for i in range(n_samples):
            # Compute MFCC
            from scipy.fftpack import dct
            log_fbank = X_3d[i].T
            mfcc = dct(log_fbank, type=2, axis=1, norm='ortho')
            
            start_coeff = 1
            end_coeff = min(self.n_mfcc_coeffs + 1, n_channels)
            mfcc_reduced = mfcc[:, start_coeff:end_coeff]
            
            sample_delta_stats = []
            
            # Delta coefficients (first derivative)
            if n_frames > 1:
                delta = np.diff(mfcc_reduced, axis=0)
                
                for coeff_idx in range(delta.shape[1]):
                    delta_series = delta[:, coeff_idx]
                    
                    delta_mean = np.mean(delta_series)
                    delta_std = np.std(delta_series)
                    delta_abs_mean = np.mean(np.abs(delta_series))
                    
                    # Zero-crossing rate of delta
                    delta_zcr = np.sum(np.diff(np.sign(delta_series)) != 0) / \
                               (len(delta_series) - 1) if len(delta_series) > 1 else 0
                    
                    sample_delta_stats.extend([delta_mean, delta_std, 
                                              delta_abs_mean, delta_zcr])
                
                # Delta-delta coefficients (second derivative)
                if n_frames > 2:
                    delta_delta = np.diff(delta, axis=0)
                    
                    for coeff_idx in range(delta_delta.shape[1]):
                        dd_series = delta_delta[:, coeff_idx]
                        
                        dd_mean = np.mean(dd_series)
                        dd_std = np.std(dd_series)
                        dd_abs_mean = np.mean(np.abs(dd_series))
                        
                        sample_delta_stats.extend([dd_mean, dd_std, dd_abs_mean])
                else:
                    # Pad with zeros if not enough frames
                    for _ in range(self.n_mfcc_coeffs):
                        sample_delta_stats.extend([0, 0, 0])
            else:
                # Not enough frames for delta features
                for _ in range(self.n_mfcc_coeffs):
                    sample_delta_stats.extend([0, 0, 0, 0])
                for _ in range(self.n_mfcc_coeffs):
                    sample_delta_stats.extend([0, 0, 0])
            
            # Correlation between MFCC coefficients
            if mfcc_reduced.shape[0] > 5 and mfcc_reduced.shape[1] > 2:
                corr_matrix = np.corrcoef(mfcc_reduced[:, :3], rowvar=False)
                triu_indices = np.triu_indices(3, k=1)
                correlations = corr_matrix[triu_indices]
                sample_delta_stats.extend(correlations.tolist())
            else:
                sample_delta_stats.extend([0, 0, 0])
            
            delta_features.append(sample_delta_stats)
        
        return np.array(delta_features)
    
    def _extract_enhanced_mfcc_features(self, X_3d: np.ndarray) -> np.ndarray:
        """
        Extract enhanced MFCC features for tempo discrimination.
        
        Parameters
        ----------
        X_3d : np.ndarray
            3D FBANK data of shape (n_samples, n_channels, n_frames)
            
        Returns
        -------
        np.ndarray
            Enhanced MFCC features
        """
        n_samples, n_channels, n_frames = X_3d.shape
        enhanced_features = []
        
        for i in range(n_samples):
            # Compute MFCC
            from scipy.fftpack import dct
            log_fbank = X_3d[i].T
            mfcc = dct(log_fbank, type=2, axis=1, norm='ortho')
            
            start_coeff = 0  # Include 0th coefficient (energy)
            end_coeff = min(self.n_mfcc_coeffs, n_channels)
            mfcc_all = mfcc[:, start_coeff:end_coeff]
            
            sample_enhanced = []
            
            # 1. MFCC trajectory features
            trajectory_features = []
            for coeff_idx in range(mfcc_all.shape[1]):
                coeff_series = mfcc_all[:, coeff_idx]
                
                # Trajectory linearity
                if n_frames > 2:
                    x = np.arange(n_frames)
                    slope, intercept = np.polyfit(x, coeff_series, 1)
                    y_pred = slope * x + intercept
                    ss_res = np.sum((coeff_series - y_pred) ** 2)
                    ss_tot = np.sum((coeff_series - np.mean(coeff_series)) ** 2)
                    r_squared = 1 - (ss_res / (ss_tot + 1e-10))
                else:
                    r_squared = 0
                
                # Trajectory curvature
                if n_frames > 3:
                    second_deriv = np.diff(np.diff(coeff_series))
                    curvature = np.mean(np.abs(second_deriv))
                else:
                    curvature = 0
                
                trajectory_features.extend([r_squared, curvature])
            
            sample_enhanced.extend(trajectory_features)
            
            # 2. Cepstral flux
            if n_frames > 1:
                cepstral_flux = []
                for t in range(1, n_frames):
                    flux = np.sqrt(np.sum((mfcc_all[t, :] - mfcc_all[t-1, :]) ** 2))
                    cepstral_flux.append(flux)
                
                if cepstral_flux:
                    flux_mean = np.mean(cepstral_flux)
                    flux_std = np.std(cepstral_flux)
                    flux_max = np.max(cepstral_flux)
                    flux_threshold = flux_mean + 0.5 * flux_std
                    high_flux_ratio = np.sum(np.array(cepstral_flux) > flux_threshold) / \
                                     len(cepstral_flux)
                else:
                    flux_mean = flux_std = flux_max = high_flux_ratio = 0
                
                sample_enhanced.extend([flux_mean, flux_std, flux_max, high_flux_ratio])
            else:
                sample_enhanced.extend([0, 0, 0, 0])
            
            # 3. MFCC variance ratios
            mfcc_variances = np.var(mfcc_all, axis=0)
            
            if len(mfcc_variances) >= 4:
                low_mfcc_var = np.mean(mfcc_variances[:2])
                mid_mfcc_var = np.mean(mfcc_variances[2:6])
                high_mfcc_var = np.mean(mfcc_variances[6:]) if len(mfcc_variances) > 6 else 0
                
                var_ratio_low_mid = low_mfcc_var / (mid_mfcc_var + 1e-10)
                var_ratio_mid_high = mid_mfcc_var / (high_mfcc_var + 1e-10) \
                                     if high_mfcc_var > 0 else 0
                
                sample_enhanced.extend([var_ratio_low_mid, var_ratio_mid_high])
            else:
                sample_enhanced.extend([0, 0])
            
            # 4. Formant-like features from MFCC
            if mfcc_all.shape[1] >= 4:
                formant_traj = mfcc_all[:, 1:4]
                formant_variances = np.var(formant_traj, axis=0)
                formant_stability = 1.0 / (np.mean(formant_variances) + 1e-10)
                
                if n_frames > 1:
                    formant_diffs = np.diff(formant_traj, axis=0)
                    formant_transition_rate = np.mean(np.sqrt(np.sum(formant_diffs ** 2, axis=1)))
                else:
                    formant_transition_rate = 0
                
                sample_enhanced.extend([formant_stability, formant_transition_rate])
            else:
                sample_enhanced.extend([0, 0])
            
            # 5. MFCC correlation structure
            if mfcc_all.shape[0] > 5 and mfcc_all.shape[1] > 3:
                corr_matrix = np.corrcoef(mfcc_all, rowvar=False)
                energy_formant_corr = np.mean(corr_matrix[0, 1:4])
                
                adjacent_corrs = []
                for j in range(mfcc_all.shape[1] - 1):
                    adjacent_corrs.append(corr_matrix[j, j+1])
                mean_adjacent_corr = np.mean(adjacent_corrs)
                
                sample_enhanced.extend([energy_formant_corr, mean_adjacent_corr])
            else:
                sample_enhanced.extend([0, 0])
            
            # 6. Temporal patterns in MFCC space
            if n_frames > 2:
                mfcc_velocities = []
                for t in range(1, n_frames):
                    vel = np.sqrt(np.sum((mfcc_all[t, :] - mfcc_all[t-1, :]) ** 2))
                    mfcc_velocities.append(vel)
                
                if len(mfcc_velocities) > 1:
                    mfcc_accelerations = []
                    for t in range(1, len(mfcc_velocities)):
                        accel = mfcc_velocities[t] - mfcc_velocities[t-1]
                        mfcc_accelerations.append(accel)
                    
                    vel_mean = np.mean(mfcc_velocities)
                    vel_var = np.var(mfcc_velocities)
                    accel_mean = np.mean(mfcc_accelerations) if mfcc_accelerations else 0
                    accel_var = np.var(mfcc_accelerations) if mfcc_accelerations else 0
                else:
                    vel_mean = vel_var = accel_mean = accel_var = 0
                
                sample_enhanced.extend([vel_mean, vel_var, accel_mean, accel_var])
            else:
                sample_enhanced.extend([0, 0, 0, 0])
            
            enhanced_features.append(sample_enhanced)
        
        return np.array(enhanced_features)
    
    def _extract_vowel_consonant_features(self, X_3d: np.ndarray) -> np.ndarray:
        """
        Extract vowel/consonant rhythm features.
        
        Parameters
        ----------
        X_3d : np.ndarray
            3D FBANK data of shape (n_samples, n_channels, n_frames)
            
        Returns
        -------
        np.ndarray
            Vowel/consonant features of shape (n_samples, 8)
        """
        n_samples, n_channels, n_frames = X_3d.shape
        vc_features = []
        
        for i in range(n_samples):
            # Vowel energy (low-mid bands) and consonant energy (high bands)
            vowel_energy = np.mean(X_3d[i, :30, :], axis=0)
            consonant_energy = np.mean(X_3d[i, 40:, :], axis=0)
            
            # Normalize
            vowel_norm = (vowel_energy - np.min(vowel_energy)) / \
                        (np.max(vowel_energy) - np.min(vowel_energy) + 1e-10)
            consonant_norm = (consonant_energy - np.min(consonant_energy)) / \
                            (np.max(consonant_energy) - np.min(consonant_energy) + 1e-10)
            
            # Vowel/consonant ratio statistics
            vc_ratio = vowel_norm / (consonant_norm + 1e-10)
            vc_ratio_mean = np.mean(vc_ratio)
            vc_ratio_std = np.std(vc_ratio)
            
            # Vowel stability
            vowel_stability = 1.0 / (np.std(vowel_norm) + 1e-10)
            
            # Consonant burst rate
            consonant_diff = np.diff(consonant_norm)
            consonant_bursts = np.sum(consonant_diff > 0.2) / n_frames
            
            # Vowel-consonant correlation
            if n_frames > 5:
                vc_correlation = np.corrcoef(vowel_norm, consonant_norm)[0, 1]
            else:
                vc_correlation = 0
            
            # Vowel segment analysis
            vowel_threshold = np.median(vowel_norm) + 0.1
            vowel_segments = vowel_norm > vowel_threshold
            
            if np.any(vowel_segments):
                changes = np.diff(np.concatenate(([0], vowel_segments.astype(int), [0])))
                segment_starts = np.where(changes == 1)[0]
                segment_ends = np.where(changes == -1)[0]
                segment_lengths = segment_ends - segment_starts
                
                if len(segment_lengths) > 0:
                    mean_vowel_duration = np.mean(segment_lengths) / n_frames
                    vowel_segment_count = len(segment_lengths)
                else:
                    mean_vowel_duration = vowel_segment_count = 0
            else:
                mean_vowel_duration = vowel_segment_count = 0
            
            # Spectral tilt variation
            spectral_tilt = np.mean(X_3d[i, :20, :], axis=0) / \
                           (np.mean(X_3d[i, 40:, :], axis=0) + 1e-10)
            tilt_variation = np.std(spectral_tilt)
            
            vc_features.append([vc_ratio_mean, vc_ratio_std, vowel_stability, 
                               consonant_bursts, vc_correlation, mean_vowel_duration, 
                               vowel_segment_count, tilt_variation])
        
        return np.array(vc_features)


def train(data_file: Path, model_file: Path) -> None:
    """
    Train the tempo detection model.
    
    Parameters
    ----------
    data_file : Path
        Path to training data file
    model_file : Path
        Path to save trained model
    
    Raises
    ------
    FileNotFoundError
        If data file doesn't exist
    """
    # Validate input file
    if not data_file.exists():
        raise FileNotFoundError(f"Training data file not found: {data_file}")
    
    # Create model directory if needed
    model_file.parent.mkdir(parents=True, exist_ok=True)
    
    # Load training data
    train_data = joblib.load(data_file)
    X_train = train_data["features"]
    y_train = train_data["target"].astype(int)
    
    print(f"Training data shape: {X_train.shape}")
    print(f"Training labels shape: {y_train.shape}")
    
    # Create feature engineering and classification pipeline
    pipeline = Pipeline([
        ("extractor", FBANKFeatureExtractor()),
        ("scaler", RobustScaler()),
        ("classifier", SVC(C=4, gamma='scale', kernel="rbf", probability=True)),
    ])
    
    # Train model
    print("Training model...")
    pipeline.fit(X_train, y_train)
    
    # Save model
    joblib.dump(pipeline, model_file)
    print(f"Model saved to: {model_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train modified tempo model")
    parser.add_argument(
        "data_file",
        type=Path,
        help="Path to training data file (joblib format)",
    )
    parser.add_argument(
        "model_file",
        type=Path,
        help="Path to save trained model (joblib format)",
    )
    args = parser.parse_args()

    train(args.data_file, args.model_file)