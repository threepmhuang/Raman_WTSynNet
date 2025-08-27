import os
import pandas as pd
import numpy as np
from scipy.signal import savgol_filter


def load_raman_spectrum(file_path):
    data = pd.read_csv(file_path)
    wavelength = data.iloc[:, 0].values
    intensity = data.iloc[:, 1].values
    return wavelength, intensity


def apply_savitzky_golay_filter(intensity, window_size=15, poly_order=3):
    return savgol_filter(intensity, window_size, poly_order)


def save_filtered_spectrum(file_path, wavelength, intensity_filtered):
    data_filtered = pd.DataFrame({'Wavelength': wavelength, 'Intensity': intensity_filtered})
    data_filtered.to_csv(file_path, index=False, header=False)


def process_raman_spectra(input_folder, output_folder):
    os.makedirs(output_folder, exist_ok=True)

    for root, dirs, files in os.walk(input_folder):
        for file in files:
            if file.endswith(".csv"):
                file_path = os.path.join(root, file)

                wavelength, intensity = load_raman_spectrum(file_path)

                intensity_filtered = apply_savitzky_golay_filter(intensity, window_size=15, poly_order=3)

                relative_path = os.path.relpath(root, input_folder)
                new_folder = os.path.join(output_folder, relative_path)
                os.makedirs(new_folder, exist_ok=True)

                new_file_path = os.path.join(new_folder, file)
                save_filtered_spectrum(new_file_path, wavelength, intensity_filtered)

                print(f"Processed and saved file：{new_file_path}")

    print("All files have been processed successfully!")


input_folder = "Corrected_Transmissive_animalBlood"  
output_folder = "Filtered_Transmissive_animalBlood"  
process_raman_spectra(input_folder, output_folder)
