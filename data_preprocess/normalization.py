import os
import pandas as pd
import numpy as np


def load_raman_spectrum(file_path):
    data = pd.read_csv(file_path)
    wavelength = data.iloc[:, 0].values
    intensity = data.iloc[:, 1].values
    return wavelength, intensity


def normalize_intensity(intensity):
    intensity_normalized = (intensity - np.min(intensity)) / (np.max(intensity) - np.min(intensity))
    return intensity_normalized


def save_normalized_spectrum(file_path, wavelength, intensity_normalized):
    data_normalized = pd.DataFrame({'Wavelength': wavelength, 'Intensity': intensity_normalized})
    data_normalized.to_csv(file_path, index=False, header=False)


def process_raman_spectra(input_folder, output_folder):
    os.makedirs(output_folder, exist_ok=True)

    for root, dirs, files in os.walk(input_folder):
        for file in files:
            if file.endswith(".csv"):
                file_path = os.path.join(root, file)

                wavelength, intensity = load_raman_spectrum(file_path)

                intensity_normalized = normalize_intensity(intensity)

                relative_path = os.path.relpath(root, input_folder)
                new_folder = os.path.join(output_folder, relative_path)
                os.makedirs(new_folder, exist_ok=True)

                new_file_path = os.path.join(new_folder, file)
                save_normalized_spectrum(new_file_path, wavelength, intensity_normalized)

                print(f"Processed and saved file：{new_file_path}")

    print("All files have been processed successfully!")


input_folder = "Negative_Transmissive_animalBlood"  
output_folder = "Normalized_Transmissive_animalBlood"  
process_raman_spectra(input_folder, output_folder)
