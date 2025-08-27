import os
import numpy as np
import pandas as pd
from scipy.sparse import csc_matrix, eye, diags
from scipy.sparse.linalg import spsolve

def WhittakerSmooth(x, w, lambda_, differences=1):
    X = np.matrix(x)
    m = X.size
    E = eye(m, format='csc')
    for i in range(differences):
        E = E[1:] - E[:-1]  
    W = diags(w, 0, shape=(m, m))
    A = csc_matrix(W + (lambda_ * E.T * E))
    B = csc_matrix(W * X.T)
    background = spsolve(A, B)
    return np.array(background)

def airPLS(x, lambda_=20, porder=1, itermax=50):
    m = x.shape[0]
    w = np.ones(m)
    for i in range(1, itermax + 1):
        z = WhittakerSmooth(x, w, lambda_, porder)
        d = x - z
        dssn = np.abs(d[d < 0].sum())
        if (dssn < 0.001 * (abs(x)).sum() or i == itermax):
            if (i == itermax): print('WARNING max iteration reached!')
            break
        w[d >= 0] = 0  
        w[d < 0] = np.exp(i * np.abs(d[d < 0]) / dssn)
        w[0] = np.exp(i * (d[d < 0]).max() / dssn)
        w[-1] = w[0]
    return z

def load_raman_spectrum(file_path):
    data = pd.read_csv(file_path)
    wavelength = data.iloc[:, 0].values
    intensity = data.iloc[:, 1].values
    return wavelength, intensity

def save_corrected_spectrum(file_path, wavelength, intensity_corrected):
    data_corrected = pd.DataFrame({'Wavelength': wavelength, 'Intensity': intensity_corrected})
    data_corrected.to_csv(file_path, index=False, header=False)

def process_raman_spectra(input_folder, output_folder):
    os.makedirs(output_folder, exist_ok=True)

    for root, dirs, files in os.walk(input_folder):
        for file in files:
            if file.endswith(".csv"):
                file_path = os.path.join(root, file)

                wavelength, intensity = load_raman_spectrum(file_path)

                intensity_corrected = intensity - airPLS(intensity)

                relative_path = os.path.relpath(root, input_folder)
                new_folder = os.path.join(output_folder, relative_path)
                os.makedirs(new_folder, exist_ok=True)

                new_file_path = os.path.join(new_folder, file)
                save_corrected_spectrum(new_file_path, wavelength, intensity_corrected)

                print(f"Processed and saved file：{new_file_path}")

    print("All files have been processed successfully!")

input_folder = "CSV_Transmissive_animalBlood"
output_folder = "Corrected_Transmissive_animalBlood"
process_raman_spectra(input_folder, output_folder)
