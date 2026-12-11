# Solar Radio Processing

[![DOI](https://zenodo.org/badge/github/1489752602.svg)](https://doi.org/10.5281/zenodo.25009828)

## I - NenuSunPy.ipynb

This Notebook aims to guide the user to read and process NenuFAR solar observations. The reading is based on the Nenupy library developed by Alan LOH (see the documentation at https://nenupy.readthedocs.io/en/latest/). This library facilitates the processing of both low-rate (hereinafter BST) and high-rate dynamic spectra (hereinafter TF-data). However, the Python-based methods may present a steep learning curve for non-specialists. The present tools guides the non-expert user to set the necessary parameters for the reading of the data. Then, subsequent modules provide  scripts to perform various tasks, some specifically designed to Type III observations. Once again, button/widget/sliders are proposed to simplify the analysis of the data.

Installation Requirements:

    - Kernel: nenupy38 (cf. below)
    - Python Packages:
        %pip install ipympl
        %pip install plotly
        %pip install --upgrade nbformat
        %pip install pymupdf
        %pip install netCDF4
        %pip install scikit-image
        %pip install scipy
        %pip install dill

Required Python Definition Packages:

    a) sliders.py
    b) NenuRadio_def.py
    c) models.py
    d) T3_VelocityTool.py

## II - NDASunPy.ipynb
This Notebook aims to guide the user to read and process NDA solar observations. In particular, the data are calibrated in Jansky. Then, analysis tools equivalent to some of those developped for NenuFAR are available.

Required Python Definition Packages:

	a) sliders.py
	b) NenuRadio_def.py
	c) models.py
	d) T3_VelocityTool.py
	e) reading_nancay.py
	f) calibration_NDA.py

## USAGE AND ACKNOWLEDGMENTS
This project has received funding from the European Union's Horizon Europe research and innovation programme under grant agreement No 101134999.

When using NDA data:
The authors acknowledge the Nançay Radio Observatory / Unité Scientifique de Nançay of the Observatoire de Paris (USR 704-CNRS, supported by Université d’Orléans, OSUC, and Région Centre in France) for providing access to NDA observations.

Please also consult the following Website for more details on acknowledgements:
https://www.obs-nancay.fr/reseau-decametrique/

## Last updates
The code relies on nenuPy librairie.
Feb. 17th, 2026: Upgrade of nenuPy. Run pip install --upgrade https://github.com/AlanLoh/nenupy/tarball/master` to get version version 2.8.11
