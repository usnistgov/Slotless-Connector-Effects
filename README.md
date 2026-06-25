# Connector Effect Models

This tool takes in 
1. Nominal geometry and an uncertainty for a coaxial connector
2. A reference FEM simulation of the connector
3. A referenece dataset taken from IEEE 287.3

When the script is run the analytic and inductance only models will be generated and saved as touchstone files in the results folder. The reference IEEE and FEM data will be used as a comparison point in the plots. Reference data for the 2.4 mm connector type is included. If you wish to use a different connector type model follow the optional instructions in this README.


# Instructions

## Install
Install software:
clone this repo and install the python package in a virtual environment

```
uv sync
```

or

```
pip install -e .
```

## Run Test Case

Run `scripts/connector_effect_figures.py` and confirm outputs match the paper.

## Make your own models

Edit the nominal geometry and their uncertainty at the top of `scripts/connector_effect_figures.py` and run the script. 

### Optional (Compare to IEEE standard 287.3)

Generate IEEE Digitized data of the associated connector effect model curve and save in a .txt file with same format and name as 2.4LinMagS11.txt and 2.4LinMagS21.txt and put these data files in the `data/` folder.

### Optional (Compare to an FEM Simulation):
2. Generate an FEM simulation of a full, male half-connector, and female half-connector. Save results of FEM in touchstone file called 15umFullsim.s2p for full connector, Slotless v3 XY_Female15um.s2p for Female half-connector, and Slotless v3 XY_Male15um.s2p for Male half-connector. Put these data files in the `data/` folder.


# Authors
Cameron Connolly Hergert
Daniel C. Gray
Christain J. Long

# Aknowledgements
This tool was built using [rmellipse](https://github.com/usnistgov/rmellipse) a toolset for digital traceability

# References

Gray, Daniel Cole, Roberts, Zenn , Hagerstrom, Aaron Morgan (2025), Rocky Mountain Ellipse Digital Traceability Software, National Institute of Standards and Technology, https://doi.org/10.18434/mds2-3825 (Version: 1.0, Accessed 2026-05-12)